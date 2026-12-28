begin;
create schema if not exists extensions;
create extension if not exists vector with schema extensions;
set local search_path=pg_catalog,finpilot,extensions;
create table finpilot.generations(
  actor uuid, revision uuid, id uuid default gen_random_uuid(), policy jsonb not null,
  expected int check(expected>0), block_count int check(block_count>0),
  warnings jsonb not null default '[]', published boolean not null default false, created_at timestamptz default now(),
  primary key(actor,revision,id), foreign key(actor,revision) references finpilot.revisions on delete cascade
);
create unique index current_index on finpilot.generations(actor,revision) where published;
create table finpilot.blocks(
  actor uuid, revision uuid, generation uuid, ordinal integer, source jsonb not null,
  primary key(actor,revision,generation,ordinal),
  foreign key(actor,revision,generation) references finpilot.generations on delete cascade
);
create table finpilot.chunks(
  actor uuid, revision uuid, generation uuid, ordinal integer, block integer not null,
  child jsonb not null, embedding vector(384),
  terms tsvector generated always as (to_tsvector('simple'::regconfig,child->>'search')) stored,
  primary key(actor,revision,generation,ordinal),
  foreign key(actor,revision,generation,block) references finpilot.blocks on delete cascade
);
create index chunk_search on finpilot.chunks using gin(terms);
alter table finpilot.generations enable row level security;
alter table finpilot.blocks enable row level security;
alter table finpilot.chunks enable row level security;

create function public.finpilot_index(actor uuid,op text,payload jsonb)
returns jsonb language plpgsql security definer set search_path=pg_catalog,finpilot,extensions as $$
declare
  uid uuid := $1;
  p alias for $3;
  j jobs; r revisions; g generations;
  result jsonb; actual int; vectors int;
begin
  if op='index_recover' then
    -- Limit recovery to one abandoned write at a time. Postpone another claim
    -- while this worker rechecks the object or finishes revoking all versions.
    select * into j from jobs x where x.stage in ('uploading','deleting')
      and x.updated_at<clock_timestamp()-interval '5 minutes'
      and exists(select 1 from accounts a where a.actor=x.actor and a.enabled)
      order by x.updated_at limit 1 for update skip locked;
    if not found then return '{}'; end if;
    update jobs x set updated_at=now() where x.actor=j.actor and x.id=j.id;
    select * into r from revisions x where x.actor=j.actor and x.id=j.revision;
    return jsonb_build_object('actor',j.actor,'job',j.id,'stage',j.stage,'document',r.document,
                              'revision',r.id,'digest',r.digest,'size',r.bytes);
  end if;
  if op='index_claim' then
    select * into j from jobs x where
       (x.stage='queued' or (x.stage in ('validating','extracting','chunking','indexing','verifying')
          and x.expires<=clock_timestamp()))
       and exists (select 1 from accounts a where a.actor=x.actor and a.enabled)
       order by x.created_at limit 1 for update skip locked;
    if not found then return '{}'; end if;
    if j.stage<>'queued' then
      if j.attempt>=3 then
        update jobs x set stage='failed',error_code='lease_expired',lease=null,expires=null
          where x.actor=j.actor and x.id=j.id;
        return '{}';
      end if;
      j.attempt:=j.attempt+1;
    end if;
    update jobs x set stage='validating',attempt=j.attempt,lease=gen_random_uuid(),
      expires=clock_timestamp()+interval '120 seconds',updated_at=now(),progress='{}',warnings='[]'
      where x.actor=j.actor and x.id=j.id returning * into j;
    select * into r from revisions x where x.actor=j.actor and x.id=j.revision;
    return jsonb_build_object('actor',j.actor,'job',j.id,'revision',r.id,'lease',j.lease,
                              'kind',r.kind,'digest',r.digest,'size',r.bytes);
  end if;
  if not exists(select 1 from accounts a where a.actor=uid and a.enabled) then return '{"error":"denied"}'; end if;
  if op='index_resolve' then
    if jsonb_array_length(p->'revisions') not between 1 and 5 then return '{"error":"missing"}'; end if;
    select count(*),jsonb_agg(jsonb_build_object('revision',x.id,'document',x.document,
          'name',x.name,'generation',h.id,'policy',h.policy,'warnings',h.warnings,'current',x.id=d.current_revision)
          order by x.id) into actual,result
      from revisions x join documents d on d.actor=x.actor and d.id=x.document
      join jobs b on b.actor=x.actor and b.revision=x.id
      left join generations h on h.actor=x.actor and h.revision=x.id and h.published
      where x.actor=uid and not x.removed and d.deleted_at is null and (p->'revisions') ? x.id::text;
    if actual<>jsonb_array_length(p->'revisions') then return '{"error":"missing"}'; end if;
    if exists(select 1 from jsonb_array_elements(result) t where t->>'generation' is null)
      then return '{"error":"not_ready"}'; end if;
    return jsonb_build_object('items',result);
  end if;
  select * into j from jobs x where x.actor=uid and x.id=(p->>'job')::uuid for update;
  if not found then return '{"error":"missing"}'; end if;
  select * into r from revisions x where x.actor=uid and x.id=j.revision and not x.removed;
  if not found then return '{"error":"missing"}'; end if;
  if op='index_rebuild' and j.stage in ('ready','partial','failed') then
    update jobs x set stage='queued',attempt=1,error_code=null,updated_at=now()
      where x.actor=uid and x.id=j.id;
    return '{"stage":"queued"}';
  end if;
  if j.lease is null or j.lease is distinct from (p->>'lease')::uuid or j.expires<=clock_timestamp()
    then return '{"error":"stale"}'; end if;
  if op='index_progress' then
    if (j.stage,p->>'stage') not in (('validating','extracting'),('extracting','chunking'),
      ('indexing','verifying')) then return '{"error":"stale"}'; end if;
    j.stage:=p->>'stage';
  elsif op='index_fail' then
    delete from generations x where x.actor=uid and x.revision=r.id and not x.published;
    j.stage:=case when p->>'stage' in ('needs_ocr','rejected') then p->>'stage' else 'failed' end;
    j.error_code:=p->>'code'; j.lease:=null;
  elsif op='index_stage' and j.stage='chunking' then
    delete from generations x where x.actor=uid and x.revision=r.id and not x.published;
    insert into generations(actor,revision,policy,expected,block_count)
      values(uid,r.id,p->'policy',(p->>'count')::int,(p->>'blocks')::int) returning * into g;
    j.stage:='indexing';
  elsif op in ('index_blocks','index_chunks','index_publish') then
    select * into g from generations x where x.actor=uid and x.revision=r.id
       and x.id=(p->>'generation')::uuid and not x.published;
    if not found then return '{"error":"stale"}'; end if;
    if op='index_blocks' and j.stage='indexing' then
      insert into blocks(actor,revision,generation,ordinal,source)
        select uid,r.id,g.id,(v->>'id')::int,v from jsonb_array_elements(p->'items') v;
    elsif op='index_chunks' and j.stage='indexing' then
      insert into chunks(actor,revision,generation,ordinal,block,child,embedding)
        select uid,r.id,g.id,(v->>'ordinal')::int,(v->>'block')::int,v-'embedding',
          (v->>'embedding')::vector from jsonb_array_elements(p->'items') v where v->>'revision'=r.id::text;
    elsif op='index_publish' and j.stage='verifying' then
      select count(*),count(c.embedding) into actual,vectors from chunks c
        where c.actor=uid and c.revision=r.id and c.generation=g.id;
      if actual<>g.expected or vectors<>(case when g.policy->>'encoder' is null then 0 else actual end)
        or (select count(*) from blocks b where b.actor=uid and b.revision=r.id and b.generation=g.id)<>g.block_count
        or not exists (select 1 from chunks c where c.actor=uid and c.revision=r.id and c.generation=g.id
          and c.terms @@ plainto_tsquery('simple',p->>'probe'))
        then return '{"error":"stale"}'; end if;
      delete from generations x where x.actor=uid and x.revision=r.id and x.published;
      update generations x set published=true,warnings=p->'warnings' where x.actor=uid and x.revision=r.id and x.id=g.id;
      update documents x set current_revision=r.id,name=r.name where x.actor=uid and x.id=r.document
        and x.deleted_at is null and not exists(select 1 from revisions v
          where v.actor=uid and v.id=x.current_revision and v.created_at>r.created_at);
      j.stage:=case when jsonb_array_length(p->'warnings')>0 then 'partial' else 'ready' end;
      j.warnings:=p->'warnings'; j.lease:=null;
    else return '{"error":"stale"}';
    end if;
  else return '{"error":"stale"}';
  end if;
  update jobs x set stage=j.stage,lease=j.lease,expires=case when j.lease is not null
      then clock_timestamp()+interval '120 seconds' end,updated_at=now(),error_code=j.error_code,
      progress=j.progress||coalesce(p->'progress','{}'::jsonb),warnings=j.warnings
    where x.actor=uid and x.id=j.id;
  return jsonb_build_object('stage',j.stage,'generation',g.id);
end $$;
revoke all on function public.finpilot_index(uuid,text,jsonb) from public,anon,authenticated;
grant execute on function public.finpilot_index(uuid,text,jsonb) to service_role;
commit;
