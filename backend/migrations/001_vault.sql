-- Apply once as the project migration owner. The API key never goes to a browser.
begin;
create schema if not exists finpilot;
revoke all on schema finpilot from public, anon, authenticated;
create table finpilot.accounts (
  actor uuid primary key, is_owner boolean not null, enabled boolean not null default true,
  created_at timestamptz not null default now()
);
create unique index one_owner on finpilot.accounts (is_owner) where is_owner;
create table finpilot.entries (
  actor uuid references finpilot.accounts, name text, value jsonb, version bigint not null default 1,
  primary key(actor,name)
);
create table finpilot.documents (
  actor uuid references finpilot.accounts, id uuid default gen_random_uuid(), name text not null,
  current_revision uuid, created_at timestamptz default now(), deleted_at timestamptz,
  primary key(actor,id)
);
create table finpilot.revisions (
  actor uuid, id uuid default gen_random_uuid(), document uuid not null, name text not null,
  digest text not null, bytes integer not null check(bytes>0), kind text not null,
  created_at timestamptz not null default clock_timestamp(), removed boolean not null default false,
  primary key(actor,id), foreign key(actor,document) references finpilot.documents on delete cascade,
  unique(actor,document,id)
);
alter table finpilot.documents add foreign key(actor,id,current_revision)
  references finpilot.revisions(actor,document,id) deferrable initially deferred;
create unique index own_digest on finpilot.revisions(actor,digest) where not removed;
create table finpilot.jobs (
  actor uuid, id uuid default gen_random_uuid(), revision uuid not null,
  stage text not null default 'uploading', attempt int not null default 1,
  progress jsonb not null default '{}', warnings jsonb not null default '[]', error_code text,
  lease uuid, expires timestamptz, created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(), primary key(actor,id), unique(actor,revision),
  foreign key(actor,revision) references finpilot.revisions on delete cascade
);
create index pending_work on finpilot.jobs(stage,expires,created_at);
create table finpilot.requests (
  actor uuid, key text, fingerprint text not null, job uuid not null,
  primary key(actor,key), foreign key(actor,job) references finpilot.jobs on delete cascade
);
create index by_owner on finpilot.documents(actor,created_at desc,id);
alter table finpilot.accounts enable row level security;
alter table finpilot.entries enable row level security;
alter table finpilot.documents enable row level security;
alter table finpilot.revisions enable row level security;
alter table finpilot.jobs enable row level security;
alter table finpilot.requests enable row level security;
-- Private bucket. No anonymous or authenticated direct object policies.
insert into storage.buckets(id,name,public) values('research-vault','research-vault',false)
on conflict(id) do nothing;
do $$ begin
  if exists (select 1 from storage.buckets where id='research-vault' and public)
  then raise exception 'Vault bucket must be private'; end if;
end $$;

create function public.finpilot_private(actor uuid, op text, payload jsonb)
returns jsonb language plpgsql security definer set search_path=pg_catalog,finpilot as $$
declare
  uid alias for $1;
  p alias for $3;
  a accounts; d documents; r revisions; j jobs; previous requests;
  ver bigint; seen boolean := false; result jsonb;
begin
  if op = 'register' then
    insert into accounts(actor,is_owner) values(uid,(p->>'owner')::boolean) on conflict do nothing;
  end if;
  select * into a from accounts x where x.actor=uid and x.enabled for update;
  if not found then return '{"error":"denied"}'; end if;
  if op='register' then
    if a.is_owner is distinct from (p->>'owner')::boolean then return '{"error":"denied"}'; end if;
    return '{}';
  elsif op='workspace' then
    select jsonb_object_agg(x.name,jsonb_build_object('version',x.version,'value',x.value))
    into result from entries x where x.actor=uid;
    return jsonb_build_object('entries',coalesce(result,'{}'::jsonb));
  elsif op='write' then
    if (p->>'legacy')::boolean and (not a.is_owner or (p->>'version')::bigint<>0)
    then return '{"error":"denied"}'; end if;
    if (p->>'version')::bigint=0 then
      insert into entries(actor,name,value) values(uid,p->>'name',p->'value')
        on conflict do nothing returning version into ver;
    else
      update entries x set value=p->'value',version=x.version+1
        where x.actor=uid and x.name=p->>'name' and x.version=(p->>'version')::bigint
        returning version into ver;
    end if;
    if ver is null then return '{"error":"conflict"}'; end if;
    return jsonb_build_object('version',ver);
  elsif op='reserve' then
    select * into previous from requests x where x.actor=uid and x.key=p->>'key';
    if found and previous.fingerprint <> p->>'fingerprint' then return '{"error":"conflict"}'; end if;
    if p->>'document' is not null then
      select * into d from documents x where x.actor=uid and x.id=(p->>'document')::uuid and x.deleted_at is null;
      if not found then return '{"error":"missing"}'; end if;
    end if;
    select * into r from revisions x where x.actor=uid and x.digest=p->>'digest' and not x.removed;
    if found then
      if d.id is not null and r.document<>d.id then return '{"error":"conflict"}'; end if;
      select * into j from jobs x where x.actor=uid and x.revision=r.id;
      if j.stage='uploading' then return '{"error":"busy"}'; end if;
      seen:=true;
    else
      if (select coalesce(sum(x.bytes),0) from revisions x where x.actor=uid)
        +(p->>'size')::int > (p->>'quota')::bigint then return '{"error":"quota"}'; end if;
      if (select count(*) from jobs x where x.actor=uid and x.stage in
        ('uploading','queued','validating','extracting','chunking','indexing','verifying'))>=5
        then return '{"error":"busy"}'; end if;
      if d.id is null then
        insert into documents(actor,name) values(uid,p->>'name') returning * into d;
      end if;
      insert into revisions(actor,document,name,digest,bytes,kind)
        values(uid,d.id,p->>'name',p->>'digest',(p->>'size')::int,p->>'kind') returning * into r;
      insert into jobs(actor,revision) values(uid,r.id) returning * into j;
    end if;
    insert into requests(actor,key,fingerprint,job) values(uid,p->>'key',p->>'fingerprint',j.id)
      on conflict do nothing;
    return jsonb_build_object('id',j.id,'document_id',r.document,'revision_id',r.id,'stage',j.stage,'duplicate',seen);
  elsif op='list' then
    select jsonb_agg(to_jsonb(y) order by y.id) into result from (
      select x.id,x.name,x.created_at,x.current_revision,t.stage,t.progress,t.warnings,t.bytes,t.job_id,t.revision_id
      from documents x join lateral (
        select b.stage,b.progress,b.warnings,v.bytes,b.id job_id,v.id revision_id
        from revisions v join jobs b on b.actor=v.actor and b.revision=v.id
        where v.actor=uid and v.document=x.id and not v.removed order by v.created_at desc limit 1
      ) t on true where x.actor=uid and x.deleted_at is null and (p->>'after' is null or x.id>(p->>'after')::uuid)
      order by x.id limit 51) y;
    return jsonb_build_object('documents',coalesce(result,'[]'::jsonb));
  elsif op in ('detail','delete','purged') then
    select * into d from documents x where x.actor=uid and x.id=(p->>'document')::uuid;
    if not found or (op='detail' and d.deleted_at is not null) then return '{"error":"missing"}'; end if;
    if op='delete' then
      update documents x set deleted_at=coalesce(x.deleted_at,now()),current_revision=null
        where x.actor=uid and x.id=d.id;
      update revisions x set removed=true where x.actor=uid and x.document=d.id;
      update jobs x set stage='deleting',lease=null,expires=null,updated_at=now()
        where x.actor=uid and x.revision in (select v.id from revisions v where v.actor=uid and v.document=d.id);
    elsif op='purged' then
      delete from documents x where x.actor=uid and x.id=d.id and x.deleted_at is not null;
      if not found then return '{"error":"stale"}'; end if;
      return '{"stage":"deleted"}';
    end if;
    select jsonb_agg(jsonb_build_object('id',v.id,'name',v.name,'kind',v.kind,'bytes',v.bytes,
      'created_at',v.created_at,'stage',b.stage,'job_id',b.id,'warnings',b.warnings) order by v.created_at desc)
      into result from revisions v join jobs b on b.actor=v.actor and b.revision=v.id
      where v.actor=uid and v.document=d.id and (op='delete' or not v.removed);
    return jsonb_build_object('id',d.id,'name',d.name,'current_revision',d.current_revision,'revisions',result);
  end if;

  select * into j from jobs x where x.actor=uid and x.id=(p->>'job')::uuid;
  if not found then return '{"error":"missing"}'; end if;
  select * into r from revisions x where x.actor=uid and x.id=j.revision;
  if not found or r.removed then return '{"error":"missing"}'; end if;
  if op='uploaded' and j.stage='uploading' then
    j.stage:='queued';
  elsif op='abort' and j.stage='uploading' then
    delete from revisions x where x.actor=uid and x.id=r.id;
    delete from documents x where x.actor=uid and x.id=r.document and not exists
      (select 1 from revisions v where v.actor=uid and v.document=r.document);
    return '{}';
  elsif op='cancel' and j.stage in ('queued','validating','extracting','chunking','indexing','verifying') then
    j.stage:='cancelled'; j.lease:=null; j.expires:=null;
  elsif op='retry' and j.stage in ('failed','cancelled') and j.attempt<3 then
    j.stage:='queued'; j.attempt:=j.attempt+1; j.progress:='{}'; j.error_code:=null;
  elsif op='job' or (op='cancel' and j.stage='cancelled') or (op='retry' and j.stage='queued') then
    return (to_jsonb(j)-'actor'-'lease'-'expires')||jsonb_build_object('document_id',r.document);
  else return '{"error":"stale"}';
  end if;
  update jobs x set stage=j.stage,attempt=j.attempt,expires=j.expires,lease=j.lease,
     progress=j.progress,error_code=j.error_code,updated_at=now() where x.actor=uid and x.id=j.id returning * into j;
  return (to_jsonb(j)-'actor'-'lease'-'expires')||jsonb_build_object('document_id',r.document);
end $$;
revoke all on function public.finpilot_private(uuid,text,jsonb) from public,anon,authenticated;
grant execute on function public.finpilot_private(uuid,text,jsonb) to service_role;
commit;
