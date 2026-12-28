begin;
create table finpilot.search_context(
  actor uuid references finpilot.accounts, id uuid default gen_random_uuid(),
  selection jsonb not null, context jsonb not null,
  created_at timestamptz not null default now(), primary key(actor,id)
);
alter table finpilot.search_context enable row level security;
create function finpilot.invalidate_context() returns trigger
language plpgsql set search_path=pg_catalog,finpilot as $$
begin
  delete from search_context x where x.actor=old.actor and x.selection ? old.revision::text;
  return old;
end $$;
create trigger drop_context before delete on finpilot.generations
  for each row execute function finpilot.invalidate_context();

create function public.finpilot_search(actor uuid,op text,payload jsonb)
returns jsonb language plpgsql security definer set search_path=pg_catalog,finpilot,extensions as $$
declare
  uid alias for $1;
  p alias for $3;
  pins jsonb:=payload->'pins';
  result jsonb; ctx search_context; requested int; n int;
  query tsquery; terms_wanted text[]; needle vector(384);
begin
  if not exists (select 1 from accounts a where a.actor=uid and a.enabled)
    then return '{"error":"denied"}'; end if;
  select count(*) into requested from jsonb_object_keys(pins);
  if requested not between 1 and 5 then return '{"error":"missing"}'; end if;
  -- Pin and lock all members before any score, count, neighbor or citation lookup.
  perform 1 from generations g join revisions r on r.actor=g.actor and r.id=g.revision
    join documents d on d.actor=r.actor and d.id=r.document
    where g.actor=uid and g.published and pins->>g.revision::text=g.id::text
      and not r.removed and d.deleted_at is null order by g.revision for share of g,r,d;
  get diagnostics n = row_count;
  if requested<>n then return '{"error":"stale"}'; end if;

  if op='search_context' then
    select * into ctx from search_context x where x.actor=uid and x.id=(p->>'context_id')::uuid;
    if not found then return '{"error":"missing"}'; end if;
    if ctx.selection<>pins then return '{"error":"stale"}'; end if;
    return ctx.context;
  elsif op='search_remember' then
    insert into search_context(actor,selection,context) values(uid,pins,p->'context') returning * into ctx;
    return jsonb_build_object('context_id',ctx.id);
  elsif op='search_sources' then
    select jsonb_agg(jsonb_build_object('id',c.child->>'id','chunk',c.child,'source',b.source,
             'required',coalesce((select jsonb_agg(neighbor.source order by neighbor.ordinal)
                from blocks neighbor where neighbor.actor=uid and neighbor.revision=c.revision
                and neighbor.generation=c.generation and neighbor.ordinal in
                  (select v::int from jsonb_array_elements_text(c.child->'required') v)),'[]'::jsonb)))
      into result from chunks c join blocks b on b.actor=c.actor and b.revision=c.revision
        and b.generation=c.generation and b.ordinal=c.block
      where c.actor=uid and pins->>c.revision::text=c.generation::text and (p->'ids') ? (c.child->>'id');
    return jsonb_build_object('items',coalesce(result,'[]'::jsonb));
  end if;

  n:=least(100,greatest(1,(p->>'k')::int));
  if op='search_lexical' then
    select array_agg(distinct word) into terms_wanted
      from jsonb_array_elements_text(p->'words') word where word ~ '^[a-z0-9]{1,64}$';
    if terms_wanted is null then return '{"items":[]}'; end if;
    query:=to_tsquery('simple',array_to_string(terms_wanted,' | '));
    -- Document frequency and average length include only these authorized generations.
    with scoped as materialized (
      select c.revision,c.ordinal,c.terms,c.child,(c.child->>'token_count')::float8 len
      from chunks c where c.actor=uid and pins->>c.revision::text=c.generation::text
    ), corpus as (select count(*) total,avg(len) av from scoped),
    hits as (
      select c.revision,c.ordinal,c.len,t.lexeme,cardinality(t.positions) freq,
             count(*) over(partition by t.lexeme) df
      from scoped c cross join lateral unnest(c.terms) t
      where c.terms @@ query and t.lexeme=any(terms_wanted)
    ), ranked as (
      select h.revision,h.ordinal,
       sum(ln(1+(s.total-h.df+0.5)/(h.df+0.5))*h.freq*2.2/
           (h.freq+1.2*(0.25+0.75*h.len/s.av))) score
      from hits h cross join corpus s join scoped target
        on target.revision=h.revision and target.ordinal=h.ordinal
      where p->>'focus' is null or exists(
        select 1 from jsonb_array_elements(target.child->'facts') f
        where f->>'metric'=p->>'focus' and (p->>'period' is null or f->>'period'=p->>'period')
      )
      group by h.revision,h.ordinal
      order by score desc,h.revision,h.ordinal limit n
    )
    select jsonb_agg(jsonb_build_object('chunk',c.child,'score',t.score)
       order by t.score desc,t.revision,t.ordinal) into result from ranked t
       join chunks c on c.actor=uid and c.revision=t.revision and c.ordinal=t.ordinal
         and pins->>c.revision::text=c.generation::text;
  elsif op='search_dense' then
    needle:=(p->>'vector')::vector;
    with permitted as materialized (
      select c.child,c.embedding,c.revision,c.ordinal from chunks c
      join generations g on g.actor=c.actor and g.id=c.generation and g.revision=c.revision
      where c.actor=uid and pins->>c.revision::text=c.generation::text and c.embedding is not null
         and g.policy->>'encoder'=p->>'encoder'
    ), ranked as (
      select child,1-(embedding <=> needle) score,revision,ordinal from permitted
      order by score desc,revision,ordinal limit n
    )
    select jsonb_agg(jsonb_build_object('chunk',child,'score',score) order by score desc,revision,ordinal)
      into result from ranked;
  elsif op='search_sections' then
    with sections as (
      select c.child,c.revision,c.ordinal,
       row_number() over (partition by c.revision,b.source->'heading' order by c.ordinal) item
      from chunks c join blocks b on b.actor=c.actor and b.revision=c.revision and b.generation=c.generation
        and b.ordinal=c.block where c.actor=uid and pins->>c.revision::text=c.generation::text
    ), ranked as (
      select *,row_number() over(partition by revision order by item,ordinal) pos from sections
    )
    select jsonb_build_object(
      'items',(select jsonb_agg(jsonb_build_object('chunk',t.child,'score',1.0/t.pos) order by t.pos,t.revision)
        from (select * from ranked order by pos,revision limit n) t),
      'total',(select count(*) from sections),
      'section_count',(select count(*) from sections where item=1),
      'sections',(select jsonb_agg(jsonb_build_object('revision',s.revision,'heading',s.child->'heading'))
        from (select revision,child from sections where item=1 order by revision,ordinal limit 48) s)
    ) into result;
    return result;
  else return '{"error":"missing"}';
  end if;
  return jsonb_build_object('items',coalesce(result,'[]'::jsonb));
end $$;
revoke all on function public.finpilot_search(uuid,text,jsonb) from public,anon,authenticated;
grant execute on function public.finpilot_search(uuid,text,jsonb) to service_role;
commit;
