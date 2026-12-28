-- One immutable selection per thread. The browser never receives table access.
begin;
create table finpilot.threads (
  actor uuid references finpilot.accounts, id uuid default gen_random_uuid(),
  pins jsonb not null, primary key(actor,id)
);
create table finpilot.turns (
  actor uuid, id uuid, thread uuid not null, ordinal bigint generated always as identity,
  question text not null, depth text not null, processing text not null,
  stage text not null default 'running' check(stage in ('running','complete','failed','cancelled')),
  answer jsonb, error_code text, created_at timestamptz not null default now(),
  primary key(actor,id), foreign key(actor,thread) references finpilot.threads on delete cascade
);
create index turns_by_thread on finpilot.turns(actor,thread,ordinal desc);
create unique index one_running_turn on finpilot.turns(actor,thread) where stage='running';

-- Receipts contain no question, selection or document text. Erasing a conversation must
-- not authorize a replay or release a potentially billable request.
create table finpilot.turn_keys (
  actor uuid references finpilot.accounts, key uuid, id uuid default gen_random_uuid(),
  fingerprint text not null, primary key(actor,key), unique(actor,id)
);
create table finpilot.dispatches (
  actor uuid, id uuid, session_id uuid not null, reserved numeric not null check(reserved>0),
  charged numeric check(charged>=0), created_at timestamptz not null default now(),
  primary key(actor,id), foreign key(actor,id) references finpilot.turn_keys(actor,id)
);
create index dispatch_session on finpilot.dispatches(actor,session_id);
alter table finpilot.threads enable row level security;
alter table finpilot.turns enable row level security;
alter table finpilot.turn_keys enable row level security;
alter table finpilot.dispatches enable row level security;
revoke all on finpilot.threads,finpilot.turns,finpilot.turn_keys,finpilot.dispatches from public,anon,authenticated;

create function finpilot.forget_removed_revision() returns trigger
language plpgsql set search_path=pg_catalog,finpilot as $$
begin
  delete from threads x where x.actor=old.actor and x.pins ? old.id::text;
  delete from search_context x where x.actor=old.actor and x.selection ? old.id::text;
  return new;
end $$;
create trigger forget_revoked after update of removed on finpilot.revisions
  for each row when (new.removed and not old.removed) execute function finpilot.forget_removed_revision();

create function finpilot.valid_pins(uid uuid, pins jsonb) returns boolean
language sql stable set search_path=pg_catalog,finpilot as $$
  select jsonb_typeof(pins)='object' and (select count(*) from jsonb_object_keys(pins)) between 1 and 5
    and not exists(select 1 from jsonb_each_text(pins) k where not exists (
      select 1 from generations g join revisions r on r.actor=g.actor and r.id=g.revision
        join documents d on d.actor=r.actor and d.id=r.document
      where g.actor=uid and g.revision=k.key::uuid and g.id=k.value::uuid
        and g.published and not r.removed and d.deleted_at is null))
$$;
revoke all on function finpilot.valid_pins(uuid,jsonb) from public,anon,authenticated;

create function public.finpilot_dialog(actor uuid,op text,payload jsonb)
returns jsonb language plpgsql security definer set search_path=pg_catalog,finpilot as $$
declare
  uid alias for $1;
  p alias for $3;
  t threads;
  q turns;
  receipt turn_keys;
  result jsonb;
  previous uuid;
  remaining numeric;
  sid uuid := (payload->>'session_id')::uuid;
  rid uuid := (payload->>'run')::uuid;
  tid uuid := (payload->>'thread')::uuid;
  owns boolean;
begin
  -- Serialize claims, debits and deletion against this account only. No external calls under lock.
  select a.is_owner into owns from accounts a where a.actor=uid and a.enabled for update;
  if not found then return '{"error":"denied"}'; end if;
  if op='dialog_settle' then
    -- A lost response or invalid usage stays unresolved until independently reconciled.
    update dispatches x set charged=(p->>'actual')::numeric
      where x.actor=uid and x.id=rid and x.session_id=sid and x.charged is null
      and (p->>'actual')::numeric between 0 and x.reserved;
    if not found then return '{"error":"uncertain"}'; end if;
    return '{}';
  end if;
  if op in ('dialog_balance','dialog_debit') then
    if not owns or sid is null then return '{"error":"denied"}'; end if;
    if exists(select 1 from dispatches x where x.actor=uid and x.charged is null)
      then return '{"error":"uncertain"}'; end if;
    select greatest(0, (p->>'limit')::numeric-coalesce(sum(x.charged),0)) into remaining
      from dispatches x where x.actor=uid and x.session_id=sid;
    if op='dialog_balance' then return jsonb_build_object('remaining',remaining::text); end if;
  end if;
  -- An abandoned worker never reposts its model request on restart.
  update turns x set stage='failed',error_code='interrupted' where x.actor=uid
    and x.stage='running' and x.created_at<clock_timestamp()-interval '10 minutes';
  if op='dialog_list' then
    select jsonb_agg(to_jsonb(z) order by z.position desc) into result from (
      select h.id, h.pins, left(first_turn.question,90) title,
             last_turn.ordinal position,last_turn.stage,last_turn.created_at
        from threads h join lateral (select * from turns x where x.actor=uid and x.thread=h.id
          order by x.ordinal desc limit 1) last_turn on true
        join lateral (select question from turns x where x.actor=uid and x.thread=h.id
          order by x.ordinal limit 1) first_turn on true
        where h.actor=uid and valid_pins(uid,h.pins)
          and (p->>'before' is null or last_turn.ordinal<(p->>'before')::bigint)
        order by last_turn.ordinal desc limit 31
    ) z;
    return jsonb_build_object('items',coalesce(result,'[]'::jsonb));
  end if;
  if op in ('dialog_start','dialog_replay') then
    select * into receipt from turn_keys x where x.actor=uid and x.key=(p->>'key')::uuid;
    if found then
      if receipt.fingerprint<>p->>'fingerprint' then return '{"error":"conflict"}'; end if;
      rid:=receipt.id;
    else
      if op='dialog_replay' then return '{}'; end if;
      if not valid_pins(uid,p->'pins') then return '{"error":"stale"}'; end if;
      if (select count(*) from turns x where x.actor=uid and x.stage='running')>=3
        then return '{"error":"question_busy"}'; end if;
      if tid is null then
        insert into threads(actor,pins) values(uid,p->'pins') returning * into t;
      else
        select * into t from threads x where x.actor=uid and x.id=tid;
        if not found then return '{"error":"missing"}'; end if;
        if t.pins<>p->'pins' then return '{"error":"stale"}'; end if;
        if exists(select 1 from turns x where x.actor=uid and x.thread=tid and x.stage='running')
          then return '{"error":"question_busy"}'; end if;
        select (x.answer->>'context_id')::uuid into previous from turns x
          where x.actor=uid and x.thread=tid and x.stage='complete' and x.answer->>'context_id' is not null
          order by x.ordinal desc limit 1;
      end if;
      insert into turn_keys(actor,key,fingerprint) values(uid,(p->>'key')::uuid,p->>'fingerprint') returning * into receipt;
      insert into turns(actor,id,thread,question,depth,processing)
        values(uid,receipt.id,t.id,p->>'question',p->>'depth',p->>'processing') returning * into q;
      return jsonb_build_object('id',q.id,'thread',t.id,'stage',q.stage,'created',true,'context_id',previous);
    end if;
  end if;
  if rid is not null then
    select * into q from turns x where x.actor=uid and x.id=rid;
    if not found then return '{"error":"missing"}'; end if;
    tid:=q.thread;
  end if;
  select * into t from threads x where x.actor=uid and x.id=tid;
  if not found then return '{"error":"missing"}'; end if;
  if op='dialog_delete' then
    delete from search_context c where c.actor=uid and c.id in
      (select (x.answer->>'context_id')::uuid from turns x where x.actor=uid and x.thread=tid);
    delete from threads x where x.actor=uid and x.id=tid;
    return '{"stage":"deleted"}';
  end if;
  if not valid_pins(uid,t.pins) then return '{"error":"stale"}'; end if;
  if op='dialog_history' then
    select jsonb_agg(to_jsonb(z) order by z.ordinal desc) into result from (
      select x.id,x.thread,x.ordinal,x.question,x.depth,x.processing,x.stage,x.answer,x.error_code,x.created_at
      from turns x where x.actor=uid and x.thread=tid
        and (p->>'before' is null or x.ordinal<(p->>'before')::bigint)
      order by x.ordinal desc limit 11
    ) z;
    return jsonb_build_object('pins',t.pins,'items',coalesce(result,'[]'::jsonb),
      'documents',(select jsonb_object_agg(r.id::text,r.document) from revisions r
        where r.actor=uid and t.pins ? r.id::text));
  elsif op in ('dialog_check','dialog_start','dialog_replay') then
    return jsonb_build_object('id',q.id,'thread',t.id,'stage',q.stage,'created',false);
  elsif op='dialog_debit' then
    if q.stage<>'running' or q.processing<>'sarvam' or exists(
      select 1 from dispatches x where x.actor=uid and x.id=rid) then return '{"error":"stale"}'; end if;
    if not ((p->>'amount')::numeric>0 and (p->>'amount')::numeric<=remaining)
      then return '{"error":"budget"}'; end if;
    insert into dispatches(actor,id,session_id,reserved) values(uid,rid,sid,(p->>'amount')::numeric);
    return '{}';
  elsif op in ('dialog_cancel','dialog_finish','dialog_fail') and q.stage='running' then
    update turns x set
      stage=case op when 'dialog_cancel' then 'cancelled' when 'dialog_finish' then 'complete' else 'failed' end,
      error_code=p->>'error_code', answer=case when op='dialog_finish' then p->'answer' end
      where x.actor=uid and x.id=rid returning * into q;
  elsif op not in ('dialog_get','dialog_cancel','dialog_finish','dialog_fail') then
    return '{"error":"missing"}';
  end if;
  return (to_jsonb(q)-'actor') || jsonb_build_object('pins',t.pins);
end $$;
revoke all on function public.finpilot_dialog(uuid,text,jsonb) from public,anon,authenticated;
grant execute on function public.finpilot_dialog(uuid,text,jsonb) to service_role;
commit;
