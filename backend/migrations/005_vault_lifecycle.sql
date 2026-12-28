-- Keep the V6 RPC contracts. Clean up abandoned data in the transaction that revokes it.
begin;
create index vault_cleanup_due on finpilot.jobs(updated_at) where stage='deleting';
create index vault_revision_dependency on finpilot.threads using gin(pins);
create index vault_context_dependency on finpilot.search_context using gin(selection);

create or replace function finpilot.invalidate_context() returns trigger
language plpgsql set search_path=pg_catalog,finpilot as $$
begin
  -- A cancelled rebuild must not destroy the still-published follow-up context.
  if old.published then
    delete from search_context x where x.actor=old.actor
      and x.selection->>old.revision::text=old.id::text;
    -- Keep only the opaque stale thread/receipt so an old link reports a changed
    -- generation and a network retry cannot start another paid call.
    update turns x set question='',answer=null,stage='failed',error_code='stale'
      from threads t where x.actor=old.actor and t.actor=x.actor and t.id=x.thread
        and t.pins->>old.revision::text=old.id::text;
  end if;
  return old;
end $$;

create function finpilot.sweep_job() returns trigger
language plpgsql set search_path=pg_catalog,finpilot as $$
begin
  if new.stage='deleting' then
    -- Remove text, vectors and searchable rows even if Storage is temporarily down.
    delete from generations g where g.actor=new.actor and g.revision=new.revision;
    if old.stage='uploading' then
      -- The PUT may still be on the wire. Require a second object removal after the grace period.
      new.expires:=clock_timestamp()+interval '5 minutes';
    elsif old.stage='deleting' then
      new.expires:=old.expires;
    end if;
  elsif new.stage in ('cancelled','failed','rejected','needs_ocr','validating') then
    delete from generations g where g.actor=new.actor and g.revision=new.revision and not g.published;
  end if;
  return new;
end $$;
create trigger sweep_job_artifacts before update of stage on finpilot.jobs
  for each row execute function finpilot.sweep_job();
revoke all on function finpilot.sweep_job() from public,anon,authenticated;

-- A worker can finish a prior, authorized deletion after the account was disabled.
-- Never return any live filename, original text, or non-tombstoned revision.
create function public.finpilot_maintenance(actor uuid,op text,payload jsonb)
returns jsonb language plpgsql security definer set search_path=pg_catalog,finpilot as $$
declare
  uid uuid := $1;
  doc uuid;
  objects jsonb;
begin
  if op='maintenance_claim' and uid='00000000-0000-0000-0000-000000000000' then
    select d.actor,d.id into uid,doc
      from jobs j join revisions r on r.actor=j.actor and r.id=j.revision
      join documents d on d.actor=r.actor and d.id=r.document
      where j.stage='deleting' and j.updated_at<clock_timestamp()-interval '5 minutes'
        and r.removed and d.deleted_at is not null
      order by j.updated_at,d.id limit 1 for update of d skip locked;
    if not found then return '{}'; end if;
    update jobs j set updated_at=clock_timestamp()
      from revisions r where j.actor=uid and r.actor=j.actor and r.document=doc
        and r.removed and j.revision=r.id and j.stage='deleting';
    select jsonb_agg(r.id) into objects from revisions r
      where r.actor=uid and r.document=doc and r.removed;
    return jsonb_build_object('actor',uid,'document',doc,'revisions',objects);
  elsif op='maintenance_finish' then
    doc:=(payload->>'document')::uuid;
    perform 1 from documents d where d.actor=uid and d.id=doc and d.deleted_at is not null for update;
    if not found then return '{"error":"missing"}'; end if;
    if exists(select 1 from revisions r left join jobs j on j.actor=r.actor and j.revision=r.id
      where r.actor=uid and r.document=doc and (not r.removed or j.stage is distinct from 'deleting'
        or j.expires>clock_timestamp())) then return '{"stage":"deleting"}'; end if;
    delete from documents d where d.actor=uid and d.id=doc and d.deleted_at is not null;
    return '{"stage":"deleted"}';
  end if;
  return '{"error":"denied"}';
end $$;
revoke all on function public.finpilot_maintenance(uuid,text,jsonb) from public,anon,authenticated;
grant execute on function public.finpilot_maintenance(uuid,text,jsonb) to service_role;

-- Clean up pre-upgrade interruptions without removing any live generation.
delete from finpilot.generations g using finpilot.jobs j
  where j.actor=g.actor and j.revision=g.revision and
    (j.stage='deleting' or (not g.published and j.stage in ('cancelled','failed','rejected','needs_ocr')));
commit;
