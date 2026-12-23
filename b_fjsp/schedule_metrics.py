"""从输入和最终任务独立重算指标，不读取解码器状态及缓存事件。"""
from decimal import Decimal

ZERO = Decimal(0)


def derive_spray_events(instance, tasks):
    """按设备实际时间顺序重建历史，返回换洗事件和各任务应有前处理。"""
    events, pretreatments = [], {}
    rules = instance.config.rules
    for mid, initial in instance.machine_initial_states_by_id.items():
        if instance.machines_by_id[mid].machine_type != "spray_dryer":
            continue
        previous_material = initial.last_material_type
        previous_grade = initial.last_particle_grade
        previous_code = initial.last_material_code
        cumulative = initial.qty_since_wash_kg
        last_wash = initial.last_wash_end_min
        sequence = sorted((t for t in tasks if t.machine_id == mid),
                          key=lambda t: (t.occupation_start_min, t.task_id))
        for task in sequence:
            member = task.members[0]
            job = instance.jobs_by_id[instance.operations_by_id[member.operation_id].job_id]
            # 使用实际输入需求及成员重量重建累计量，不信任任务声称的换洗类型。
            wash = ((previous_material is not None and previous_material != job.material_type)
                    or (previous_grade == "coarse" and job.particle_grade == "fine")
                    or cumulative + member.qty_kg >= rules.spray_wash_threshold_kg)
            change = previous_code is not None and previous_code != job.material_code
            kind = "wash" if wash else "change" if change else "none"
            work = rules.spray_wash_min if wash else rules.spray_change_min if change else ZERO
            pretreatments[task.task_id] = work
            if wash:
                phase = next(p for p in task.phases if p.kind == "pretreatment")
                events.append(dict(machine_id=mid, operation_id=member.operation_id,
                                   start_min=phase.start_min, end_min=phase.end_min,
                                   interval_min=None if last_wash is None else phase.start_min - last_wash,
                                   kind=kind))
                last_wash = phase.end_min
                cumulative = ZERO
            elif change:
                events.append(dict(machine_id=mid, operation_id=member.operation_id,
                                   start_min=task.occupation_start_min, kind=kind))
            cumulative += member.qty_kg
            previous_material, previous_grade, previous_code = (
                job.material_type, job.particle_grade, job.material_code)
    events.sort(key=lambda e: (e["start_min"], e["machine_id"], e["operation_id"]))
    return events, pretreatments


def recompute_metrics(instance, tasks, *, complete):
    """对结构与约束已通过的任务计算两层目标，部分排程的完整 F2 留空。"""
    events, _ = derive_spray_events(instance, tasks)
    washes = [{k: v for k, v in e.items() if k != "kind"} for e in events if e["kind"] == "wash"]
    change_count = sum(e["kind"] == "change" for e in events)
    rules, objective = instance.config.rules, instance.config.objective
    cost = len(washes) * rules.spray_wash_min + change_count * rules.spray_change_min
    interval = max((e["interval_min"] for e in washes if e["interval_min"] is not None), default=ZERO)
    final, unavailable = {}, []
    for jid, route in instance.operations_by_job.items():
        op = route[-1]
        if op.operation_id in instance.operation_initial_states_by_id:
            unavailable.append(jid)
            continue
        allocations = [(member, task) for task in tasks for member in task.members
                       if member.operation_id == op.operation_id]
        if sum(m.qty_units for m, _ in allocations) != op.required_qty_units:
            continue
        final[jid] = dict(
            weighted_production_end_min=sum((m.qty_kg * t.production_end_min for m, t in allocations), ZERO)
            / op.required_qty_kg,
            last_production_end_min=max(t.production_end_min for _, t in allocations),
            flow_ready_min=max(m.flow_ready_min for m, _ in allocations))
    values = dict(wash_count=len(washes), change_count=change_count, change_and_wash_min=cost,
                  max_wash_interval_min=interval, wash_events=washes,
                  f1=objective.alpha * cost / objective.k1 + objective.beta * interval / objective.k2,
                  job_completion=final,
                  f2=sum((v["weighted_production_end_min"] for v in final.values()), ZERO)
                  if complete and not unavailable else None)
    return values, unavailable
