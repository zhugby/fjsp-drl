"""从只读实例与观察提取特征，数值占位总是伴随是否已知或适用标记。"""
from dataclasses import asdict
from decimal import Decimal, ROUND_CEILING

from ..joint_decoder import spray_setup


def scaled(value, scale):
    """保留历史负时刻的符号，缺失值用零占位，由旁边标记区分。"""
    return float(value) / scale if value is not None else 0.0


def processing(instance, opid, mid, qty):
    """复用输入产能口径计算基础生产时间，球磨检测单独作为特征。"""
    option = instance.options_by_pair[(opid, mid)]
    if option.processing_mode == "fixed":
        return option.fixed_processing_min
    return (qty * 60 / option.rate_kg_per_hour).to_integral_value(rounding=ROUND_CEILING)


def reference_weight(instance, op, observed, mid):
    """批处理采用设备容量内的参考份额，常规工序采用整道需求。"""
    qty = observed.remaining_qty_units * instance.config.weight_step_kg
    capacity = instance.machines_by_id[mid].batch_capacity_kg
    return min(qty, capacity) if capacity is not None else op.required_qty_kg


def operation_features(instance, op, observed, schema):
    """工序节点同时描述原始需求、本轮进度、前序资格和加工灵活性。"""
    route = instance.operations_by_job[op.job_id]
    step = instance.config.weight_step_kg
    times = [processing(instance, op.operation_id, o.machine_id,
                        reference_weight(instance, op, observed, o.machine_id))
             for o in instance.options_by_operation[op.operation_id]]
    remaining = observed.remaining_qty_units
    allocated = observed.allocated_qty_units
    return [
        op.seq_no / len(route), op.seq_no == len(route), op.operation_code in ("Z0548", "Z0549"),
        scaled(op.required_qty_kg, schema.weight_scale),
        scaled(allocated * step, schema.weight_scale), scaled(remaining * step, schema.weight_scale),
        scaled(observed.initial_covered_qty_units * step, schema.weight_scale),
        remaining / op.required_qty_units, scaled(op.material_ready_min, schema.time_scale),
        scaled(observed.ready_min, schema.time_scale), observed.ready_min is not None,
        scaled(observed.latest_flow_ready_min, schema.time_scale), observed.latest_flow_ready_min is not None,
        observed.predecessor_fully_allocated, observed.scope == "inventory_covered", observed.scope == "in_progress",
        observed.scope == "pending" and allocated == 0 and remaining > 0,
        allocated > 0 and remaining > 0, allocated == op.required_qty_units,
        len(times) / schema.count_scale, scaled(min(times) if times else None, schema.time_scale),
        scaled(sum(times) / len(times) if times else None, schema.time_scale),
    ]


def machine_features(instance, machine, observed, operations, schema):
    """日历摘要以设备末端释放为锚点，避免引入虚构物理时间。"""
    windows = instance.calendars_by_machine[machine.machine_id]
    future = [w for w in windows if w.end_min > observed.available_min]
    neighbors = [op for op, state in operations.items() if state.remaining_qty_units > 0 and
                 (op, machine.machine_id) in instance.options_by_pair]
    total = sum(operations[op].remaining_qty_units for op in neighbors) * instance.config.weight_step_kg
    spray = machine.machine_type == "spray_dryer"
    return [
        scaled(machine.batch_capacity_kg, schema.weight_scale), machine.batch_capacity_kg is not None,
        scaled(observed.available_min, schema.time_scale), observed.task_count / schema.count_scale,
        scaled(observed.occupation_min, schema.time_scale),
        scaled(max(future[0].start_min, observed.available_min) if future else None, schema.time_scale),
        scaled(future[0].end_min - max(future[0].start_min, observed.available_min) if future else None, schema.time_scale),
        scaled(sum((w.end_min - max(w.start_min, observed.available_min) for w in future), Decimal(0)), schema.time_scale),
        bool(future), len(neighbors) / schema.count_scale, scaled(total, schema.weight_scale),
        spray, scaled(observed.qty_since_wash_kg, schema.weight_scale),
        float(observed.qty_since_wash_kg / instance.config.rules.spray_wash_threshold_kg) if spray else 0,
        scaled(observed.last_wash_end_min, schema.time_scale), observed.last_wash_end_min is not None,
    ]


def pair_features(instance, opid, mid, operations, machines, schema):
    """加工边保留参考时长与显式相同关系，未知类别也不会丢失换型信息。"""
    op, observed = instance.operations_by_id[opid], operations[opid]
    option = instance.options_by_pair[(opid, mid)]
    machine = machines[mid]
    capacity = instance.machines_by_id[mid].batch_capacity_kg
    qty = reference_weight(instance, op, observed, mid)
    applicable = op.operation_code == "Z0549" and observed.remaining_qty_units > 0
    job = instance.jobs_by_id[op.job_id]
    prep = Decimal(0)
    if applicable:
        # 直接复用现有纯换洗规则，适配观察中的历史，不访问环境私有状态。
        _, prep, _ = spray_setup(instance, {"machines": {mid: asdict(machine)}}, opid, mid)
    return [
        scaled(option.intrinsic_setup_min, schema.time_scale),
        scaled(processing(instance, opid, mid, qty), schema.time_scale), option.processing_mode == "rate",
        scaled(instance.config.rules.ball_detection_min if op.operation_code == "Z0548" else 0, schema.time_scale),
        scaled(option.post_process_min, schema.time_scale), scaled(capacity, schema.weight_scale),
        scaled(qty, schema.weight_scale), float(qty / capacity) if capacity else 0,
        scaled(machine.available_min - observed.ready_min if observed.ready_min is not None else None, schema.time_scale),
        observed.ready_min is not None, applicable,
        applicable and machine.last_material_code == job.material_code,
        applicable and machine.last_material_type == job.material_type,
        applicable and machine.last_particle_grade == "coarse" and job.particle_grade == "fine",
        applicable and machine.qty_since_wash_kg + op.required_qty_kg >= instance.config.rules.spray_wash_threshold_kg,
        scaled(prep, schema.time_scale), True,
    ]


def global_features(observation, schema):
    """阶段二约束及目标进入全局上下文，尺度在整个模型生命周期内固定。"""
    values = observation.objectives
    limit = observation.f1_limit
    return [
        float(values.f1), scaled(values.f2_contribution, schema.time_scale),
        values.wash_count / schema.count_scale, values.change_count / schema.count_scale,
        scaled(values.change_and_wash_min, schema.time_scale),
        scaled(values.max_wash_interval_min, schema.time_scale), observation.stage == "stage2",
        float(limit) if limit is not None else 0, limit is not None,
        float(limit - values.f1) if limit is not None else 0, float(observation.f1_tolerance),
        scaled(observation.f2_scale, schema.time_scale), observation.decision_step / schema.count_scale,
        not any(o.remaining_qty_units for o in observation.operations),
    ]


def candidate_features(candidate, instance, schema):
    """候选时间只取成功试排任务；失败候选的所有时间占位由 trial_valid 标记。"""
    tasks = candidate.tasks
    if tasks:
        start = min(t.occupation_start_min for t in tasks)
        end = max(t.production_end_min for t in tasks)
        release = max(t.release_min for t in tasks)
        flow = max(m.flow_ready_min for t in tasks for m in t.members)
        effective = sum(p.work_min for t in tasks for p in t.phases)
        occupation = sum(t.release_min - t.occupation_start_min for t in tasks)
        spray = next((t for t in tasks if t.operation_code == "Z0549"), None)
        anchor = next(p.start_min for p in spray.phases if p.kind == "setup") if spray else None
        prep = sum(p.work_min for t in tasks for p in t.phases if p.kind == "pretreatment")
        transport = sum(p.work_min for t in tasks for p in t.phases if p.kind == "transport")
        # 联排两道工序的重量相同，只按末个任务统计一次决策所处理的重量。
        qty = sum(m.qty_kg for m in tasks[-1].members)
        count = len(tasks[-1].members)
        capacity = instance.machines_by_id[tasks[-1].machine_id].batch_capacity_kg
        mixing = tasks[-1].operation_code == "Z0706"
        sinter = tasks[-1].operation_code == "Z0557"
    else:
        start = end = release = flow = effective = occupation = prep = transport = qty = count = 0
        anchor, capacity, mixing, sinter = None, None, False, False
    return [
        bool(tasks), scaled(start, schema.time_scale), scaled(end, schema.time_scale),
        scaled(release, schema.time_scale), scaled(flow, schema.time_scale),
        scaled(effective, schema.time_scale), scaled(occupation, schema.time_scale),
        scaled(anchor, schema.time_scale), anchor is not None,
        scaled(prep, schema.time_scale), scaled(transport, schema.time_scale),
        scaled(qty, schema.weight_scale), count / schema.count_scale, float(qty / capacity) if capacity else 0,
        float(candidate.delta_f1) if candidate.delta_f1 is not None else 0,
        scaled(candidate.delta_f2, schema.time_scale), candidate.action_type == "wip_spray", mixing, sinter,
    ]
