"""输入实例与运行状态分离。提交通过版本校验并一次替换完整状态。"""
from copy import deepcopy
from contextlib import contextmanager
from dataclasses import asdict
from decimal import Decimal
from threading import RLock

from .schedule import CommitReceipt, DecodeFailure, SchedulePlan

ZERO = Decimal(0)


class ScheduleState:
    """持有一个实例的可变部分排程，锁保护试排快照与原子提交。"""
    def __init__(self, instance):
        """从输入历史初始化余量、流转和设备状态，创建独立状态身份。"""
        self.instance = instance
        self._token = object()  # 区分内容相同但独立创建的状态，防止跨状态提交
        self._lock = RLock()
        self._version = 0
        initial = instance.operation_initial_states_by_id
        # 初始覆盖工序本轮余量为零；其确定流转时刻用于后序就绪计算。
        self._data = dict(
            remaining={op: 0 if op in initial else row.required_qty_units
                       for op, row in instance.operations_by_id.items()},
            flow={op: row.flow_ready_min for op, row in initial.items()},
            machines={mid: asdict(row) for mid, row in instance.machine_initial_states_by_id.items()},
            tasks=[], wash_events=[], change_count=0)

    @property
    def version(self):
        """读取当前提交版本，每次成功提交只增加一次。"""
        with self._lock:
            return self._version

    def snapshot(self):
        """返回深拷贝快照，调用方的修改不会影响运行状态。"""
        with self._lock:
            return deepcopy(self._data)

    @contextmanager
    def read_transaction(self):
        """锁定同一状态版本并提供独立快照，期间允许可重入的只读试排。"""
        with self._lock:
            yield self._version, deepcopy(self._data)

    def clone(self):
        """复制排程内容用于独立试排，新状态具有独立身份。"""
        with self._lock:
            state = ScheduleState(self.instance)
            state._data = deepcopy(self._data)
            state._version = self._version
            return state


def create_initial_state(instance):
    """为只读实例创建一份全新的运行状态。"""
    return ScheduleState(instance)


def apply_tasks(instance, data, tasks):
    """仅修改调用方持有的私有副本。"""
    for task in tasks:
        machine = data["machines"][task.machine_id]
        if task.occupation_start_min < machine["available_min"]:
            raise DecodeFailure("overlaps_occupation", "任务与设备已有占用冲突")
        machine["available_min"] = task.release_min
        for member in task.members:
            op = member.operation_id
            if not 0 < member.qty_units <= data["remaining"][op]:
                raise DecodeFailure("invalid_quantity", "任务分配量超过剩余量")
            data["remaining"][op] -= member.qty_units
            data["flow"][op] = max(data["flow"].get(op, ZERO), member.flow_ready_min)
        data["tasks"].append(task)
        # 喷雾历史按设备序列末端逐单更新，供下一次候选试排比较。
        if task.operation_code == "Z0549":
            from .joint_decoder import spray_setup
            op = task.members[0].operation_id
            kind, _, _ = spray_setup(instance, data, op, task.machine_id)
            job = instance.jobs_by_id[instance.operations_by_id[op].job_id]
            # 只有可信上次洗塔结束才能形成完整间隔，历史未知时保留 None。
            if kind == "wash":
                setup = next(p for p in task.phases if p.kind == "setup")
                previous = machine["last_wash_end_min"]
                data["wash_events"].append(dict(
                    machine_id=task.machine_id, operation_id=op,
                    start_min=task.occupation_start_min, end_min=setup.start_min,
                    interval_min=None if previous is None else task.occupation_start_min - previous))
                machine["last_wash_end_min"] = setup.start_min
                machine["qty_since_wash_kg"] = ZERO
            if kind == "change":
                data["change_count"] += 1
            machine.update(last_material_code=job.material_code, last_material_type=job.material_type,
                           last_particle_grade=job.particle_grade, is_clean_start=False,
                           qty_since_wash_kg=machine["qty_since_wash_kg"] + task.members[0].qty_kg)


def commit(instance, state, plan):
    """锁内验证计划来源并重算，一次替换状态，拒绝过期或伪造计划。"""
    from .decoder import preview
    with state._lock:
        if not isinstance(plan, SchedulePlan):
            raise DecodeFailure("invalid_plan", "提交对象必须为试排计划", "INVALID_ACTION")
        if (plan.instance is not instance or state.instance is not instance or
                plan.state_token is not state._token or plan.state_version != state._version or
                plan.rule_version != instance.config.rule_version):
            raise DecodeFailure("stale_plan", "计划实例或状态版本不匹配")
        # 重算可以拒绝调用方伪造、替换任务的计划，且始终基于锁内同一版本。
        current = preview(instance, state, plan.action)
        if current.plan is None or current.plan != plan:
            raise DecodeFailure("invalid_plan", "计划与当前确定性试排结果不一致")
        # 所有变更先写入私有副本，任何中途失败均不会污染正式状态。
        updated = deepcopy(state._data)
        apply_tasks(instance, updated, plan.tasks)
        state._data = updated
        state._version += 1
        return CommitReceipt(state._version, tuple(t.task_id for t in plan.tasks))


def metrics(instance, state):
    """从已提交任务和换洗事件重算两层目标及工单完工汇总。"""
    data = state.snapshot()
    rules, objective = instance.config.rules, instance.config.objective
    washes = data["wash_events"]
    cost = rules.spray_wash_min * len(washes) + rules.spray_change_min * data["change_count"]
    interval = max((w["interval_min"] for w in washes if w["interval_min"] is not None), default=ZERO)
    # 对末道各子任务按原工单重量加权，后置时长只保留在流转汇总中。
    final = {}
    for jid, route in instance.operations_by_job.items():
        op = route[-1]
        allocations = [(m.qty_kg, t.production_end_min) for t in data["tasks"]
                       for m in t.members if m.operation_id == op.operation_id]
        if allocations and data["remaining"][op.operation_id] == 0:
            final[jid] = dict(
                weighted_production_end_min=sum(q * end for q, end in allocations) / op.required_qty_kg,
                last_production_end_min=max(end for _, end in allocations),
                flow_ready_min=data["flow"][op.operation_id])
        elif op.operation_id in instance.operation_initial_states_by_id:
            # 初始表没有库存工单完整生产结束历史，拒绝伪造该目标。
            raise DecodeFailure("missing_completion_history", "末道已覆盖工单缺少生产完工目标历史")
    return dict(wash_count=len(washes), change_count=data["change_count"],
                change_and_wash_min=cost, max_wash_interval_min=interval, wash_events=washes,
                f1=objective.alpha * cost / objective.k1 + objective.beta * interval / objective.k2,
                job_completion=final,
                f2=sum((v["weighted_production_end_min"] for v in final.values()), ZERO)
                if not any(data["remaining"].values()) else None)
