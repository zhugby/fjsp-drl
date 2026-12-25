"""复用已验收上游安排，按就绪时间重排末道烧结的确定性规则基线。"""
from dataclasses import dataclass, replace
from time import monotonic

from .actions import BatchAction, BatchMember
from .decoder import preview
from .regular_decoder import ready
from .schedule_validator import validate_schedule
from .state import apply_tasks, commit, create_initial_state


@dataclass(frozen=True)
class SinteringBaselineResult:
    """记录完整输出及输入依赖；这是带上游方案的后处理基线。"""
    tasks: tuple
    report: object
    input_f2: object
    elapsed_seconds: float
    source: str = "ready_sinter_postprocess"


def ready_priority_sintering(instance, tasks):
    """保留全部非末道烧结任务，逐工单就绪排序并选择较早生产完工的炉。"""
    started = monotonic()
    tasks = tuple(tasks)
    original = validate_schedule(instance, tasks)
    if not original.valid or not original.complete:
        raise ValueError("烧结重排须输入独立验收通过的完整排程")
    final_ids = {route[-1].operation_id for route in instance.operations_by_job.values()
                 if route[-1].operation_code == "Z0557"}
    kept = [t for t in tasks if not any(m.operation_id in final_ids for m in t.members)]
    if any(t.operation_code == "Z0557" and any(m.operation_id not in final_ids for m in t.members)
           for t in tasks):
        raise ValueError("当前基线仅支持末道烧结，不支持中间烧结与末道混批")
    state = create_initial_state(instance)
    # 统一重编号，避免保留上游中的旧编号与新建末道任务冲突。
    kept.sort(key=lambda t: (t.occupation_start_min, t.machine_id, t.task_id))
    apply_tasks(instance, state._data,
                tuple(replace(t, task_id=f"T{index:05d}") for index, t in enumerate(kept, 1)))
    pending = [op for op in final_ids if state._data["remaining"][op]]
    pending.sort(key=lambda op: (ready(instance, state._data, op), op))
    for op in pending:
        while state._data["remaining"][op]:
            plans = []
            for option in sorted(instance.options_by_operation[op], key=lambda o: o.machine_id):
                capacity = instance.machines_by_id[option.machine_id].batch_capacity_units
                qty = min(state._data["remaining"][op], capacity)
                action = BatchAction(option.machine_id, (BatchMember(op, qty),))
                result = preview(instance, state, action)
                if result.plan is not None:
                    plans.append(result.plan)
            if not plans:
                raise ValueError(f"就绪优先烧结在有限日历内找不到可行炉 {op}")
            plan = min(plans, key=lambda p: (p.tasks[0].production_end_min,
                                            p.tasks[0].release_min, p.tasks[0].machine_id))
            commit(instance, state, plan)
    result_tasks = tuple(state._data["tasks"])
    report = validate_schedule(instance, result_tasks)
    if not report.valid or not report.complete:
        raise ValueError(f"重排结果未通过独立验收 {report.issues}")
    if report.recomputed_metrics["f1"] != original.recomputed_metrics["f1"]:
        raise ValueError("烧结重排意外改变了上游 F1")
    return SinteringBaselineResult(result_tasks, report, original.recomputed_metrics["f2"],
                                   monotonic()-started)
