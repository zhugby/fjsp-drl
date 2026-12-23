"""从 expected.json 回放固定动作，检查任务、状态和目标。"""
import json
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path

from .actions import BatchAction, BatchMember, JointAction, RegularAction, SprayAfterWipAction
from .decoder import preview
from .loader import load_instance
from .state import commit, create_initial_state, metrics


def action_from_reference(instance, row):
    """把参考 JSON 动作转换为解码器对象，并将 kg 精确换成刻度。"""
    kind = row["type"]
    if kind == "regular":
        return RegularAction(row["operation_id"], row["machine_id"])
    if kind == "joint":
        return JointAction(row["job_id"], row["ball_machine_id"], row["spray_machine_id"])
    if kind == "spray_after_in_progress_ball":
        return SprayAfterWipAction(row["operation_id"], row["machine_id"])
    if kind == "batch":
        members = []
        for member in row["members"]:
            units = member["qty_kg"] / instance.config.weight_step_kg
            if units != units.to_integral_value():
                raise ValueError("参考动作重量不符合精度")
            members.append(BatchMember(member["operation_id"], int(units)))
        return BatchAction(row["machine_id"], tuple(members))
    raise ValueError(f"未知参考动作 {kind}")


def compare(actual, expected, path=""):
    """只检查参考文件指定字段，数值允许小量舍入差。"""
    if isinstance(expected, dict):
        if not isinstance(actual, Mapping):
            raise AssertionError(f"{path} 应为映射")
        for key, value in expected.items():
            if key not in actual:
                raise AssertionError(f"{path}.{key} 缺少字段")
            compare(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise AssertionError(f"{path} 长度不同")
        for index, (a, e) in enumerate(zip(actual, expected)):
            compare(a, e, f"{path}[{index}]")
    elif isinstance(expected, (Decimal, int)) and not isinstance(expected, bool):
        if actual is None or abs(Decimal(actual) - Decimal(expected)) > Decimal("0.00000001"):
            raise AssertionError(f"{path} 实际 {actual}，预期 {expected}")
    elif actual != expected:
        raise AssertionError(f"{path} 实际 {actual}，预期 {expected}")


def run_check(instance, state, check):
    """在给定参考状态上独立试排，比较可行性及指定诊断字段。"""
    action = check["action"]
    if action["type"] == "reserve_window":
        conflict = next((t for t in state.snapshot()["tasks"]
                         if t.machine_id == action["machine_id"] and
                         t.occupation_start_min < action["end_min"] and
                         action["start_min"] < t.release_min), None)
        actual = dict(feasible=conflict is None)
        if conflict:
            actual.update(reason="overlaps_occupation",
                          occupied_interval_min=[conflict.occupation_start_min, conflict.release_min])
    else:
        result = preview(instance, state, action_from_reference(instance, action))
        actual = dict(feasible=result.status == "FEASIBLE")
        if result.issue:
            actual.update(reason=result.issue.code, **result.issue.details)
        else:
            actual.update(result.plan.expected)
            for task in result.plan.tasks:
                for phase in task.phases:
                    if phase.kind == "transport":
                        actual["transport_work_min"] = phase.work_min
    compare(actual, check["expected"], "check")


def replay_case(folder):
    """从同一实例独立回放各场景，核对步骤、终态、指标与字典序选优。"""
    folder = Path(folder)
    instance = load_instance(folder / "instance.json")
    expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"),
                          parse_int=Decimal, parse_float=Decimal)
    if expected["instance_id"] != instance.config.instance_id:
        raise AssertionError("参考文件实例 ID 不匹配")
    results = {}
    for scenario in expected["scenarios"]:
        # 场景之间独立初始化，前一场景的排程顺序不会影响后一场景。
        state = create_initial_state(instance)
        checks = scenario["checks"]
        for check in checks:
            count = check["after_steps"]
            if count != count.to_integral_value() or not 0 <= count <= len(scenario["steps"]):
                raise AssertionError("检查步骤下标超出参考范围")
        for index in range(len(scenario["steps"]) + 1):
            for check in checks:
                if check["after_steps"] == index:
                    # 每项试排独立复制状态，成功试排也不会计入参考排程。
                    run_check(instance, state.clone(), check)
            if index == len(scenario["steps"]):
                break
            step = scenario["steps"][index]
            action = action_from_reference(instance, step["action"])
            result = preview(instance, state, action)
            if result.plan is None:
                raise AssertionError(f"{scenario['scenario_id']} 步骤 {index} {result.issue}")
            # 先核对完整计划再提交，便于精确定位第一个偏离参考的动作。
            compare(result.plan.expected, step["expected"], f"{scenario['scenario_id']}.steps[{index}]")
            commit(instance, state, result.plan)
        remaining = {op: units * instance.config.weight_step_kg
                     for op, units in state.snapshot()["remaining"].items() if units}
        compare(dict(complete=not remaining, remaining_qty_kg=remaining), scenario["reference"], "reference")
        actual_metrics = metrics(instance, state)
        compare(actual_metrics, scenario["metrics"], "metrics")
        results[scenario["scenario_id"]] = actual_metrics
    # 第一层优先，第一层相同时才比较第二层，使用参考声明的指标顺序。
    comparison = expected.get("lexicographic_comparison")
    if comparison:
        selected = min(comparison["compared_scenario_ids"],
                       key=lambda sid: tuple(results[sid][key] for key in comparison["metric_order"]))
        if selected != comparison["preferred_scenario_id"]:
            raise AssertionError("字典序选优结果与参考不符")
    return results
