"""在 PyCharm 中直接运行，独立验收全部 demo 排程及篡改测试。"""
import json
from decimal import Decimal
from pathlib import Path
import unittest

from b_fjsp import load_instance
from b_fjsp.decoder import preview
from b_fjsp.replay import action_from_reference, compare
from b_fjsp.schedule_validator import validate_schedule
from b_fjsp.state import commit, create_initial_state, metrics

# 默认验证全部案例，可改成某一个案例的子目录。
INPUT_PATH = Path(__file__).resolve().parent / "data_b_fjsp" / "train"
RUN_TESTS = True


def build_reference_schedules(folder):
    """回放参考动作生成任务；独立校验器只接收结果，不调用这里的解码逻辑。"""
    folder = Path(folder)
    instance = load_instance(folder / "instance.json")
    source = json.loads((folder / "expected.json").read_text(encoding="utf-8"),
                        parse_int=Decimal, parse_float=Decimal)
    scenarios = []
    for scenario in source["scenarios"]:
        state = create_initial_state(instance)
        for index, step in enumerate(scenario["steps"]):
            action = action_from_reference(instance, step["action"])
            result = preview(instance, state, action)
            if result.plan is None:
                raise AssertionError(f"{scenario['scenario_id']} 步骤 {index} 试排失败")
            compare(result.plan.expected, step["expected"], f"steps[{index}]")
            commit(instance, state, result.plan)
        scenarios.append((scenario["scenario_id"], state.snapshot()["tasks"],
                          scenario["metrics"], metrics(instance, state)))
    return instance, scenarios


def validate_case(folder):
    """同时对照参考指标和运行状态指标，返回各场景的独立验收报告。"""
    instance, scenarios = build_reference_schedules(folder)
    reports = {}
    for name, tasks, expected_metrics, state_metrics in scenarios:
        report = validate_schedule(instance, tasks, claimed_metrics=expected_metrics)
        if not report.valid:
            details = [(i.code, i.task_ids, i.field, i.message) for i in report.issues]
            raise AssertionError(f"{name} 独立校验失败 {details}")
        # 两次对照用于发现状态中的增量维护与独立重算是否发生偏差。
        state_report = validate_schedule(instance, tasks, claimed_metrics=state_metrics)
        if not state_report.valid:
            raise AssertionError(f"{name} 状态指标与独立重算不一致 {state_report.issues}")
        reports[name] = report
    return reports


def main():
    """展示逐案例验收结果，并按开关执行输入、解码和独立校验测试。"""
    root = Path(INPUT_PATH)
    folders = [root] if (root / "instance.json").is_file() else sorted(
        path.parent for path in root.glob("*/instance.json"))
    if not folders:
        raise ValueError(f"未找到案例目录 {root}")
    count, failures = 0, []
    for folder in folders:
        try:
            reports = validate_case(folder)
            count += len(reports)
            for name, report in reports.items():
                values = report.recomputed_metrics
                print(f"{folder.name}/{name} 通过，完整={report.complete}，"
                      f"F1={values['f1']}，F2={values['f2']}")
        except (AssertionError, ValueError) as error:
            failures.append(folder.name)
            print(f"{folder.name} 失败：{error}")
    print(f"独立验收通过 {count} 个参考场景，失败 {len(failures)} 个案例。")
    if failures:
        raise AssertionError(f"失败案例 {failures}")
    if RUN_TESTS:
        tests = Path(__file__).resolve().parent / "tests"
        suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_b_fjsp_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise AssertionError("回归测试失败")


if __name__ == "__main__":
    main()
