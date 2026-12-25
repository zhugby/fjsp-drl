"""在 PyCharm 中直接运行候选、掩码、多步构造及独立最终验收。"""
from pathlib import Path
import unittest

from b_fjsp import load_instance
from b_fjsp.candidate_generator import generate_candidates
from b_fjsp.candidates import CandidateConfig
from b_fjsp.schedule_validator import validate_schedule
from b_fjsp.state import commit, create_initial_state, metrics

# 可改为某个案例目录，RUN_TESTS=False 时只验证各案例闭环。
INPUT_PATH = Path(__file__).resolve().parent / "data_b_fjsp" / "train"
RUN_TESTS = True


def run_case(folder, config=None):
    """用最早释放规则反复选可行动作，完成后交给独立校验器。"""
    instance = load_instance(Path(folder) / "instance.json")
    state = create_initial_state(instance)
    config = config or CandidateConfig()
    trace = []
    # 每个有效动作至少消耗一个整数重量刻度，故此值是确定的步数上界。
    max_steps = sum(state.snapshot()["remaining"].values())
    initial_batch = None
    batch = None
    for _ in range(max_steps + 1):
        batch = generate_candidates(instance, state, config)
        if initial_batch is None:
            initial_batch = batch
        if batch.status == "COMPLETE":
            break
        choices = [candidate for candidate, allowed in zip(batch.candidates, batch.mask) if allowed]
        if not choices:
            break
        selected = min(choices, key=lambda c: (max(t.release_min for t in c.plan.tasks), c.candidate_id))
        commit(instance, state, selected.plan)
        trace.append(dict(candidate_id=selected.candidate_id, action=selected.action,
                          candidate_count=len(batch.candidates), feasible_count=sum(batch.mask)))
    tasks = state.snapshot()["tasks"]
    # 只在已完成时提供完整状态指标；未完成时独立验收仍会准确给出未排量。
    claimed = metrics(instance, state) if batch.status == "COMPLETE" else None
    report = validate_schedule(instance, tasks, claimed_metrics=claimed)
    return dict(instance=instance, state=state, initial_batch=initial_batch, last_batch=batch,
                trace=tuple(trace), report=report)


def main():
    """展示初始掩码和最终指标，失败时保留候选诊断并继续检查其他案例。"""
    root = Path(INPUT_PATH)
    folders = [root] if (root / "instance.json").is_file() else sorted(
        path.parent for path in root.glob("*/instance.json"))
    if not folders:
        raise ValueError(f"未找到案例目录 {root}")
    failures = []
    for folder in folders:
        result = run_case(folder)
        report, initial = result["report"], result["initial_batch"]
        print(f"{folder.name} 初始候选={len(initial.candidates)}，可行={sum(initial.mask)}，"
              f"提交步数={len(result['trace'])}，独立验收={'通过' if report.valid else '失败'}")
        if report.valid:
            values = report.recomputed_metrics
            print(f"  F1={values['f1']}，F2={values['f2']}")
        else:
            failures.append(folder.name)
            print(f"  候选诊断 {dict(result['last_batch'].coverage)}")
            for issue in report.issues:
                print(f"  {issue.code} {issue.message}")
    if failures:
        raise AssertionError(f"闭环验收失败 {failures}")
    print(f"闭环完成，{len(folders)} 个案例全部通过独立排程验收。")
    if RUN_TESTS:
        tests = Path(__file__).resolve().parent / "tests"
        suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_b_fjsp_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise AssertionError("回归测试失败")


if __name__ == "__main__":
    main()
