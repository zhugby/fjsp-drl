"""PyCharm 验证入口，单种子每阶段一次更新并校验日志、报表和曲线。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from b_fjsp.learning.curves import generate_curves, read_csv, read_jsonl
from b_fjsp.learning.experiment import ExperimentConfig, load_reference_metrics, run_experiment
from train_b_fjsp_ppo import load_instances

INPUT_PATH = Path(__file__).resolve().parent / "data_b_fjsp" / "train"
RUN_TESTS = True


def validate_output(directory, instance_count):
    """核对初始评估、两阶段对照和失败结果的空目标语义。"""
    root = Path(directory)
    folder = root / "seed_0"
    updates = read_jsonl(folder / "updates.jsonl")
    if len(updates) != 2 or {row["stage"] for row in updates} != {"stage1", "stage2"}:
        raise AssertionError("两阶段更新日志不完整")
    rows = read_csv(folder / "evaluations.csv")
    for stage in ("stage1", "stage2"):
        final = [r for r in rows if r["stage"] == stage and r["method"] == "final_combined"
                 and int(r["update"]) == 1]
        if len(final) != instance_count or not all(r["complete"] == "True" and r["independent_valid"] == "True" for r in final):
            raise AssertionError("最终组合排程未全部通过独立验收")
    for row in rows:
        if row["complete"] == "False" and (row["f1"] or row["f2"]):
            raise AssertionError("失败结果不能用完整目标冒充成功")
    if not any(int(r["update"]) == 0 for r in rows):
        raise AssertionError("缺少训练前初始模型对照")
    curves = generate_curves(root)
    if len(curves) != 7 or any(path.stat().st_size == 0 for path in curves):
        raise AssertionError("曲线输出不完整")
    return dict(updates=len(updates), evaluation_rows=len(rows), curves=len(curves))


def main():
    """临时目录中执行短实验并运行回归，结束后自动清理验证产物。"""
    instances = load_instances(INPUT_PATH)
    config = ExperimentConfig(stage1_updates=1, stage2_updates=1, search_attempts=2)
    with TemporaryDirectory(prefix="b_fjsp_experiment_validation_") as directory:
        run_experiment(instances, directory, config,
                       reference_metrics=load_reference_metrics(instances, INPUT_PATH))
        result = validate_output(directory, len(instances))
        print(f"日志及曲线验证通过 {result}")
    if RUN_TESTS:
        tests = Path(__file__).resolve().parent / "tests"
        suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_b_fjsp_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise AssertionError("回归测试失败")


if __name__ == "__main__":
    main()
