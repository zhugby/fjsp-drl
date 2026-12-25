"""在 PyCharm 中验证两阶段少量训练、完整推理及保存恢复。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from b_fjsp.encoding import EncoderConfig
from b_fjsp.learning import BusinessPPOTrainer, PPOConfig
from train_b_fjsp_ppo import load_instances

INPUT_PATH = Path(__file__).resolve().parent / "data_b_fjsp" / "train"
RUN_TESTS = True


def smoke_training(instances, directory):
    """两阶段各更新一次，固定基准且对最终任务重新独立验收。"""
    torch.manual_seed(0)
    trainer = BusinessPPOTrainer(
        instances, encoder_config=EncoderConfig(hidden_dim=32, category_dim=4),
        ppo_config=PPOConfig(epochs=1, minibatch_size=32), evaluation_attempts=4)
    first_logs = trainer.train(1, 128)
    trainer.select_best()
    first_evaluation = trainer.evaluate(instances)
    trainer.save(Path(directory) / "stage1.pt")
    stage2 = trainer.to_stage2()
    second_logs = stage2.train(1, 128)
    stage2.select_best()
    stage2.save(Path(directory) / "stage2.pt")
    restored = BusinessPPOTrainer.from_checkpoint(Path(directory) / "stage2.pt", instances)
    final = restored.evaluate(instances)
    for key, solution in final["solutions"].items():
        if not solution.report.valid or not solution.report.complete:
            raise AssertionError(f"最终完整排程独立验收失败 {key}")
    return dict(stage1=first_evaluation, stage2=final, logs=first_logs + second_logs,
                restored=restored)


def main():
    """验证入口只在临时目录写 checkpoint，关闭时自动清理。"""
    instances = load_instances(INPUT_PATH)
    with TemporaryDirectory(prefix="b_fjsp_ppo_validation_") as directory:
        result = smoke_training(instances, directory)
        for stage in ("stage1", "stage2"):
            evaluation = result[stage]
            for key, solution in evaluation["solutions"].items():
                print(f"{stage}/{key} 来源={solution.source}，"
                      f"F1={solution.key[0]}，F2={solution.key[1]}，独立验收通过")
            print(f"{stage} 策略全部尝试失败实例={evaluation['policy_failures']}，"
                  f"最终保留基准实例={evaluation['retained_count']}")
        for log in result["logs"]:
            print(f"{log['stage']} 更新={log['update']}，样本={log['samples']}，"
                  f"策略损失={log['policy_loss']:.6f}，价值损失={log['value_loss']:.6f}")
    if RUN_TESTS:
        tests = Path(__file__).resolve().parent / "tests"
        suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_b_fjsp_*.py")
        run = unittest.TextTestRunner(verbosity=2).run(suite)
        if not run.wasSuccessful():
            raise AssertionError("回归测试失败")


if __name__ == "__main__":
    main()
