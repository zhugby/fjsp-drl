"""在 PyCharm 中直接运行两阶段 PPO；默认参数用于 demo 链路验证。"""
from pathlib import Path
from time import perf_counter
import random

import torch

from b_fjsp import CandidateConfig, EpisodeConfig, load_instance
from b_fjsp.encoding import EncoderConfig
from b_fjsp.learning import BusinessPPOTrainer, PPOConfig

PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_DATA = PROJECT_DIR / "data_b_fjsp" / "train"
# 真实实验请指定独立验证目录；None 表示在相同 demo 上做功能检查。
VALIDATION_DATA = None
OUTPUT_DIR = PROJECT_DIR / "save" / "b_fjsp_ppo"
RESUME_PATH = None
SEED = 0
STAGE1_UPDATES = 2
STAGE2_UPDATES = 2
ROLLOUT_STEPS = 128
EVALUATION_ATTEMPTS = 4
ENCODER_CONFIG = EncoderConfig(hidden_dim=64, layers=2, category_dim=8)
PPO_CONFIG = PPOConfig(epochs=2, minibatch_size=32)
CANDIDATE_CONFIG = CandidateConfig()
EPISODE_CONFIG = EpisodeConfig()
F2_SCALE = 10000
FAILURE_PENALTY = 1


def load_instances(directory):
    """支持全部案例目录或单个案例目录，返回稳定顺序的实例。"""
    directory = Path(directory)
    # 数据集根目录默认只选择 train，禁止递归把留出测试集混入训练。
    if (directory / "train").is_dir() and not (directory / "instance.json").is_file():
        directory = directory / "train"
    paths = [directory / "instance.json"] if (directory / "instance.json").is_file() else sorted(
        directory.glob("*/instance.json"))
    if not paths:
        raise ValueError(f"未找到训练实例 {directory}")
    return [load_instance(path) for path in paths]


def print_logs(logs):
    """展示每次更新损失与失败情况，完整日志同时保存在 checkpoint 中。"""
    for log in logs:
        print(f"{log['stage']} 更新={log['update']}，样本={log['samples']}，"
              f"策略损失={log['policy_loss']:.6f}，价值损失={log['value_loss']:.6f}，"
              f"熵={log['entropy']:.6f}，策略无可行解实例={log['policy_failures']}，"
              f"保留基准={log['retained_count']}")


def main():
    """训练或恢复当前阶段，保存验证选中模型并输出最终可行方案来源。"""
    started = perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    instances = load_instances(TRAIN_DATA)
    validation = load_instances(VALIDATION_DATA) if VALIDATION_DATA is not None else None
    if RESUME_PATH is not None:
        trainer = BusinessPPOTrainer.from_checkpoint(
            RESUME_PATH, instances, validation_instances=validation)
        print(f"已恢复 {trainer.stage}，采样从新回合开始。")
    else:
        trainer = BusinessPPOTrainer(
            instances, validation_instances=validation, encoder_config=ENCODER_CONFIG,
            ppo_config=PPO_CONFIG, evaluation_attempts=EVALUATION_ATTEMPTS,
            candidate_config=CANDIDATE_CONFIG, episode_config=EPISODE_CONFIG,
            f2_scale=F2_SCALE, failure_penalty=FAILURE_PENALTY)
    if validation is None:
        print("当前使用同一组 demo 进行训练和功能评估。")
    if trainer.stage == "stage1":
        stage_started = perf_counter()
        print_logs(trainer.train(STAGE1_UPDATES, ROLLOUT_STEPS))
        print(f"阶段一训练耗时：{perf_counter()-stage_started:.2f} 秒", flush=True)
        trainer.save(Path(OUTPUT_DIR) / "stage1_latest.pt")
        trainer.select_best()
        trainer.save(Path(OUTPUT_DIR) / "stage1.pt")
        trainer = trainer.to_stage2()
    stage_started = perf_counter()
    print_logs(trainer.train(STAGE2_UPDATES, ROLLOUT_STEPS))
    print(f"阶段二训练耗时：{perf_counter()-stage_started:.2f} 秒", flush=True)
    trainer.save(Path(OUTPUT_DIR) / "stage2_latest.pt")
    trainer.select_best()
    trainer.save(Path(OUTPUT_DIR) / "stage2.pt")
    result = trainer.evaluate(trainer.instances.values())
    for key, solution in result["solutions"].items():
        print(f"{key} 来源={solution.source}，F1={solution.key[0]}，F2={solution.key[1]}，独立验收通过")
    print(f"checkpoint 已保存到 {OUTPUT_DIR}")
    elapsed = perf_counter()-started
    print(f"本次训练调用总耗时：{elapsed:.2f} 秒（{elapsed/60:.2f} 分钟，含初始化、训练、评估与保存）", flush=True)


if __name__ == "__main__":
    main()
