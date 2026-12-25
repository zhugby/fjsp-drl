"""PyCharm 入口，默认单种子、每阶段两次更新，生成日志、对照表和学习曲线。"""
from datetime import datetime
from pathlib import Path

from b_fjsp.encoding import EncoderConfig
from b_fjsp.learning.curves import generate_curves
from b_fjsp.learning.experiment import ExperimentConfig, load_reference_metrics, run_experiment
from b_fjsp.learning.ppo import PPOConfig
from train_b_fjsp_ppo import load_instances

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "data_b_fjsp"
OUTPUT_ROOT = PROJECT_DIR / "save" / "b_fjsp_experiments"
# 扩大训练需显式修改此配置，默认只验证日志和曲线链路。
CONFIG = ExperimentConfig(seeds=(0,), stage1_updates=2, stage2_updates=2, rollout_steps=128)
ENCODER_CONFIG = EncoderConfig(hidden_dim=32, category_dim=4)
PPO_CONFIG = PPOConfig(epochs=1, minibatch_size=32)


def main():
    """创建独立运行目录，完整输出模型、日志和可重新生成的 PNG。"""
    instances = load_instances(INPUT_PATH)
    directory = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    references = load_reference_metrics(instances, INPUT_PATH)
    folders = run_experiment(instances, directory, CONFIG, encoder_config=ENCODER_CONFIG,
                             ppo_config=PPO_CONFIG, reference_metrics=references)
    curves = generate_curves(directory)
    print(f"运行完成，日志目录 {directory}")
    print(f"本次种子 {CONFIG.seeds}，两阶段更新 {CONFIG.stage1_updates}/{CONFIG.stage2_updates}")
    print(f"生成 {len(curves)} 张曲线，{len(folders)} 个独立运行。")


if __name__ == "__main__":
    main()
