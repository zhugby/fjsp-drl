"""PyCharm 统一入口，按 CONFIG 训练并自动输出日志、曲线和最终排程甘特图。"""
from datetime import datetime
from pathlib import Path

from b_fjsp.encoding import EncoderConfig
from b_fjsp.gantt import export_experiment_gantts
from b_fjsp.learning.curves import generate_curves
from b_fjsp.learning.experiment import ExperimentConfig, load_reference_metrics, run_experiment
from b_fjsp.learning.ppo import PPOConfig
from train_b_fjsp_ppo import load_instances

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "data_b_fjsp"
OUTPUT_ROOT = PROJECT_DIR / "save" / "b_fjsp_experiments"
# 训练长度在此统一配置，结束后自动生成曲线与最后一轮甘特图。
CONFIG = ExperimentConfig(
    seeds=(0,),
    stage1_updates=50,
    stage2_updates=50,
    rollout_steps=256,
    evaluation_interval=5,
    search_attempts=4,
)
ENCODER_CONFIG = EncoderConfig(hidden_dim=32, category_dim=4)
PPO_CONFIG = PPOConfig(epochs=1, minibatch_size=32)


def main():
    """创建独立运行目录，完成训练后自动导出所有种子的图表与排程明细。"""
    instances = load_instances(INPUT_PATH)
    directory = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    references = load_reference_metrics(instances, INPUT_PATH)
    folders = run_experiment(instances, directory, CONFIG, encoder_config=ENCODER_CONFIG,
                             ppo_config=PPO_CONFIG, reference_metrics=references)
    curves = generate_curves(directory)
    # 直接绘制评估时保存并验收的最终排程，四类统一选优结果与日志完全一致。
    gantt = export_experiment_gantts(directory, instances)
    print(f"运行完成，日志目录 {directory}")
    print(f"本次种子 {CONFIG.seeds}，两阶段更新 {CONFIG.stage1_updates}/{CONFIG.stage2_updates}")
    print(f"生成 {len(curves)} 张曲线，{len(folders)} 个独立运行。")
    print(f"甘特图入口 {gantt / 'index.html'}")
    print("选优来源见各 seed 目录的 selection_audit.jsonl 和 final_schedules/stage2/。")


if __name__ == "__main__":
    main()
