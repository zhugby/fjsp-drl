"""PyCharm 统一入口，按 MODE 训练或只评估未见实例，自动输出排程甘特图。"""
from datetime import datetime
from pathlib import Path
from time import perf_counter

from b_fjsp.encoding import EncoderConfig
from b_fjsp.gantt import export_experiment_gantts
from b_fjsp.learning.curves import generate_curves
from b_fjsp.learning.experiment import ExperimentConfig, load_reference_metrics, run_experiment
from b_fjsp.learning.ppo import PPOConfig
from b_fjsp.learning.generalization import evaluate_generalization
from train_b_fjsp_ppo import load_instances

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "data_b_fjsp" / "train"
TEST_PATH = PROJECT_DIR / "data_b_fjsp" / "test"
OUTPUT_ROOT = PROJECT_DIR / "save" / "b_fjsp_experiments"
# train 正常训练；evaluate 只加载已有模型评估 test，绝不更新模型参数。
MODE = "evaluate"
EVALUATION_CHECKPOINT = OUTPUT_ROOT / "20261225_142114_764900/seed_0/stage2_latest.pt"
EVALUATION_OUTPUT_ROOT = PROJECT_DIR / "save" / "b_fjsp_generalization"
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
    # 单调高精度时钟统计本次调用，不使用排程中的业务分钟数。
    started = perf_counter()
    if MODE == "evaluate":
        directory = EVALUATION_OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result = evaluate_generalization(EVALUATION_CHECKPOINT, load_instances(TEST_PATH), directory,
                                         attempts=CONFIG.search_attempts, evaluation_seed=CONFIG.evaluation_seed)
        print(f"泛化评估完成，未更新模型。报告 {directory / 'report.md'}")
        print(f"贪心完整 {result['greedy_complete']}/{len(result['instances'])}，"
              f"有效采样 {result['valid_samples']}/{result['total_samples']}")
        print(f"甘特图入口 {result['gantt']}")
        if "algorithm_seconds" in result:
            print(f"泛化算法耗时：{result['algorithm_seconds']:.2f} 秒（模型加载、规则基准、推理、选优与验收）")
            print(f"甘特图导出耗时：{result['chart_seconds']:.2f} 秒")
        elapsed = perf_counter() - started
        print(f"本次泛化调用总耗时：{elapsed:.2f} 秒（{elapsed/60:.2f} 分钟，含数据加载和报告导出）")
        return
    if MODE != "train":
        raise ValueError("MODE 只能是 train 或 evaluate")
    instances = load_instances(INPUT_PATH)
    directory = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    references = load_reference_metrics(instances, INPUT_PATH)
    algorithm_started = perf_counter()
    folders = run_experiment(instances, directory, CONFIG, encoder_config=ENCODER_CONFIG,
                             ppo_config=PPO_CONFIG, reference_metrics=references)
    algorithm_seconds = perf_counter() - algorithm_started
    export_started = perf_counter()
    curves = generate_curves(directory)
    # 直接绘制评估时保存并验收的最终排程，四类统一选优结果与日志完全一致。
    gantt = export_experiment_gantts(directory, instances)
    export_seconds = perf_counter() - export_started
    print(f"运行完成，日志目录 {directory}")
    print(f"本次种子 {CONFIG.seeds}，两阶段更新 {CONFIG.stage1_updates}/{CONFIG.stage2_updates}")
    print(f"生成 {len(curves)} 张曲线，{len(folders)} 个独立运行。")
    print(f"甘特图入口 {gantt / 'index.html'}")
    print("选优来源见各 seed 目录的 selection_audit.jsonl 和 final_schedules/stage2/。")
    print(f"训练算法耗时：{algorithm_seconds:.2f} 秒（两阶段训练、评估、选优及日志/模型保存）")
    print(f"学习曲线和甘特图导出耗时：{export_seconds:.2f} 秒")
    elapsed = perf_counter() - started
    print(f"本次训练调用总耗时：{elapsed:.2f} 秒（{elapsed/60:.2f} 分钟）")


if __name__ == "__main__":
    main()
