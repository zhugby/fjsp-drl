"""PyCharm 统一入口，训练、泛化或冻结推理对照，自动输出排程甘特图。"""
from datetime import datetime
from pathlib import Path
from time import perf_counter

from b_fjsp.encoding import EncoderConfig
from b_fjsp import BatchOperatorConfig, CandidateConfig, InferenceConfig
from b_fjsp.gantt import export_experiment_gantts
from b_fjsp.learning.curves import generate_curves
from b_fjsp.learning.experiment import ExperimentConfig, load_reference_metrics, run_experiment
from b_fjsp.learning.ppo import PPOConfig
from b_fjsp.learning.generalization import evaluate_generalization
from b_fjsp.learning.inference_comparison import compare_inference_masks
from b_fjsp.learning.reward_experiment import RewardExperimentConfig, run_reward_experiment
from b_fjsp.learning.operator_experiment import compare_batch_operators
from b_fjsp.batch_operators import LEGACY_OPERATORS, BASIC_OPERATORS
from train_b_fjsp_ppo import load_instances

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "data_b_fjsp" / "train"
TEST_PATH = PROJECT_DIR / "data_b_fjsp" / "test"
OUTPUT_ROOT = PROJECT_DIR / "save" / "b_fjsp_experiments"
# 本轮只改变候选算子，固定模型和奖励做对照，不启动训练或 test 评估。
MODE = "compare_operators"
POST_TRAIN_CHECKPOINT = "stage2_latest.pt"
EVALUATION_CHECKPOINT = OUTPUT_ROOT / "20261225_142114_764900/seed_0/stage2_latest.pt"
EVALUATION_OUTPUT_ROOT = PROJECT_DIR / "save" / "b_fjsp_generalization"
INFERENCE_COMPARISON_ROOT = PROJECT_DIR / "save" / "b_fjsp_inference_comparisons"
REWARD_EXPERIMENT_ROOT = PROJECT_DIR / "save" / "b_fjsp_reward_experiments"
REWARD_INITIAL_CHECKPOINT = OUTPUT_ROOT / "20261230_174116_519504/seed_0/stage2_initial.pt"
OPERATOR_EXPERIMENT_ROOT = PROJECT_DIR / "save" / "b_fjsp_operator_experiments"
OPERATOR_CHECKPOINT = OUTPUT_ROOT / "20261230_174116_519504/seed_0/stage2_latest.pt"
# 只改变 η；网络、优化器初始状态、固定基准、候选预算与采样种子均共享。
REWARD_CONFIG = RewardExperimentConfig(
    etas=(1, 10, 30, 100), f2_scale=10000, updates=10, rollout_steps=256,
    evaluation_interval=5, search_attempts=4, seed=0, evaluation_seed=2026,
)
# 同一候选配置、固定规则基准和随机种子，分别对照两个模型的掩码开/关。
INFERENCE_CHECKPOINTS = {
    "old": OUTPUT_ROOT / "20261225_145200_587860/seed_0/stage2_latest.pt",
    "new": OUTPUT_ROOT / "20261230_174116_519504/seed_0/stage2_latest.pt",
}
# 训练长度在此统一配置，结束后自动生成曲线与最后一轮甘特图。
CONFIG = ExperimentConfig(
    seeds=(0,),
    stage1_updates=50,
    stage2_updates=50,
    rollout_steps=256,
    evaluation_interval=5,
    search_attempts=4,
    # soft_terminal 按新版终局惩罚训练；hard_limit 复现旧版 F1 硬约束模式。
    stage2_mode="soft_terminal",
    f1_violation_penalty=1.0,
    # 仅用于模型评估与部署；训练采样仍按上面的 soft_terminal 执行。
    inference_f1_target_mask=True,
)
ENCODER_CONFIG = EncoderConfig(hidden_dim=32, category_dim=4)
PPO_CONFIG = PPOConfig(epochs=1, minibatch_size=32)
# 新增基础业务算子可单独启停；其余高级拆分控制后续再接入。
CANDIDATE_CONFIG = CandidateConfig(
    operators=BatchOperatorConfig(
        enabled=LEGACY_OPERATORS + BASIC_OPERATORS,
        per_operator_budget=64,
        ready_windows_min=(720, 1440, 2160),
        target_load_percent=(60, 80, 100),
    ),
    fallback_max_previews=512,
)


def run_generalization(checkpoint, directory):
    """共用泛化调用和耗时输出，测试结果不会反馈到已结束的训练或模型选择。"""
    started = perf_counter()
    print(f"开始泛化评估，模型 {checkpoint}", flush=True)
    result = evaluate_generalization(checkpoint, load_instances(TEST_PATH), directory,
                                     attempts=CONFIG.search_attempts, evaluation_seed=CONFIG.evaluation_seed,
                                     inference_config=InferenceConfig(CONFIG.inference_f1_target_mask),
                                     candidate_config=CANDIDATE_CONFIG)
    print(f"泛化评估完成，未更新模型。报告 {directory / 'report.md'}")
    print(f"贪心完整 {result['greedy_complete']}/{len(result['instances'])}，"
          f"物理完整采样 {result['valid_samples']}/{result['total_samples']}")
    if "within_f1_samples" in result:
        print(f"满足 F1 基准的采样：{result['within_f1_samples']}/{result['total_samples']}")
    print(f"甘特图入口 {result['gantt']}")
    if "algorithm_seconds" in result:
        print(f"泛化算法耗时：{result['algorithm_seconds']:.2f} 秒（模型加载、规则基准、推理、选优与验收）")
        print(f"甘特图导出耗时：{result['chart_seconds']:.2f} 秒")
    elapsed = perf_counter() - started
    print(f"本次泛化调用总耗时：{elapsed:.2f} 秒（{elapsed/60:.2f} 分钟，含数据加载和报告导出）", flush=True)
    return result


def main():
    """按模式运行训练、泛化、串联或冻结对照，所有结果写入独立输出目录。"""
    started = perf_counter()
    if MODE == "compare_operators":
        directory = OPERATOR_EXPERIMENT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result = compare_batch_operators(OPERATOR_CHECKPOINT, load_instances(INPUT_PATH), directory,
            candidate_config=CANDIDATE_CONFIG, attempts=CONFIG.search_attempts, evaluation_seed=CONFIG.evaluation_seed)
        print(f"组批算子对照完成，模型与奖励未调整。报告 {result['report']}")
        print(f"甘特图入口 {result['gantt']}")
        print(f"本次算子对照总耗时：{perf_counter()-started:.2f} 秒", flush=True)
        return
    if MODE == "compare_rewards":
        directory = REWARD_EXPERIMENT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result = run_reward_experiment(REWARD_INITIAL_CHECKPOINT, load_instances(INPUT_PATH), directory,
                                       REWARD_CONFIG, candidate_config=CANDIDATE_CONFIG)
        print(f"阶段二奖励对照完成，仅使用训练 demo。报告 {result['report']}")
        print(f"甘特图入口 {result['gantt']}")
        print(f"本次奖励对照总耗时：{perf_counter()-started:.2f} 秒", flush=True)
        return
    if MODE == "compare_inference":
        directory = INFERENCE_COMPARISON_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result = compare_inference_masks(INFERENCE_CHECKPOINTS,
            {"train": load_instances(INPUT_PATH), "test": load_instances(TEST_PATH)}, directory,
            candidate_config=CANDIDATE_CONFIG, attempts=CONFIG.search_attempts,
            evaluation_seed=CONFIG.evaluation_seed)
        print(f"推理保护对照完成，未启动训练。报告 {result['report']}")
        print(f"甘特图入口 {result['gantt']}")
        print(f"本次推理对照总耗时：{perf_counter()-started:.2f} 秒", flush=True)
        return
    if MODE == "evaluate":
        directory = EVALUATION_OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_generalization(EVALUATION_CHECKPOINT, directory)
        return
    if MODE not in ("train", "train_evaluate"):
        raise ValueError("MODE 无效：支持 train、evaluate、train_evaluate、compare_inference、compare_rewards、compare_operators")
    instances = load_instances(INPUT_PATH)
    directory = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    references = load_reference_metrics(instances, INPUT_PATH)
    algorithm_started = perf_counter()
    folders = run_experiment(instances, directory, CONFIG, encoder_config=ENCODER_CONFIG,
                             ppo_config=PPO_CONFIG, reference_metrics=references,
                             candidate_config=CANDIDATE_CONFIG)
    algorithm_seconds = perf_counter() - algorithm_started
    # 训练完成即刻刷新控制台，不等待图表导出成功后才展示耗时。
    print(f"训练算法耗时：{algorithm_seconds:.2f} 秒（{algorithm_seconds/60:.2f} 分钟，含训练、评估、选优及保存）", flush=True)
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
    print(f"学习曲线和甘特图导出耗时：{export_seconds:.2f} 秒")
    elapsed = perf_counter() - started
    print(f"本次训练调用总耗时：{elapsed:.2f} 秒（{elapsed/60:.2f} 分钟）")
    if MODE == "train_evaluate":
        # 使用本次返回的模型目录，避免误评估 EVALUATION_CHECKPOINT 指向的历史模型。
        for folder in folders:
            folder = Path(folder)
            run_generalization(folder / POST_TRAIN_CHECKPOINT, directory / "generalization" / folder.name)
        elapsed = perf_counter() - started
        print(f"本次训练＋泛化总耗时：{elapsed:.2f} 秒（{elapsed/60:.2f} 分钟）", flush=True)


if __name__ == "__main__":
    main()
