"""在 PyCharm 中直接运行环境完整回合、两阶段奖励及回归测试。"""
from decimal import Decimal
from pathlib import Path
import unittest

from b_fjsp import load_instance
from b_fjsp.environment import BusinessSchedulingEnv
from b_fjsp.rewards import F1Baseline, RewardConfig

# 可指定单个案例目录；关闭 RUN_TESTS 可只运行 7 个案例的两阶段回合。
INPUT_PATH = Path(__file__).resolve().parent / "data_b_fjsp" / "train"
RUN_TESTS = True


def earliest_release_index(observation):
    """按最早设备释放选择可行动作，同值时用稳定候选 ID 打破平局。"""
    available = [(i, c) for i, c in enumerate(observation.candidates) if observation.action_mask[i]]
    if not available:
        raise ValueError("当前观察中没有可行动作")
    return min(available, key=lambda item: (
        max(t.release_min for t in item[1].tasks), item[1].candidate_id))[0]


def run_episode(env, seed=0):
    """只通过公开 reset/step 接口运行回合，保留轨迹供测试奖励与终态。"""
    observation, info = env.reset(seed=seed)
    trace = []
    while info["action_available"]:
        index = earliest_release_index(observation)
        observation, reward, terminated, truncated, info = env.step(index)
        trace.append((reward, info))
        if terminated or truncated:
            break
    report = env.validate_current_schedule()
    return dict(observation=observation, info=info, trace=tuple(trace), report=report,
                tasks=env.get_schedule())


def run_case(folder):
    """先以阶段一生成基准，再以相同规则运行阶段二并核对独立验收。"""
    instance = load_instance(Path(folder) / "instance.json")
    first = run_episode(BusinessSchedulingEnv(instance))
    if first["info"]["episode_status"] != "COMPLETED" or not first["report"].valid:
        raise AssertionError(f"阶段一失败 {first['info']['episode_status']}")
    baseline = F1Baseline(instance.config.instance_id, instance.config.rule_version,
                          instance.config.objective, first["report"].recomputed_metrics["f1"])
    second = run_episode(BusinessSchedulingEnv(
        instance, reward_config=RewardConfig(stage="stage2", baseline=baseline)))
    if second["info"]["episode_status"] != "COMPLETED" or not second["report"].valid:
        raise AssertionError(f"阶段二失败 {second['info']['episode_status']}")
    # 成功回合的稠密奖励应望远镜求和到最终目标。
    if abs(first["info"]["cumulative_reward"] + first["report"].recomputed_metrics["f1"]) > Decimal("1e-8"):
        raise AssertionError("阶段一累计奖励与最终 F1 不符")
    if abs(second["info"]["cumulative_reward"] + second["report"].recomputed_metrics["f2"]) > Decimal("1e-8"):
        raise AssertionError("阶段二累计奖励与最终 F2 不符")
    return first, second


def main():
    """展示每个案例两个成功回合的目标和累计奖励，并执行边界测试。"""
    root = Path(INPUT_PATH)
    folders = [root] if (root / "instance.json").is_file() else sorted(
        path.parent for path in root.glob("*/instance.json"))
    if not folders:
        raise ValueError(f"未找到案例目录 {root}")
    for folder in folders:
        for stage, result in zip(("stage1", "stage2"), run_case(folder)):
            values = result["report"].recomputed_metrics
            print(f"{folder.name}/{stage} 完成，步数={len(result['trace'])}，"
                  f"F1={values['f1']}，F2={values['f2']}，"
                  f"累计奖励={result['info']['cumulative_reward']}，独立验收通过")
    print(f"{len(folders)} 个案例的两阶段回合全部通过。")
    if RUN_TESTS:
        tests = Path(__file__).resolve().parent / "tests"
        suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_b_fjsp_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise AssertionError("回归测试失败")


if __name__ == "__main__":
    main()
