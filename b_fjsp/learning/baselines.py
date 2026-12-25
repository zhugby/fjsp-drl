"""统一预算的规则、随机和策略评估，所有结果从同一环境独立验收。"""
from decimal import Decimal
import random
from time import monotonic

import torch

from ..actions import BatchAction
from ..encoding import build_encoding_input, build_graph_template
from ..environment import BusinessSchedulingEnv

RULE_METHODS = ("earliest_release", "f1_increment", "load_priority")


def evaluation_seed(seed, instance_id, trial):
    """按实例和轨迹生成稳定种子，改变实例遍历顺序不会改变随机对照。"""
    return random.Random(f"{seed}|{instance_id}|{trial}").randrange(2 ** 31)


def choose_rule(instance, observation, method, rng):
    """三种固定规则和随机策略共享合法候选列表及稳定平局规则。"""
    choices = [(i, c) for i, c in enumerate(observation.candidates) if observation.action_mask[i]]
    if not choices:
        raise ValueError("没有可行动作")
    if method == "random":
        return rng.choice(choices)[0]
    def release(pair):
        """最早释放作为基础排序键，同时固定候选 ID 平局规则。"""
        return max(t.release_min for t in pair[1].tasks), pair[1].candidate_id
    if method == "earliest_release":
        return min(choices, key=release)[0]
    if method == "f1_increment":
        return min(choices, key=lambda pair: (pair[1].delta_f1, *release(pair)))[0]
    if method == "load_priority":
        batch = [p for p in choices if isinstance(p[1].action, BatchAction)]
        if batch:
            def loading(pair):
                """按所选设备容量计算装载率，避免跨设备比较绝对批重。"""
                candidate = pair[1]
                qty = sum(m.qty_kg for m in candidate.tasks[0].members)
                capacity = instance.machines_by_id[candidate.action.machine_id].batch_capacity_kg
                return (-qty / capacity, *release(pair))
            return min(batch, key=loading)[0]
        return min(choices, key=release)[0]
    raise ValueError(f"未知规则 {method}")


def compare_results(first, second):
    """完整解按精确 Decimal 字典序比较；失败结果单独分类。"""
    if not first["complete"] and not second["complete"]:
        return "both_failed"
    if first["complete"] != second["complete"]:
        return "win" if first["complete"] else "loss"
    a = Decimal(str(first["f1"])), Decimal(str(first["f2"]))
    b = Decimal(str(second["f1"])), Decimal(str(second["f2"]))
    return "win" if a < b else "loss" if a > b else "tie"


def run_trial(instance, reward_config, candidate_config, episode_config, method, *, seed, policy=None):
    """包含环境初始化、候选、网络和独立校验的完整单轨迹计时。"""
    started = monotonic()
    env = BusinessSchedulingEnv(instance, reward_config=reward_config,
                                 candidate_config=candidate_config, episode_config=episode_config)
    observation, info = env.reset(seed=seed)
    template = build_graph_template(instance, policy.schema) if policy else None
    objective_reward = failure_reward = 0.0
    candidate_total = feasible_total = 0
    rng = random.Random(seed)
    while info["action_available"]:
        if policy is not None:
            inputs = build_encoding_input(instance, observation, template, policy.schema)
            index = policy.act(inputs, deterministic=method.endswith("greedy")).action_index
        else:
            index = choose_rule(instance, observation, method, rng)
        counts = len(observation.candidates), sum(observation.action_mask)
        observation, _, _, _, info = env.step(index)
        if info["selected_candidate_id"] is not None:
            candidate_total += counts[0]
            feasible_total += counts[1]
            objective_reward += float(info["reward_components"].objective_reward)
            failure_reward += float(info["reward_components"].failure_reward)
    report = env.validate_current_schedule()
    success = info["episode_status"] == "COMPLETED" and report.valid and report.complete
    values = report.recomputed_metrics if success else {}
    cap = reward_config.baseline.f1_limit if reward_config.baseline else None
    result = dict(
        method=method, trajectory_budget=1, trials=1, valid_trials=int(success),
        trajectory_success_rate=float(success), complete=success, quantity_complete=report.complete,
        independent_valid=report.valid, episode_status=info["episode_status"],
        source=method, f1=values.get("f1"), f2=values.get("f2"),
        wash_count=values.get("wash_count"), change_count=values.get("change_count"),
        change_and_wash_min=values.get("change_and_wash_min"), max_wash_interval_min=values.get("max_wash_interval_min"),
        f1_limit=cap, within_limit=(values["f1"] <= cap + reward_config.f1_tolerance) if success and cap is not None else None,
        elapsed_seconds=monotonic() - started, baseline_preparation_seconds=0,
        decision_steps=info["decision_step"], candidate_total=candidate_total, feasible_total=feasible_total,
        objective_reward=objective_reward, failure_reward=failure_reward,
        cumulative_reward=info["cumulative_reward"], remaining_qty_kg=info["remaining_qty_kg"],
        cached=False, trial_seed=seed)
    return result


def benchmark_trials(instance, reward_config, candidate_config, episode_config, method,
                     *, attempts, seed, policy=None):
    """逐轨迹隔离随机流和模型模式，确保评估不会推进训练 RNG。"""
    if type(attempts) is not int or attempts <= 0:
        raise ValueError("评估轨迹数须为正整数")
    if method not in (*RULE_METHODS, "random", "initial_greedy", "initial_sample", "ppo_greedy", "ppo_sample"):
        raise ValueError("未知评估方法")
    if method.startswith(("initial_", "ppo_")) and policy is None:
        raise ValueError("神经策略评估须提供模型")
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    previous = policy.training if policy is not None else None
    rows = []
    try:
        if policy is not None:
            policy.eval()
        for trial in range(attempts):
            trial_seed = evaluation_seed(seed, instance.config.instance_id, trial)
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(trial_seed)
                result = run_trial(instance, reward_config, candidate_config, episode_config, method,
                                   seed=trial_seed, policy=policy)
            result["trial"] = trial
            rows.append(result)
    finally:
        if policy is not None:
            policy.train(previous)
    return rows


def summarize_trials(rows, *, method=None):
    """取最佳完整轨迹并保留全部尝试的成功率和总成本，失败不填零目标。"""
    if not rows:
        raise ValueError("没有可汇总轨迹")
    valid = [row for row in rows if row["complete"]]
    selected = min(valid, key=lambda row: (row["f1"], row["f2"])) if valid else rows[-1]
    result = dict(selected)
    result.update(method=method or selected["method"], trials=len(rows), valid_trials=len(valid),
                  trajectory_success_rate=len(valid) / len(rows), trajectory_budget=len(rows),
                  elapsed_seconds=sum(r["elapsed_seconds"] for r in rows),
                  candidate_total=sum(r["candidate_total"] for r in rows),
                  feasible_total=sum(r["feasible_total"] for r in rows), trial=None, trial_seed=None,
                  budget_class="single" if len(rows) == 1 else "multi")
    if not valid:
        result.update(episode_status="NO_COMPLETE_SOLUTION", f1=None, f2=None)
    return result
