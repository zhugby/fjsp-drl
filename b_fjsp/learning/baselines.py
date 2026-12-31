"""统一预算的规则、随机和策略评估，所有结果从同一环境独立验收。"""
from decimal import Decimal
from dataclasses import dataclass
import random
from time import monotonic

import torch

from ..actions import BatchAction
from ..batch_operators import CandidateDiagnostics
from ..encoding import build_encoding_input, build_graph_template
from ..environment import BusinessSchedulingEnv
from ..schedule_validator import validate_schedule
from ..sintering_baseline import ready_priority_sintering

RULE_METHODS = ("earliest_release", "f1_increment", "load_priority")
FINAL_SELECTION_PROTOCOL = "greedy_sample_sinter_v1"


@dataclass(frozen=True)
class FinalCandidate:
    """独立验收后的交付候选，保留重排父来源和原始采样编号。"""
    candidate_id: str
    tasks: tuple
    report: object
    source: str
    parent_source: object = None
    trial: object = None
    trial_seed: object = None

    @property
    def key(self):
        """沿用现有目标顺序：先比较 F1，再比较 F2。"""
        values = self.report.recomputed_metrics
        return values["f1"], values["f2"]

    def provenance(self):
        """导出基础类型来源，可同时写入评估表、精确排程和甘特图。"""
        return dict(source=self.source, parent_source=self.parent_source,
                    selected_candidate_id=self.candidate_id, selected_trial=self.trial,
                    selected_trial_seed=self.trial_seed, selection_protocol=FINAL_SELECTION_PROTOCOL)


@dataclass(frozen=True)
class FinalSelection:
    """四类候选的共同选优结果及实际推理、后处理预算。"""
    winner: FinalCandidate
    postprocessed: tuple
    audit: tuple
    trajectory_count: int
    valid_trajectories: int
    postprocess_attempts: int
    postprocess_seconds: float
    selection_seconds: float


def select_final_schedule(instance, baseline, trajectories, reward_config):
    """校验原方案并分别重排烧结，完整合法且符合阶段目标后按字典序选优。"""
    started = monotonic()
    candidates, originals, processed, audit = [], [], [], []
    trajectories = tuple(trajectories)
    cap = (reward_config.baseline.f1_limit + reward_config.f1_tolerance
           if reward_config.stage == "stage2" else None)

    def accept(candidate_id, tasks, source, parent_source=None, trial=None, trial_seed=None):
        """每个候选独立重算，不相信输入评估行或后处理返回的报告。"""
        report = validate_schedule(instance, tasks)
        reason = ""
        if not report.valid or not report.complete:
            reason = "independent_validation_failed"
        elif cap is not None and report.recomputed_metrics["f1"] > cap:
            reason = "f1_limit_exceeded"
        values = report.recomputed_metrics
        audit.append(dict(candidate_id=candidate_id, source=source, parent_source=parent_source,
                          trial=trial, trial_seed=trial_seed, accepted=not reason, reason=reason,
                          f1=values.get("f1"), f2=values.get("f2"),
                          issue_codes=[issue.code for issue in report.issues]))
        if reason:
            return None
        candidate = FinalCandidate(candidate_id, tuple(tasks), report, source, parent_source, trial, trial_seed)
        candidates.append(candidate)
        return candidate

    retained = accept("retained_baseline", baseline.tasks, "retained_baseline")
    if retained is not None:
        originals.append(retained)
    valid_trajectories = 0
    for index, (row, tasks) in enumerate(trajectories):
        source = row["method"]
        if source not in ("ppo_greedy", "ppo_sample"):
            raise ValueError("最终选优的模型轨迹须为贪心或采样结果")
        candidate_id = f"{source}:{index}"
        trial = row.get("trial") if source == "ppo_sample" else None
        if not row["complete"]:
            audit.append(dict(candidate_id=candidate_id, source=source, parent_source=None,
                              trial=trial, accepted=False, reason=row.get("episode_status", "trajectory_failed")))
            continue
        candidate = accept(candidate_id, tasks, source, trial=trial, trial_seed=row.get("trial_seed"))
        if candidate is not None:
            originals.append(candidate)
            valid_trajectories += 1
    postprocess_seconds = 0.0
    for original in originals:
        tick = monotonic()
        candidate_id = "ready_sinter:" + original.candidate_id
        try:
            result = ready_priority_sintering(instance, original.tasks)
        except ValueError as error:
            # 启发式后处理可能在有限日历内失败，保留原始可行方案继续参与选优。
            audit.append(dict(candidate_id=candidate_id, source="ready_sinter",
                              parent_source=original.source, trial=original.trial,
                              accepted=False, reason="postprocess_failed", detail=str(error)))
        else:
            candidate = accept(candidate_id, result.tasks, "ready_sinter", original.source,
                               original.trial, original.trial_seed)
            if candidate is not None:
                processed.append(candidate)
        postprocess_seconds += monotonic() - tick
    if not candidates:
        raise ValueError(f"没有通过独立验收和目标检查的最终候选 {instance.config.instance_id}")
    # 同分优先标明原始模型确实生成了该结果，避免无改善的重排冒领来源。
    priority = {"ppo_greedy": 0, "ppo_sample": 1, "retained_baseline": 2, "ready_sinter": 3}
    winner = min(candidates, key=lambda c: (*c.key, priority[c.source], c.candidate_id))
    return FinalSelection(winner, tuple(processed), tuple(audit), len(trajectories), valid_trajectories,
                          len(originals), postprocess_seconds, monotonic()-started)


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


def run_trial(instance, reward_config, candidate_config, episode_config, method, *, seed, policy=None,
              on_schedule=None, inference_config=None):
    """包含环境初始化、候选、网络和独立校验的完整单轨迹计时。"""
    started = monotonic()
    env = BusinessSchedulingEnv(instance, reward_config=reward_config,
                                 candidate_config=candidate_config, episode_config=episode_config,
                                 inference_config=inference_config)
    observation, info = env.reset(seed=seed)
    template = build_graph_template(instance, policy.schema) if policy else None
    objective_reward = failure_reward = f1_violation_reward = 0.0
    candidate_total = feasible_total = 0
    target_masked_total = physical_feasible_total = 0
    rng = random.Random(seed)
    while info["action_available"]:
        if policy is not None:
            inputs = build_encoding_input(instance, observation, template, policy.schema)
            index = policy.act(inputs, deterministic=method.endswith("greedy")).action_index
        else:
            index = choose_rule(instance, observation, method, rng)
        counts = len(observation.candidates), sum(observation.action_mask)
        # 分别记录物理解码可行量和目标过滤量，避免把目标掩码误当成解码失败。
        target_masked = sum(c.status == "F1_TARGET_MASKED" for c in observation.candidates)
        observation, _, _, _, info = env.step(index)
        if info["selected_candidate_id"] is not None:
            candidate_total += counts[0]
            feasible_total += counts[1]
            target_masked_total += target_masked
            physical_feasible_total += counts[1] + target_masked
            objective_reward += float(info["reward_components"].objective_reward)
            failure_reward += float(info["reward_components"].failure_reward)
            f1_violation_reward += float(info["reward_components"].f1_violation_reward)
    report = env.validate_current_schedule()
    if on_schedule is not None:
        # 可视化导出直接接收本次实际执行的任务，避免用指标反推时间线。
        on_schedule(env.get_schedule(), report)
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
        f1_violation_reward=f1_violation_reward, stage2_mode=reward_config.stage2_mode,
        inference_f1_target_mask=info["inference_f1_target_mask"],
        effective_f1_target_mask=info["effective_f1_target_mask"],
        effective_f1_limit_enforced=info["effective_f1_limit_enforced"],
        cumulative_reward=info["cumulative_reward"], remaining_qty_kg=info["remaining_qty_kg"],
        partial_f1=info["objectives"].f1, f2_contribution=info["objectives"].f2_contribution,
        target_masked_total=target_masked_total, physical_feasible_total=physical_feasible_total,
        effective_failure_penalty=info["effective_failure_penalty"],
        candidate_diagnostics=info["candidate_diagnostics"],
        cached=False, trial_seed=seed)
    return result


def benchmark_trials(instance, reward_config, candidate_config, episode_config, method,
                     *, attempts, seed, policy=None, on_schedule=None, inference_config=None):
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
                                   seed=trial_seed, policy=policy, on_schedule=on_schedule,
                                   inference_config=inference_config)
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
    diagnostics = CandidateDiagnostics()
    for row in rows:
        diagnostics.merge(row.get("candidate_diagnostics", {}))
    result.update(method=method or selected["method"], trials=len(rows), valid_trials=len(valid),
                  trajectory_success_rate=len(valid) / len(rows), trajectory_budget=len(rows),
                  elapsed_seconds=sum(r["elapsed_seconds"] for r in rows),
                  candidate_total=sum(r["candidate_total"] for r in rows),
                  feasible_total=sum(r["feasible_total"] for r in rows), trial=None, trial_seed=None,
                  target_masked_total=sum(r.get("target_masked_total", 0) for r in rows),
                  physical_feasible_total=sum(r.get("physical_feasible_total", 0) for r in rows),
                  candidate_diagnostics=diagnostics.snapshot(),
                  budget_class="single" if len(rows) == 1 else "multi")
    if not valid:
        result.update(episode_status="NO_COMPLETE_SOLUTION", f1=None, f2=None)
    return result
