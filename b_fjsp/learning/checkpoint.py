"""仅保存张量及基础数据结构，恢复时从新回合开始，避免复用旧策略轨迹。"""
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
import json
import os
import random
import tempfile

import torch

from ..candidates import CandidateConfig
from ..encoding import EncoderConfig, FeatureSchema
from ..environment import EpisodeConfig
from ..inference import InferenceConfig
from ..models import ObjectiveConfig
from ..rewards import F1Baseline, RewardConfig
from ..schedule import ScheduledTask, TaskMember, TaskPhase
from .policy import BusinessActorCritic, PolicyConfig
from .ppo import PPOConfig, PPOUpdater

# 业务与候选语义单独记录，不与神经网络张量格式版本混用。
BUSINESS_SEMANTICS = "mix_setup_max_v2"
CANDIDATE_PROTOCOL = "operators_v2_basic_batches"


def instance_signature(instance):
    """保存业务输入的规范化内容，恢复时拒绝同 ID 下悄悄改变规则或产能。"""
    tables = dict(config=asdict(instance.config))
    mappings = {
        "jobs": instance.jobs_by_id, "operations": instance.operations_by_id,
        "machines": instance.machines_by_id, "options": instance.options_by_pair,
        "machine_initial": instance.machine_initial_states_by_id,
        "operation_initial": instance.operation_initial_states_by_id}
    for name, mapping in mappings.items():
        tables[name] = [asdict(mapping[key]) for key in sorted(mapping)]
    tables["calendars"] = {mid: [asdict(w) for w in instance.calendars_by_machine[mid]]
                           for mid in sorted(instance.calendars_by_machine)}
    return json.dumps(tables, sort_keys=True, ensure_ascii=False, default=str)


def reward_to_dict(config):
    """将 Decimal 和基准转换为安全基础类型，保留完整目标绑定信息。"""
    baseline = config.baseline
    return dict(stage=config.stage, f2_scale=str(config.f2_scale),
                f1_tolerance=str(config.f1_tolerance), failure_penalty=str(config.failure_penalty),
                stage2_failure_floor=config.stage2_failure_floor, f1_target_mask=config.f1_target_mask,
                stage2_mode=config.stage2_mode, f1_violation_penalty=str(config.f1_violation_penalty),
                baseline=None if baseline is None else dict(
                    instance_id=baseline.instance_id, rule_version=baseline.rule_version,
                    objective={k: str(v) for k, v in asdict(baseline.objective).items()},
                    f1_limit=str(baseline.f1_limit)))


def reward_from_dict(data):
    """恢复相同数值口径，环境还会检查基准与实例是否一致。"""
    data = data.copy()
    # 老文件未声明开关时保持历史语义，避免复现和续训悄悄改变目标。
    data.setdefault("stage2_failure_floor", False)
    data.setdefault("f1_target_mask", False)
    data.setdefault("stage2_mode", "hard_limit")
    data.setdefault("f1_violation_penalty", "1")
    baseline = data.pop("baseline")
    if baseline is not None:
        baseline = F1Baseline(baseline["instance_id"], baseline["rule_version"],
                              ObjectiveConfig(**{k: Decimal(v) for k, v in baseline["objective"].items()}),
                              Decimal(baseline["f1_limit"]))
    return RewardConfig(baseline=baseline, **data)


def task_to_dict(task):
    """完整任务转换为基础结构，保留用于独立重验的所有时间和数量。"""
    return dict(task_id=task.task_id, machine_id=task.machine_id, operation_code=task.operation_code,
                occupation_start_min=str(task.occupation_start_min),
                production_end_min=str(task.production_end_min), release_min=str(task.release_min),
                phases=[dict(kind=p.kind, start_min=str(p.start_min), end_min=str(p.end_min),
                             work_min=str(p.work_min)) for p in task.phases],
                members=[dict(operation_id=m.operation_id, qty_units=m.qty_units,
                              qty_kg=str(m.qty_kg), flow_ready_min=str(m.flow_ready_min)) for m in task.members])


def task_from_dict(data):
    """按明确数据类重建任务，不执行文件中的任意 Python 对象。"""
    phases = tuple(TaskPhase(p["kind"], Decimal(p["start_min"]), Decimal(p["end_min"]),
                             Decimal(p["work_min"])) for p in data["phases"])
    members = tuple(TaskMember(m["operation_id"], m["qty_units"], Decimal(m["qty_kg"]),
                               Decimal(m["flow_ready_min"])) for m in data["members"])
    return ScheduledTask(data["task_id"], data["machine_id"], data["operation_code"], phases, members,
                         Decimal(data["occupation_start_min"]), Decimal(data["production_end_min"]),
                         Decimal(data["release_min"]))


@dataclass
class LoadedCheckpoint:
    """恢复后的策略、优化器和采样配置，回合本身不跨保存边界恢复。"""
    updater: PPOUpdater
    reward_configs: dict
    candidate_config: CandidateConfig
    episode_config: EpisodeConfig
    metadata: dict
    baselines: dict
    sampler: dict
    best_state: object
    inference_config: object = None


def save_checkpoint(path, updater, *, reward_configs, candidate_config, episode_config,
                    metadata=None, baselines=None, sampler=None, best_state=None, inference_config=None):
    """先写同目录临时文件，再原子替换目标，失败不会损坏旧 checkpoint。"""
    policy = updater.policy
    payload = dict(
        version=1, business_semantics=BUSINESS_SEMANTICS, candidate_protocol=CANDIDATE_PROTOCOL,
        schema=policy.schema.to_json(), encoder_config=asdict(policy.encoder_config),
        policy_config=asdict(policy.policy_config), ppo_config=asdict(updater.config),
        model=policy.state_dict(), optimizer=updater.optimizer.state_dict(),
        update_count=updater.update_count, sample_count=updater.sample_count, stage=updater.stage,
        reward_configs={key: reward_to_dict(value) for key, value in reward_configs.items()},
        candidate_config=asdict(candidate_config), episode_config=asdict(episode_config),
        inference_config=asdict(inference_config if inference_config is not None else InferenceConfig(None)),
        metadata=metadata or {}, baselines=baselines or {}, sampler=sampler or {}, best_state=best_state,
        torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(path, *, device="cpu", restore_rng=True):
    """用 weights_only 加载，重建相同网络并恢复 Adam 状态和计数。"""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["version"] != 1:
        raise ValueError("不支持的 checkpoint 版本")
    policy = BusinessActorCritic(FeatureSchema.from_json(payload["schema"]),
                                EncoderConfig(**payload["encoder_config"]),
                                PolicyConfig(**payload["policy_config"])).to(device)
    policy.load_state_dict(payload["model"])
    updater = PPOUpdater(policy, PPOConfig(**payload["ppo_config"]),
                         stage=payload.get("stage", payload["metadata"].get("stage", "stage1")))
    updater.optimizer.load_state_dict(payload["optimizer"])
    updater.update_count = payload["update_count"]
    updater.sample_count = payload["sample_count"]
    if restore_rng:
        torch.set_rng_state(payload["torch_rng"])
        random.setstate(payload["python_rng"])
        if payload["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
    # 旧文件没有独立保底字段，恢复时保持关闭；新文件则使用实际保存的预算。
    candidate_data = dict(payload["candidate_config"])
    candidate_data.setdefault("fallback_max_previews", 0)
    # 旧模型未保存推理开关时继承原语义，显式评估配置仍可覆盖它。
    inference = InferenceConfig(**payload.get("inference_config", {"f1_target_mask": None}))
    return LoadedCheckpoint(updater, {k: reward_from_dict(v) for k, v in payload["reward_configs"].items()},
                            CandidateConfig(**candidate_data), EpisodeConfig(**payload["episode_config"]),
                            payload["metadata"], payload["baselines"], payload["sampler"], payload["best_state"], inference)
