"""候选、掩码、预算与覆盖统计，均使用可复现的稳定动作标识。"""
from dataclasses import dataclass
import json
from typing import Optional, Tuple

from .actions import BatchAction, JointAction, RegularAction, SprayAfterWipAction
from .schedule import DecodeFailure, SchedulePlan


@dataclass(frozen=True)
class CandidateConfig:
    """硬预算限制最终候选量；初始预算不足且全不可行时逐轮扩大至硬上限。"""
    max_candidates: int = 128
    initial_candidates: int = 32
    regular_budget: int = 48
    joint_budget: int = 48
    batch_budget: int = 64
    per_machine_batch_budget: int = 16
    batch_seed_limit: int = 8
    subset_threshold: int = 6
    max_expansions: int = 2

    def __post_init__(self):
        """拒绝布尔预算、负预算和可能造成指数枚举失控的配置。"""
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"{name} 必须为整数")
            if value < 0:
                raise ValueError(f"{name} 不能为负数")
        for name in ("max_candidates", "initial_candidates", "regular_budget", "joint_budget",
                     "batch_budget", "per_machine_batch_budget", "batch_seed_limit"):
            if getattr(self, name) == 0:
                raise ValueError(f"{name} 必须大于零")
        if self.initial_candidates > self.max_candidates:
            raise ValueError("初始候选量不能超过总硬上限")
        if self.subset_threshold > 10:
            raise ValueError("子集枚举阈值最大为 10")


@dataclass(frozen=True)
class Candidate:
    """候选携带原动作和原状态上的试排结果，可行时计划可直接提交。"""
    candidate_id: str
    action_type: str
    action: object
    status: str
    plan: Optional[SchedulePlan]
    issue: Optional[DecodeFailure]


@dataclass(frozen=True)
class CandidateBatch:
    """mask[i] 与 candidates[i] 对齐；统计及覆盖信息为只读映射。"""
    state_version: int
    candidates: Tuple[Candidate, ...]
    mask: Tuple[bool, ...]
    status: str
    stats: object
    coverage: object


def action_identity(action):
    """规范化批次成员顺序，使用 JSON 内容标识避免依赖进程随机哈希。"""
    if isinstance(action, RegularAction):
        kind, values = "regular", [action.operation_id, action.machine_id]
    elif isinstance(action, JointAction):
        kind, values = "joint", [action.job_id, action.ball_machine_id, action.spray_machine_id]
    elif isinstance(action, SprayAfterWipAction):
        kind, values = "wip_spray", [action.operation_id, action.machine_id]
    elif isinstance(action, BatchAction):
        kind = "batch"
        values = [action.machine_id, sorted((m.operation_id, m.qty_units) for m in action.members)]
    else:
        raise ValueError("不支持的候选动作类型")
    return kind, json.dumps([kind, *values], ensure_ascii=False, separators=(",", ":"))
