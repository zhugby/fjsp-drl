"""业务回合的目标累计和两阶段奖励，全部采用 Decimal 保留可手算精度。"""
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Optional

from .models import ObjectiveConfig

ZERO = Decimal(0)
FAILURE_STATUSES = frozenset(("NO_CANDIDATE_FOUND", "OBJECTIVE_LIMIT_EXCEEDED",
                              "F1_TARGET_EXHAUSTED", "VALIDATION_FAILED"))


@dataclass(frozen=True)
class F1Baseline:
    """阶段二的第一层上限，绑定实例、规则及目标口径，避免跨实例误用。"""
    instance_id: str
    rule_version: str
    objective: ObjectiveConfig
    f1_limit: Decimal


@dataclass(frozen=True)
class RewardConfig:
    """stage1 优化 F1，stage2 在基准约束下优化固定缩放的 F2 增量。"""
    stage: str = "stage1"
    baseline: Optional[F1Baseline] = None
    f2_scale: Decimal = Decimal(1)
    f1_tolerance: Decimal = ZERO
    failure_penalty: Decimal = Decimal(1)
    # 新会话默认修复失败回报排序；旧 checkpoint 恢复时显式使用旧开关。
    stage2_failure_floor: bool = True
    f1_target_mask: bool = True

    def __post_init__(self):
        """拒绝无效阶段和非有限奖励参数；基准身份由环境结合实例检查。"""
        if self.stage not in ("stage1", "stage2"):
            raise ValueError("训练阶段只能为 stage1 或 stage2")
        if type(self.stage2_failure_floor) is not bool or type(self.f1_target_mask) is not bool:
            raise ValueError("阶段二奖励修正与目标掩码开关须为布尔值")
        for name in ("f2_scale", "f1_tolerance", "failure_penalty"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise ValueError(f"{name} 必须为有限数值")
            try:
                value = Decimal(str(value))
            except (ValueError, ArithmeticError):
                raise ValueError(f"{name} 必须为有限数值") from None
            if not value.is_finite() or value < 0:
                raise ValueError(f"{name} 必须为非负有限数值")
            object.__setattr__(self, name, value)
        if not self.f2_scale:
            raise ValueError("f2_scale 必须大于零")
        if self.stage == "stage2":
            if not isinstance(self.baseline, F1Baseline):
                raise ValueError("阶段二须提供带实例身份的 F1Baseline")
            value = self.baseline.f1_limit
            if isinstance(value, bool) or not isinstance(value, (int, Decimal)) or not Decimal(value).is_finite() or value < 0:
                raise ValueError("第一层目标上限必须为非负有限数值")
        elif self.baseline is not None:
            raise ValueError("第一层基准只用于阶段二")


def stage2_cost_bound(instance, config):
    """日历和期初生产时刻受时域约束，每工单加权生产完工不超过时域。"""
    return len(instance.jobs_by_id) * instance.config.horizon_min / config.f2_scale


def resolve_reward_config(instance, config):
    """按实例提高失败惩罚，确保未折扣累计回报中失败严格劣于完整成功。"""
    if config.stage != "stage2" or not config.stage2_failure_floor:
        return config
    # 完整成功回报至少为 -bound；失败目标贡献非负，再扣 bound+1 即严格更差。
    penalty = max(config.failure_penalty, stage2_cost_bound(instance, config) + Decimal(1))
    return replace(config, failure_penalty=penalty)


@dataclass(frozen=True)
class ObjectiveValues:
    """当前部分排程的目标分项，f2_contribution 包括尚未排完末道的已排份额。"""
    wash_count: int
    change_count: int
    change_and_wash_min: Decimal
    max_wash_interval_min: Decimal
    f1: Decimal
    f2_contribution: Decimal


@dataclass(frozen=True)
class RewardBreakdown:
    """单步目标增量、目标奖励与失败惩罚，供日志和训练核对。"""
    delta_f1: Decimal
    delta_f2: Decimal
    objective_reward: Decimal
    failure_reward: Decimal
    total: Decimal


def objective_values(instance, data):
    """从已提交状态求累计量，末道每份数量的贡献只计一次且不含后置。"""
    rules, weights = instance.config.rules, instance.config.objective
    washes = data["wash_events"]
    cost = len(washes) * rules.spray_wash_min + data["change_count"] * rules.spray_change_min
    interval = max((e["interval_min"] for e in washes if e["interval_min"] is not None), default=ZERO)
    final_ids = {route[-1].operation_id for route in instance.operations_by_job.values()}
    f2 = sum((member.qty_kg * task.production_end_min /
              instance.operations_by_id[member.operation_id].required_qty_kg
              for task in data["tasks"] for member in task.members if member.operation_id in final_ids), ZERO)
    return ObjectiveValues(len(washes), data["change_count"], cost, interval,
                           weights.alpha * cost / weights.k1 + weights.beta * interval / weights.k2, f2)


def projected_objectives(instance, data, before, plan):
    """从已试排计划计算候选的目标投影，避免修改状态或重复调用解码器。"""
    rules, weights = instance.config.rules, instance.config.objective
    wash_count, change_count = before.wash_count, before.change_count
    interval = before.max_wash_interval_min
    kind = plan.expected.get("pretreatment")
    if kind == "wash":
        wash_count += 1
        task = next(t for t in plan.tasks if t.operation_code == "Z0549")
        previous = data["machines"][task.machine_id]["last_wash_end_min"]
        if previous is not None:
            interval = max(interval, task.occupation_start_min - previous)
    elif kind == "change":
        change_count += 1
    cost = wash_count * rules.spray_wash_min + change_count * rules.spray_change_min
    final_ids = {route[-1].operation_id for route in instance.operations_by_job.values()}
    delta_f2 = sum((m.qty_kg * t.production_end_min /
                    instance.operations_by_id[m.operation_id].required_qty_kg
                    for t in plan.tasks for m in t.members if m.operation_id in final_ids), ZERO)
    return ObjectiveValues(wash_count, change_count, cost, interval,
                           weights.alpha * cost / weights.k1 + weights.beta * interval / weights.k2,
                           before.f2_contribution + delta_f2)


def calculate_reward(config, before, after, status):
    """成功提交才计算增量；搜索、目标或验收失败额外应用配置惩罚。"""
    delta_f1 = after.f1 - before.f1
    delta_f2 = after.f2_contribution - before.f2_contribution
    objective = -delta_f1 if config.stage == "stage1" else -delta_f2 / config.f2_scale
    failure = -config.failure_penalty if status in FAILURE_STATUSES else ZERO
    return RewardBreakdown(delta_f1, delta_f2, objective, failure, objective + failure)
