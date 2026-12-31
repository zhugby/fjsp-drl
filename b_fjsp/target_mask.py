"""在物理解码掩码之上附加阶段二目标约束，不改变解码器的业务含义。"""
from dataclasses import replace

from .decoder import freeze
from .rewards import projected_objectives
from .schedule import DecodeFailure


def apply_f1_target_mask(instance, data, batch, values, config, *, enabled=None):
    """保留目标投影与失败诊断，当前目标只会递增，因此超限动作可安全排除。"""
    # 推理覆盖仅改变动作保护，训练奖励配置保持原值。
    if config.stage != "stage2" or not (config.f1_target_mask if enabled is None else enabled):
        return batch
    limit = config.baseline.f1_limit + config.f1_tolerance
    candidates, mask = [], []
    for candidate, physical in zip(batch.candidates, batch.mask):
        allowed = physical
        if physical and projected_objectives(instance, data, values, candidate.plan).f1 > limit:
            allowed = False
            candidate = replace(candidate, status="F1_TARGET_MASKED", issue=DecodeFailure(
                "f1_target_exceeded", "候选预计 F1 超过阶段二上限", "F1_TARGET_MASKED"))
        candidates.append(candidate)
        mask.append(allowed)
    physical_count, effective_count = sum(batch.mask), sum(mask)
    stats = dict(batch.stats, physical_feasible=physical_count,
                 target_masked=physical_count-effective_count, feasible=effective_count)
    status = "F1_TARGET_EXHAUSTED" if physical_count and not effective_count else batch.status
    coverage = dict(batch.coverage)
    if status == "F1_TARGET_EXHAUSTED":
        coverage["diagnostic"] = "当前受限候选均超出 F1 预算，不代表实例全局不可行"
    return replace(batch, candidates=tuple(candidates), mask=tuple(mask), status=status,
                   stats=freeze(stats), coverage=freeze(coverage))
