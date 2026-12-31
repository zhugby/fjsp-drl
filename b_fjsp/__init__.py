"""业务 FJSP 输入加载与校验。"""
from .loader import check_instance, load_instance
from .models import BusinessInstance, InstanceValidationError, ValidationIssue, ValidationReport

__all__ = ["check_instance", "load_instance", "BusinessInstance",
           "InstanceValidationError", "ValidationIssue", "ValidationReport"]

from .decoder import preview
from .state import create_initial_state, commit, metrics

__all__ += ["preview", "create_initial_state", "commit", "metrics"]

# 最终任务验收直接读取实例与任务列表，独立于解码器运行状态。
from .schedule_validator import validate_schedule, ScheduleValidationReport, ScheduleIssue

__all__ += ["validate_schedule", "ScheduleValidationReport", "ScheduleIssue"]

# 候选生成和动作掩码可供规则策略与后续学习策略共同调用。
from .candidates import Candidate, CandidateBatch, CandidateConfig
from .candidate_generator import generate_candidates
from .batch_operators import BatchOperatorConfig

__all__ += ["Candidate", "CandidateBatch", "CandidateConfig", "generate_candidates"]
__all__ += ["BatchOperatorConfig"]

# 业务环境使用结构化观察和候选下标动作，供规则策略及后续训练调用。
from .environment import BusinessSchedulingEnv, EpisodeConfig, EpisodeStateError, InvalidActionError
from .rewards import F1Baseline, RewardConfig
from .inference import InferenceConfig

__all__ += ["BusinessSchedulingEnv", "EpisodeConfig", "EpisodeStateError",
            "InvalidActionError", "F1Baseline", "RewardConfig", "InferenceConfig"]
