"""确定性只读试排入口。"""
from copy import deepcopy
from types import MappingProxyType

from .actions import BatchAction, JointAction, RegularAction, SprayAfterWipAction
from .batch_decoder import decode_batch
from .joint_decoder import decode_joint, decode_wip_spray
from .regular_decoder import decode_regular
from .schedule import DecodeFailure, PreviewResult, SchedulePlan
from .state import apply_tasks


def freeze(value):
    """递归冻结附加预期，防止调用方改写试排计划中的嵌套数据。"""
    if isinstance(value, dict):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(freeze(v) for v in value)
    return value


def preview(instance, state, action):
    """在状态副本上确定性试排，返回可提交计划或结构化失败原因。"""
    with state._lock:
        if state.instance is not instance:
            return PreviewResult("INVALID_ACTION", issue=DecodeFailure(
                "instance_mismatch", "状态属于其他实例", "INVALID_ACTION"))
        decoders = {RegularAction: decode_regular, JointAction: decode_joint,
                    BatchAction: decode_batch, SprayAfterWipAction: decode_wip_spray}
        decoder = decoders.get(type(action))
        if decoder is None:
            return PreviewResult("INVALID_ACTION", issue=DecodeFailure(
                "unknown_action_type", "动作类型无效", "INVALID_ACTION"))
        # 类型注解不会阻止调用方传入错误类型，先拒绝非法 ID。
        from dataclasses import fields
        for field in fields(action):
            if field.name.endswith("_id") and not isinstance(getattr(action, field.name), str):
                return PreviewResult("INVALID_ACTION", issue=DecodeFailure(
                    "invalid_id", "动作 ID 必须为字符串", "INVALID_ACTION"))
        # 解码与状态演算使用同一版本副本，试排不会消耗正式剩余量。
        data = deepcopy(state._data)
        try:
            tasks, extra = decoder(instance, data, action)
            # 在副本上演算提交后历史，得到可供回放核对的喷雾状态。
            apply_tasks(instance, data, tasks)
            expected = dict(tasks=[t.to_reference() for t in tasks], **extra)
            spray_tasks = [t for t in tasks if t.operation_code == "Z0549"]
            if spray_tasks:
                machine = data["machines"][spray_tasks[0].machine_id]
                expected["spray_state_after"] = {
                    key: machine[key] for key in ("last_material_code", "last_material_type",
                    "last_particle_grade", "qty_since_wash_kg", "last_wash_end_min")}
            return PreviewResult("FEASIBLE", SchedulePlan(
                instance, state._token, state._version, instance.config.rule_version,
                action, tasks, freeze(expected)))
        # 业务失败返回诊断，意外程序异常继续抛出，便于暴露实现缺陷。
        except DecodeFailure as issue:
            return PreviewResult(issue.status, issue=issue)
