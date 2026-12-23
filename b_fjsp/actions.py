"""解码器动作。批次数量采用实例的整数重量刻度。"""
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class RegularAction:
    """整道常规工序的设备指派，工序剩余量由解码器读取。"""
    operation_id: str
    machine_id: str


@dataclass(frozen=True)
class JointAction:
    """同一工单的球磨、喷雾设备组合，由解码器联合确定时间。"""
    job_id: str
    ball_machine_id: str
    spray_machine_id: str


@dataclass(frozen=True)
class BatchMember:
    """原工序参加本批次的分配量，qty_units 使用整数重量刻度。"""
    operation_id: str
    qty_units: int


@dataclass(frozen=True)
class BatchAction:
    """一个设备上的完整批次，成员元组可以跨原工单。"""
    machine_id: str
    members: Tuple[BatchMember, ...]


@dataclass(frozen=True)
class SprayAfterWipAction:
    """给在制球磨衔接喷雾，球磨结束作为固定锚点。"""
    operation_id: str
    machine_id: str
