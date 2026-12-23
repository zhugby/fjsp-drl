"""分段工作日历，无逐分钟扫描。"""
from decimal import Decimal

from .schedule import DecodeFailure

ZERO = Decimal(0)


class WorkCalendar:
    """封装已排序的工作窗口，所有时间均为相对排程起点的分钟数。"""
    def __init__(self, windows):
        """复制窗口边界，后续计算不修改实例日历。"""
        self.windows = tuple((w.start_min, w.end_min) for w in windows)

    def next_open(self, instant):
        """返回不早于给定时刻的可工作时刻，越过有限日历时报错。"""
        for start, end in self.windows:
            if instant < end:
                return max(instant, start)
        raise DecodeFailure("calendar_exhausted", "日历覆盖不足", "NO_FEASIBLE_WINDOW")

    def is_open(self, instant):
        """判断时刻是否落入左闭右开的工作窗口。"""
        return any(start <= instant < end for start, end in self.windows)

    def working_duration(self, start, end):
        """累计区间与工作窗口的交集长度，停班时长不计入作业量。"""
        return sum((max(ZERO, min(end, b) - max(start, a)) for a, b in self.windows), ZERO)

    def advance(self, start, duration):
        """累计有效作业分钟，跨停班续作；零时长保持输入时刻。"""
        if duration < 0:
            raise ValueError("作业时长不能为负")
        if duration == 0:
            return start
        # 仅扣除工作窗口内的作业量，跨越停班时保留剩余量继续计算。
        remaining = duration
        for left, right in self.windows:
            current = max(left, start)
            if current >= right:
                continue
            available = right - current
            if remaining <= available:
                return current + remaining
            remaining -= available
        raise DecodeFailure("calendar_exhausted", "日历无法容纳完整任务", "NO_FEASIBLE_WINDOW")

    def start_for_end(self, end, duration, lower):
        """反推开始。返回能精确结束的最早可工作起点，拒绝停班空等。"""
        if duration == 0:
            if end >= lower and self.is_open(end):
                return end
            return None
        # 从结束时刻向前累计工作量；反推后还须正向核对，拒绝空等填缝。
        remaining = duration
        for left, right in reversed(self.windows):
            current = min(right, end)
            if current <= left:
                continue
            available = current - left
            if remaining <= available:
                start = current - remaining
                if start >= lower and self.advance(start, duration) == end:
                    return start
                return None
            remaining -= available
        return None

    def earliest_end(self, lower, duration):
        """从合法的最早起点推进作业，得到第一个可完成时刻。"""
        return self.advance(self.next_open(lower), duration)

    def end_intervals(self, lower, duration):
        """返回可达结束区间及左右端点是否包含。

        正时长在工作窗口左端点处不可完成，右端点处可以完成。
        零时长端点直接沿工作窗口定义。
        """
        earliest = self.earliest_end(lower, duration)
        for left, right in self.windows:
            lo = max(left, earliest)
            if lo > right:
                continue
            # 正时长不能恰在独立工作窗口左端完成，除非前段已实际衔接到此处。
            left_closed = duration == 0 or lo > left
            if lo == earliest and self.start_for_end(lo, duration, lower) is not None:
                left_closed = True
            right_closed = duration > 0
            if lo < right or (lo == right and left_closed and right_closed):
                yield lo, right, left_closed, right_closed
