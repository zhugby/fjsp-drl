"""持续写出更新、回合、评估与配置，数值日志保留 Decimal 的精确文本。"""
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from decimal import Decimal
from pathlib import Path
import csv
import json


EVALUATION_COLUMNS = (
    "seed", "evaluation_seed", "stage", "update", "samples", "instance_id", "method",
    "budget_class", "trajectory_budget", "trials", "valid_trials", "trajectory_success_rate",
    "complete", "quantity_complete", "independent_valid", "episode_status", "source",
    "f1", "f2", "wash_count", "change_count", "change_and_wash_min", "max_wash_interval_min",
    "f1_limit", "within_limit", "elapsed_seconds", "baseline_preparation_seconds",
    "decision_steps", "candidate_total", "feasible_total", "objective_reward", "failure_reward",
    "cumulative_reward", "remaining_qty_kg", "cached", "trial", "trial_seed",
    "vs_initial", "vs_rule", "reference_f1", "reference_f2",
    "partial_f1", "f2_contribution", "target_masked_total", "physical_feasible_total",
    "effective_failure_penalty", "f1_violation_reward", "stage2_mode", "candidate_diagnostics",
    "inference_f1_target_mask", "effective_f1_target_mask", "effective_f1_limit_enforced",
    "parent_source", "selected_candidate_id", "selected_trial", "selected_trial_seed",
    "selection_protocol", "postprocess_attempts", "postprocess_valid", "postprocess_seconds",
    "selection_candidates", "selection_seconds", "input_trajectory_budget",
)


def plain(value):
    """递归转换配置和日志，Decimal 用文本保存，未知对象明确拒绝。"""
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


class RunLogger:
    """一个目录对应一个运行，已有配置时拒绝覆盖，确保日志可追溯。"""
    def __init__(self, directory, config):
        """创建配置与运行状态，JSONL 每次写入后关闭以保留中断前日志。"""
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "run_config.json").open("x", encoding="utf-8") as handle:
            json.dump(plain(config), handle, ensure_ascii=False, indent=2, allow_nan=False)
        self.write_status("running")

    def write_status(self, status, **details):
        """标记运行成功或异常，曲线可对失败运行的已有日志重新生成。"""
        path = self.directory / "run_status.json"
        path.write_text(json.dumps(plain(dict(status=status, **details)), ensure_ascii=False,
                                   indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def append_json(self, filename, row):
        """一条记录占一行，禁止 NaN 混入诊断文件。"""
        content = json.dumps(plain(row), ensure_ascii=False, allow_nan=False)
        with (self.directory / filename).open("a", encoding="utf-8") as handle:
            handle.write(content + "\n")

    def append_evaluation(self, filename, row):
        """使用固定 CSV 字段，嵌套未排量以 JSON 单元格保存。"""
        data = plain(row)
        if "remaining_qty_kg" in data:
            data["remaining_qty_kg"] = json.dumps(data["remaining_qty_kg"], ensure_ascii=False)
        if "candidate_diagnostics" in data:
            data["candidate_diagnostics"] = json.dumps(data["candidate_diagnostics"], ensure_ascii=False)
        extra = set(data) - set(EVALUATION_COLUMNS)
        if extra:
            raise ValueError(f"评估字段未声明 {extra}")
        path = self.directory / filename
        exists = path.exists() and path.stat().st_size > 0
        with path.open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=EVALUATION_COLUMNS)
            if not exists:
                writer.writeheader()
            writer.writerow(data)
