"""从落盘日志重新生成学习曲线，缺失或失败目标保持空缺，不补成零。"""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

METHOD_LABELS = {
    "ppo_greedy": "PPO greedy (1)", "ppo_sample": "PPO best-of-K",
    "ppo_best_so_far": "PPO historical best", "initial_greedy": "Initial greedy (1)",
    "earliest_release": "Earliest release", "f1_increment": "F1 increment",
    "load_priority": "Load priority", "random_sample": "Random best-of-K",
    "random_single": "Random (1)", "initial_sample": "Initial best-of-K",
    "final_combined": "Greedy + samples + sintering + retained",
    "ready_sinter": "Ready-priority sintering (postprocess)",
}


def read_csv(path):
    """兼容空结果文件，CSV 精确文本在绘图时才转换为浮点数。"""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path):
    """逐行加载更新和回合日志，支持训练中断后重新绘图。"""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metric_series(rows, stage, method, metric, instance_id=None):
    """先逐种子汇总，再取跨种子中位数及范围，避免样本多的种子权重更大。"""
    grouped = defaultdict(list)
    for row in rows:
        if row["stage"] != stage or row["method"] != method or instance_id and row["instance_id"] != instance_id:
            continue
        group = grouped[(int(row["samples"]), row["seed"])]
        if metric == "complete":
            value = float(row["complete"] == "True")
        elif metric == "retained":
            value = float(row["source"] == "retained_baseline")
        else:
            if row["complete"] != "True" or not row.get(metric):
                continue
            value = float(row[metric])
        group.append(value)
    points = defaultdict(list)
    for (samples, _), values in grouped.items():
        points[samples].append(statistics.mean(values) if values else float("nan"))
    result = []
    for x, values in sorted(points.items()):
        valid = [value for value in values if math.isfinite(value)]
        result.append((x, statistics.median(valid), min(valid), max(valid)) if valid else
                      (x, float("nan"), float("nan"), float("nan")))
    return result


def logged_series(records, stage, field, samples_key):
    """日志先按种子及横轴聚合，再绘制跨种子中位数和范围。"""
    grouped = defaultdict(list)
    for row in records:
        if row["stage"] == stage:
            grouped[(row[samples_key], row["seed"])].append(float(row[field]))
    points = defaultdict(list)
    for (samples, _), values in grouped.items():
        points[samples].append(statistics.mean(values))
    return [(x, statistics.median(y), min(y), max(y)) for x, y in sorted(points.items())]


def draw_series(axis, points, label):
    """多种子时展示中位数和范围，单种子保留原始评估点。"""
    if not points:
        return
    x, y, lower, upper = zip(*points)
    line = axis.plot(x, y, marker=".", linewidth=1.3, label=label)[0]
    if any(a != b for a, b in zip(lower, upper)):
        axis.fill_between(x, lower, upper, color=line.get_color(), alpha=.12)


def save_figure(figure, path):
    """直接使用 Agg 画布保存 PNG，无需图形桌面或改变用户交互后端。"""
    FigureCanvasAgg(figure)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    figure.clear()


def generate_curves(directory):
    """可对单次运行或包含多个 seed_* 目录的实验重新生成六组曲线。"""
    root = Path(directory)
    folders = [root] if (root / "evaluations.csv").exists() else sorted(
        p.parent for p in root.glob("seed_*/evaluations.csv"))
    if not folders:
        raise ValueError("没有可绘制的评估日志")
    rows = [r for folder in folders for r in read_csv(folder / "evaluations.csv")]
    updates = [r for folder in folders for r in read_jsonl(folder / "updates.jsonl")]
    episodes = [r for folder in folders for r in read_jsonl(folder / "episodes.jsonl")]
    target = root / "curves"
    target.mkdir(parents=True, exist_ok=True)
    outputs = []
    # 单轨迹与等 K 轨迹分开比较，历史选优与组合结果在逐实例图中另行标识。
    panels = (
        ("learning_curves.png", "Single trajectory comparison",
         ("ppo_greedy", "initial_greedy", "earliest_release", "f1_increment", "load_priority", "random_single")),
        ("search_curves.png", "Equal best-of-K trajectory comparison",
         ("ppo_sample", "initial_sample", "random_sample")),
    )
    for filename, title, methods in panels:
        business = Figure(figsize=(15, 10), layout="constrained")
        axes = business.subplots(2, 2)
        for axis, stage, metric, caption in (
                (axes[0, 0], "stage1", "f1", "Stage 1 mean F1 (complete only)"),
                (axes[0, 1], "stage2", "f2", "Stage 2 mean F2 (within limit, complete only)"),
                (axes[1, 0], "stage1", "complete", "Stage 1 complete instance fraction"),
                (axes[1, 1], "stage2", "complete", "Stage 2 complete instance fraction")):
            for method in methods:
                draw_series(axis, metric_series(rows, stage, method, metric), METHOD_LABELS[method])
            axis.set(title=caption, xlabel="Stage sampled transitions")
            if metric == "complete":
                axis.set_ylim(-.02, 1.03)
            axis.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8, ncol=2)
        business.suptitle(title)
        outputs.append(target / filename)
        save_figure(business, outputs[-1])

    ids = sorted({r["instance_id"] for r in rows})
    per_instance = Figure(figsize=(15, max(4, 2.5 * len(ids))), layout="constrained")
    axes = per_instance.subplots(len(ids), 2, squeeze=False)
    for index, instance_id in enumerate(ids):
        for column, (stage, metric) in enumerate((("stage1", "f1"), ("stage2", "f2"))):
            axis = axes[index, column]
            for method, label in METHOD_LABELS.items():
                draw_series(axis, metric_series(rows, stage, method, metric, instance_id), label)
            axis.set(title=f"{instance_id} / {stage} / {metric.upper()}", xlabel="Sampled transitions")
            axis.grid(alpha=.2)
    axes[0, 0].legend(fontsize=6, ncol=2)
    outputs.append(target / "per_instance.png")
    save_figure(per_instance, outputs[-1])

    optimization = Figure(figsize=(15, 8), layout="constrained")
    axes = optimization.subplots(2, 3)
    for axis, metric in zip(axes.flat, ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm")):
        for stage in ("stage1", "stage2"):
            draw_series(axis, logged_series(updates, stage, metric, "samples"), stage)
        axis.set(title=metric, xlabel="Stage sampled transitions")
        axis.grid(alpha=.2)
        axis.legend()
    outputs.append(target / "optimizer.png")
    save_figure(optimization, outputs[-1])

    rewards = Figure(figsize=(14, 5), layout="constrained")
    axes = rewards.subplots(1, 2)
    for axis, stage in zip(axes, ("stage1", "stage2")):
        for field in ("cumulative_reward", "objective_reward", "failure_reward", "f1_violation_reward"):
            # 老日志没有软惩罚分项，保持兼容，不凭空补零。
            complete = [row for row in episodes if row["status"] == "COMPLETED" and field in row]
            draw_series(axis, logged_series(complete, stage, field, "logged_at_samples"), field)
        axis.set(title=f"{stage} complete-episode rewards", xlabel="Logged sampled transitions")
        axis.grid(alpha=.2)
        axis.legend()
    outputs.append(target / "rewards.png")
    save_figure(rewards, outputs[-1])

    failures = Figure(figsize=(14, 5), layout="constrained")
    axes = failures.subplots(1, 2)
    for axis, stage in zip(axes, ("stage1", "stage2")):
        statuses = sorted({r["status"] for r in episodes if r["stage"] == stage} - {"COMPLETED"})
        for status in statuses:
            classified = [dict(row, status_fraction=float(row["status"] == status)) for row in episodes]
            draw_series(axis, logged_series(classified, stage, "status_fraction", "logged_at_samples"), status)
        axis.set(title=f"{stage} ended-episode failure fractions", xlabel="Logged sampled transitions", ylim=(-.03, 1.03))
        axis.grid(alpha=.2)
        if statuses:
            axis.legend(fontsize=8)
        else:
            axis.text(.5, .5, "No failed episodes logged", ha="center", transform=axis.transAxes)
    outputs.append(target / "failure_reasons.png")
    save_figure(failures, outputs[-1])

    retention = Figure(figsize=(12, 5), layout="constrained")
    axis = retention.subplots()
    for stage in ("stage1", "stage2"):
        draw_series(axis, metric_series(rows, stage, "final_combined", "retained"), stage)
    axis.set(title="Retained baseline fraction in composite results",
             xlabel="Stage sampled transitions", ylim=(-.03, 1.03))
    axis.legend()
    axis.grid(alpha=.2)
    outputs.append(target / "baseline_retention.png")
    save_figure(retention, outputs[-1])
    return tuple(outputs)
