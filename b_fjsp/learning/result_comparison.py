"""纯结果文件夹对比：只读取 CSV 和运行配置，输出差异报告，不加载模型或启动训练。"""
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path


KEY_FIELDS = ("seed", "stage", "instance_id", "method", "budget_class")
METRICS = ("f1", "f2", "elapsed_seconds", "trajectory_success_rate", "partial_f1",
           "f2_contribution", "decision_steps", "wash_count", "change_count")


def number(value):
    """缺失数值保留空值，拒绝 NaN/无穷，避免失败结果被当成零目标。"""
    if value is None or value == "":
        return None
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"结果包含无效数值 {value!r}") from None
    if not result.is_finite():
        raise ValueError("结果数值必须有限")
    return result


def read_latest_results(directory):
    """支持实验总目录或单运行目录，逐实例和方法选择最后一个评估点。"""
    root = Path(directory).resolve()
    folders = [root] if (root / "evaluations.csv").is_file() else sorted(
        p.parent for p in root.glob("seed_*/evaluations.csv"))
    if not folders:
        raise ValueError(f"未找到 evaluations.csv：{root}；对照实验请指定 legacy 或 repaired 子目录")
    latest, configs = {}, []
    for folder in folders:
        status = folder / "run_status.json"
        if status.exists() and json.loads(status.read_text(encoding="utf-8")).get("status") != "completed":
            raise ValueError(f"运行尚未成功完成，请完成后再比较：{folder}")
        config = folder / "run_config.json"
        configs.append(json.loads(config.read_text(encoding="utf-8")) if config.exists() else {})
        with (folder / "evaluations.csv").open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {*KEY_FIELDS, "update", "complete", "f1", "f2"}
            if not required <= set(reader.fieldnames or ()):
                raise ValueError(f"结果表缺少字段 {sorted(required-set(reader.fieldnames or ())) }：{folder}")
            seen = set()
            for raw in reader:
                key = tuple(raw[field] for field in KEY_FIELDS)
                update = int(raw["update"])
                identity = key, update
                if identity in seen:
                    raise ValueError(f"同轮结果重复，无法确定比较对象：{identity}")
                seen.add(identity)
                if raw["complete"] not in ("True", "False"):
                    raise ValueError("complete 必须为 True 或 False")
                complete = raw["complete"] == "True"
                if complete and raw.get("independent_valid", "True") != "True":
                    raise ValueError("完整结果缺少独立验收通过标记")
                values = {name: number(raw.get(name)) for name in METRICS}
                if complete and (values["f1"] is None or values["f2"] is None):
                    raise ValueError("完整结果必须有 F1 和 F2")
                if not complete:
                    values["f1"] = values["f2"] = None
                row = dict(raw=raw, update=update, complete=complete, values=values)
                if key not in latest or update > latest[key]["update"]:
                    latest[key] = row
                elif update == latest[key]["update"]:
                    raise ValueError(f"不同文件包含相同评估身份：{key}")
    if not latest:
        raise ValueError(f"结果表为空：{root}")
    # 汇总表的 NO_COMPLETE_SOLUTION 会隐藏逐轨迹原因，存在原始表时补充同轮统计。
    trial_statuses = defaultdict(Counter)
    for folder in folders:
        path = folder / "evaluation_trials.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                key = tuple(row.get(field, "") for field in KEY_FIELDS)
                if key in latest and int(row["update"]) == latest[key]["update"]:
                    trial_statuses[key][row["episode_status"]] += 1
    for key, counts in trial_statuses.items():
        latest[key]["raw"]["trial_status_counts"] = json.dumps(dict(counts), ensure_ascii=False, sort_keys=True)
    return root, latest, configs


def format_number(value):
    """报告中缺失值展示破折号，小数保留四位便于阅读，CSV 保留精确值。"""
    if value is None:
        return "—"
    return format(value, ".4f").rstrip("0").rstrip(".") if value else "0"


def compare_pair(key, old, new):
    """对齐同种子、阶段、案例、方法和预算类别，逐项计算新减旧。"""
    row = dict(zip(KEY_FIELDS, key))
    row["change"] = "新增" if old is None else "缺失" if new is None else ""
    notes = []
    for prefix, result in (("old", old), ("new", new)):
        row[prefix+"_complete"] = result["complete"] if result else None
        for name in ("update", "samples", "source", "episode_status", "valid_trials", "trials",
                     "evaluation_seed", "trajectory_budget", "f1_limit", "trial_status_counts",
                     "parent_source", "selected_candidate_id", "selected_trial", "selection_protocol"):
            row[prefix+"_"+name] = result["raw"].get(name, "") if result else ""
        # 推理开关与训练奖励分列，旧结果缺字段时仍可读取。
        for name in ("stage2_mode", "inference_f1_target_mask", "effective_f1_target_mask"):
            row[prefix+"_"+name] = result["raw"].get(name, "") if result else ""
        for name in METRICS:
            row[prefix+"_"+name] = result["values"][name] if result else None
    if old is not None and new is not None:
        if old["complete"] != new["complete"]:
            row["change"] = "恢复成功" if new["complete"] else "成功转失败"
        elif not old["complete"]:
            row["change"] = "均失败"
        else:
            a = old["values"]["f1"], old["values"]["f2"]
            b = new["values"]["f1"], new["values"]["f2"]
            row["change"] = "目标改善" if b < a else "目标退化" if b > a else "目标相同"
        for name in ("evaluation_seed", "trajectory_budget", "f1_limit", "update", "samples"):
            a, b = row["old_"+name], row["new_"+name]
            if (number(a) != number(b)):
                notes.append(name+"不同")
        for name in ("stage2_mode", "inference_f1_target_mask", "effective_f1_target_mask"):
            if row["old_"+name] != row["new_"+name]:
                notes.append(name+"不同")
    for name in METRICS:
        a, b = row["old_"+name], row["new_"+name]
        row[name+"_delta"] = b-a if a is not None and b is not None else None
        # 百分比仅用于越小越好的目标和耗时；旧值为零时只展示绝对差值。
        if name in ("f1", "f2", "elapsed_seconds"):
            row[name+"_improvement_pct"] = (a-b)/abs(a)*100 if a and b is not None else None
    row["comparison_notes"] = "；".join(notes)
    return row


def report_text(old_directory, new_directory, rows, old_configs, new_configs):
    """先汇总共同案例，再展示明细；目标均值只使用两边都成功的固定子集。"""
    lines = ["# 两轮运行结果对比", "", f"旧结果：`{old_directory}`", "",
             f"新结果：`{new_directory}`", "",
             "每个种子、阶段、案例、方法和预算类别取最后一个评估点。"
             "差值为新值减旧值；F1、F2、耗时越小越好，正改善百分比表示降低。", "",
             "目标改善/退化按现有 F1、F2 字典序判断。失败目标留空；来源中的保留基准和后处理不计作 PPO 自身成功。", ""]
    groups = defaultdict(list)
    for row in rows:
        if row["old_complete"] is not None and row["new_complete"] is not None:
            groups[(row["stage"], row["method"], row["budget_class"])].append(row)
    lines += ["| 阶段 / 方法 / 预算 | 共同案例×种子数 | 旧完整数 | 新完整数 | 旧有效轨迹数 | 新有效轨迹数 | 双成功数 | 双成功平均 F1 差值 | 双成功平均 F2 差值 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, values in sorted(groups.items()):
        both = [r for r in values if r["old_complete"] and r["new_complete"]]
        means = [sum(r[name+"_delta"] for r in both)/len(both) if both else None for name in ("f1", "f2")]
        trials = []
        for prefix in ("old", "new"):
            valid = sum(number(r[prefix+"_valid_trials"]) or 0 for r in values)
            total = sum(number(r[prefix+"_trials"]) or 0 for r in values)
            trials.append(f"{valid}/{total}" if total else "—")
        lines.append(f"| {' / '.join(key)} | {len(values)} | {sum(r['old_complete'] for r in values)} | "
                     f"{sum(r['new_complete'] for r in values)} | {trials[0]} | {trials[1]} | {len(both)} | "
                     f"{format_number(means[0])} | {format_number(means[1])} |")
    added = sum(r["change"] == "新增" for r in rows)
    missing = sum(r["change"] == "缺失" for r in rows)
    differing = sum(bool(r["comparison_notes"]) for r in rows)
    lines += ["", f"新增评估项 {added}，缺失评估项 {missing}，评估口径字段不同的配对项 {differing}。"]
    old_signatures = {k: v for c in old_configs for k, v in c.get("input_signatures", {}).items()}
    new_signatures = {k: v for c in new_configs for k, v in c.get("input_signatures", {}).items()}
    if old_signatures and new_signatures:
        lines.append("输入实例内容一致。" if old_signatures == new_signatures else "两轮输入实例集合或内容有差异。")
    else:
        lines.append("结果目录缺少完整输入签名，未核对实例内容。")
    old_training = [dict(experiment=c.get("experiment"), ppo=c.get("ppo")) for c in old_configs]
    new_training = [dict(experiment=c.get("experiment"), ppo=c.get("ppo")) for c in new_configs]
    if old_training != new_training:
        lines.append("两轮记录的训练或实验配置不同，可查看各自 run_config.json。")
    lines += ["", "详细口径差异见 CSV 的 comparison_notes。数值差异用于描述两轮结果；"
              "随机种子、F1 上限或预算不同的项目，应结合配置解读。", "",
              "完整数表示该方法交付了完整结果；有效轨迹数来自 valid_trials/trials。"
              "组合方法的轨迹数仍是其输入策略的尝试，后处理没有独立采样轨迹。", "",
              "| 阶段 / 案例 / 种子 | 方法 | 变化 | 旧 F1 → 新 F1 | 旧 F2 → 新 F2 | 旧结束原因 → 新结束原因 |",
              "|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['stage']} / {row['instance_id']} / {row['seed']} | {row['method']} | {row['change']} | "
                     f"{format_number(row['old_f1'])} → {format_number(row['new_f1'])} | "
                     f"{format_number(row['old_f2'])} → {format_number(row['new_f2'])} | "
                     f"{row['old_trial_status_counts'] or row['old_episode_status']} → "
                     f"{row['new_trial_status_counts'] or row['new_episode_status']} |")
    return "\n".join(lines)+"\n"


def compare_result_directories(old_directory, new_directory, output_directory=None):
    """一次比较两份已有结果，默认写入新结果下 comparison，只生成报告与差异表。"""
    old_root, old, old_configs = read_latest_results(old_directory)
    new_root, new, new_configs = read_latest_results(new_directory)
    rows = [compare_pair(key, old.get(key), new.get(key)) for key in sorted(set(old) | set(new))]
    output = Path(output_directory) if output_directory else new_root / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "differences.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "report.md").write_text(report_text(old_root, new_root, rows, old_configs, new_configs), encoding="utf-8")
    return output


# 在 PyCharm 中直接运行本文件；每次只需修改下面两份结果目录。
PROJECT_DIR = Path(__file__).resolve().parents[2]
OLD_DIRECTORY = PROJECT_DIR / "save/b_fjsp_experiments/20261225_095529_007429"
NEW_DIRECTORY = PROJECT_DIR / "save/b_fjsp_experiments/20261225_111920_013750"


def main():
    """只做已有结果比较，当前运行尚未完成时明确提示，不启动任何训练。"""
    output = compare_result_directories(OLD_DIRECTORY, NEW_DIRECTORY)
    print(f"结果对比完成，中文报告 {output / 'report.md'}")
    print(f"精确差异明细 {output / 'differences.csv'}")


if __name__ == "__main__":
    main()
