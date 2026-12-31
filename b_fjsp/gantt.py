"""复现已训练模型的最终排程，独立验收后导出交互甘特图、静态图和任务明细。"""
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo
import csv
import json
from html import escape

from .learning.baselines import (FINAL_SELECTION_PROTOCOL, benchmark_trials, select_final_schedule,
                                summarize_trials)
from .learning.checkpoint import instance_signature, task_from_dict, task_to_dict
from .learning.trainer import BusinessPPOTrainer
from .schedule_validator import validate_schedule

PROCESS_NAMES = {"Z0548": "球磨", "Z0549": "喷雾", "Z0551": "压制", "Z0588": "干袋成型",
                 "Z0706": "拌胶", "Z0553": "挤压", "Z0557": "烧结"}
MACHINE_ORDER = {"ball_mill": 0, "spray_dryer": 1, "press": 2, "dry_bag": 3,
                 "rubber_mixer": 4, "extruder": 5, "sintering_furnace": 6}
PHASE_NAMES = {"pretreatment": "换洗前处理", "setup": "固有前置", "production": "生产",
               "detection": "球磨检测", "transport": "占机转运"}
PHASE_COLORS = {"pretreatment": "#de6654", "setup": "#dbab52", "production": "#16877d",
                "detection": "#648ec2", "transport": "#9275b6"}


def json_value(value):
    """递归转换 Decimal，前端时间使用数值，业务指标另保留精确文本。"""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


def timestamp(instance, minute):
    """由业务起点换算绝对时间，CSV 同时保留相对分钟。"""
    start = datetime.fromisoformat(instance.config.schedule_start)
    return (start + timedelta(minutes=float(minute))).astimezone(
        ZoneInfo(instance.config.timezone)).isoformat(timespec="seconds")


def check_recorded_metrics(directory, instance_id, stage, update, values, provenance=None):
    """核对复现结果与同轮 final_combined 指标，防止把其他模型结果冒充最后一轮。"""
    path = Path(directory) / "evaluations.csv"
    if not path.exists():
        return False
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["instance_id"] == instance_id and r["stage"] == stage
                and int(r["update"]) == update and r["method"] == "final_combined"]
    if len(rows) != 1:
        raise ValueError(f"没有唯一的同轮评估记录 {instance_id}/{stage}/{update}")
    row = rows[0]
    if row["complete"] != "True":
        raise ValueError("原评估记录未完整交付，不能绘制成完整排程")
    for key in ("f1", "f2"):
        if abs(values[key] - Decimal(row[key])) > Decimal("0.00000001"):
            raise ValueError(f"复现指标与评估表不符 {instance_id}/{key}")
    if provenance is not None:
        for key in ("source", "parent_source", "selected_candidate_id", "selected_trial", "selection_protocol"):
            expected = "" if provenance.get(key) is None else str(provenance[key])
            if row.get(key, "") != expected:
                raise ValueError(f"最终排程来源与评估表不符 {instance_id}/{key}")
    return True


def source_label(source, trial=None, parent_source=None):
    """区分模型原始结果与烧结重排结果，重排继续展示原始父来源。"""
    if source == "ready_sinter":
        return "烧结重排 · " + source_label(parent_source, trial)
    if source in ("policy_sample", "ppo_sample"):
        return "PPO 采样" + (f" · 第 {trial+1} 条" if trial is not None else "")
    return {"ppo_greedy": "PPO 贪心", "retained_baseline": "保留基准"}.get(source, str(source))


def unified_delivery(seed_dir, instance, trainer, config, checkpoint_name):
    """最后一轮读取已保存的准确交付；导出其他模型时使用同一四类选优协议。"""
    path = seed_dir / "final_schedules" / trainer.stage / f"{instance.config.instance_id}.json"
    if checkpoint_name == f"{trainer.stage}_latest.pt":
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved["instance_id"] != instance.config.instance_id or saved["stage"] != trainer.stage or
                saved["update"] != trainer.updater.update_count or
                saved["selection_protocol"] != FINAL_SELECTION_PROTOCOL):
            raise ValueError("保存的最终排程与指定模型轮次或选优协议不符")
        tasks = tuple(task_from_dict(task) for task in saved["tasks"])
        report = validate_schedule(instance, tasks)
        if not report.valid or not report.complete:
            raise ValueError("保存的最终排程未通过独立验收")
        for name in ("f1", "f2"):
            if abs(report.recomputed_metrics[name]-Decimal(saved["metrics"][name])) > Decimal("1e-8"):
                raise ValueError("保存排程的指标与任务重算不一致")
        return tasks, saved
    trajectories = []
    for method, attempts in (("ppo_greedy", 1), ("ppo_sample", config["search_attempts"])):
        schedules = []
        rows = benchmark_trials(instance, trainer.reward_configs[instance.config.instance_id],
                                trainer.candidate_config, trainer.episode_config, method,
                                attempts=attempts, seed=config["evaluation_seed"], policy=trainer.policy,
                                inference_config=getattr(trainer, "inference_config", None),
                                on_schedule=lambda tasks, report: schedules.append(tasks))
        trajectories.extend(zip(rows, schedules))
    selection = select_final_schedule(instance, trainer.baselines[instance.config.instance_id], trajectories,
                                      trainer.reward_configs[instance.config.instance_id])
    return selection.winner.tasks, dict(**selection.winner.provenance(), trial_count=selection.trajectory_count,
                                       valid_trials=selection.valid_trajectories,
                                       postprocess_attempts=selection.postprocess_attempts,
                                       postprocess_valid=len(selection.postprocessed))


def case_payload(instance, tasks, report, *, source, trial, trial_count, valid_trials, recorded):
    """构造前端数据，保留阶段和成员归属，跨班停机由工作窗口交集呈现。"""
    values = report.recomputed_metrics
    ordered = sorted(tasks, key=lambda t: (MACHINE_ORDER[instance.machines_by_id[t.machine_id].machine_type],
                                           t.machine_id, t.occupation_start_min))
    machines = []
    for mid, machine in sorted(instance.machines_by_id.items(),
                               key=lambda pair: (MACHINE_ORDER[pair[1].machine_type], pair[0])):
        initial = instance.machine_initial_states_by_id[mid]
        machines.append(dict(id=mid, name=machine.machine_name, kind=machine.machine_type,
                             available_min=initial.available_min,
                             windows=[[w.start_min, w.end_min] for w in instance.calendars_by_machine[mid]]))
    jobs = [dict(id=job.job_id, material_code=job.material_code, product_name=job.product_name,
                 operations=[op.operation_id for op in instance.operations_by_job[job.job_id]])
            for job in instance.jobs_by_id.values()]
    rows = []
    for task in ordered:
        row = task_to_dict(task)
        row.update(operation_name=PROCESS_NAMES[task.operation_code])
        # 对前端使用数值时间；精确任务 JSON 还会在单独文件中保存字符串。
        for key in ("occupation_start_min", "production_end_min", "release_min"):
            row[key] = float(row[key])
        for phase in row["phases"]:
            for key in ("start_min", "end_min", "work_min"):
                phase[key] = float(phase[key])
        for member in row["members"]:
            member["job_id"] = instance.operations_by_id[member["operation_id"]].job_id
            member["qty_kg"] = float(member["qty_kg"])
            member["flow_ready_min"] = float(member["flow_ready_min"])
        rows.append(row)
    completion = {jid: {key: str(value) for key, value in metrics.items()}
                  for jid, metrics in values["job_completion"].items()}
    initial_operations = [dict(operation_id=opid, job_id=instance.operations_by_id[opid].job_id,
                               status=state.status, machine_id=state.machine_id,
                               production_end_min=state.production_end_min, flow_ready_min=state.flow_ready_min)
                          for opid, state in instance.operation_initial_states_by_id.items()]
    end = max([1, *[t.release_min for t in tasks], *[m.flow_ready_min for t in tasks for m in t.members],
               *[s.available_min for s in instance.machine_initial_states_by_id.values()]])
    return json_value(dict(
        id=instance.config.instance_id, name=instance.config.name, timezone=instance.config.timezone,
        schedule_start=instance.config.schedule_start, source=source, selected_trial=trial,
        trial_count=trial_count, valid_trials=valid_trials, recorded_metrics_match=recorded,
        f1=str(values["f1"]), f2=str(values["f2"]), wash_count=values["wash_count"],
        change_count=values["change_count"], wash_events=values["wash_events"],
        last_production_end=max((t.production_end_min for t in tasks), default=0),
        span=float(end), machines=machines, jobs=jobs, tasks=rows, job_completion=completion,
        initial_operations=initial_operations))


def export_csv(instance, tasks, directory):
    """分别导出任务阶段和成员明细，完整保留本轮生产、释放及流转边界。"""
    directory = Path(directory)
    task_columns = ["task_id", "machine_id", "operation", "occupation_start_min", "production_end_min",
                    "release_min", "occupation_start_time", "production_end_time", "release_time"]
    for kind in PHASE_NAMES:
        task_columns.extend((kind + "_start_min", kind + "_end_min", kind + "_work_min"))
    with (directory / "tasks.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=task_columns)
        writer.writeheader()
        for task in tasks:
            row = dict(task_id=task.task_id, machine_id=task.machine_id,
                       operation=PROCESS_NAMES[task.operation_code],
                       occupation_start_min=task.occupation_start_min, production_end_min=task.production_end_min,
                       release_min=task.release_min, occupation_start_time=timestamp(instance, task.occupation_start_min),
                       production_end_time=timestamp(instance, task.production_end_min),
                       release_time=timestamp(instance, task.release_min))
            for phase in task.phases:
                row.update({phase.kind+"_start_min": phase.start_min, phase.kind+"_end_min": phase.end_min,
                            phase.kind+"_work_min": phase.work_min})
            writer.writerow(row)
    with (directory / "members.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "task_id", "operation_id", "job_id", "qty_kg", "flow_ready_min", "flow_ready_time"))
        writer.writeheader()
        for task in tasks:
            for member in task.members:
                writer.writerow(dict(task_id=task.task_id, operation_id=member.operation_id,
                                     job_id=instance.operations_by_id[member.operation_id].job_id,
                                     qty_kg=member.qty_kg, flow_ready_min=member.flow_ready_min,
                                     flow_ready_time=timestamp(instance, member.flow_ready_min)))


def render_static(case, path):
    """静态图按阶段着色，停班阴影和期初不可用单独显示，便于导出分享。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib import font_manager
    from matplotlib.patches import Patch, Rectangle
    try:
        font = font_manager.FontProperties(fname=font_manager.findfont("Arial Unicode MS", fallback_to_default=False))
    except ValueError:
        font = font_manager.FontProperties()
    machines = case["machines"]
    figure = Figure(figsize=(17, max(5, len(machines) * .58 + 2)), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    end = case["span"] * 1.025
    positions = {m["id"]: i for i, m in enumerate(machines)}
    for machine in machines:
        y = positions[machine["id"]]
        cursor = 0
        for left, right in machine["windows"]:
            if cursor < min(left, end):
                axis.broken_barh([(cursor, min(left, end)-cursor)], (y-.43, .86), facecolors="#e5e9ed")
            cursor = max(cursor, right)
        if cursor < end:
            axis.broken_barh([(cursor, end-cursor)], (y-.43, .86), facecolors="#e5e9ed")
        if machine["available_min"] > 0:
            axis.broken_barh([(0, machine["available_min"])], (y-.29, .58),
                            facecolors="#aeb9c5", edgecolors="#6d7d8b", hatch="///")
    for task in case["tasks"]:
        y = positions[task["machine_id"]]
        axis.add_patch(Rectangle((task["occupation_start_min"], y-.3),
                                 task["release_min"]-task["occupation_start_min"], .6,
                                 facecolor="#f4f6f8", edgecolor="#617385", linewidth=.8))
        windows = next(m["windows"] for m in machines if m["id"] == task["machine_id"])
        for phase in task["phases"]:
            for left, right in windows:
                start, finish = max(left, phase["start_min"]), min(right, phase["end_min"])
                if finish > start:
                    axis.broken_barh([(start, finish-start)], (y-.28, .56),
                                    facecolors=PHASE_COLORS[phase["kind"]])
        label = "/".join(dict.fromkeys(m["job_id"] for m in task["members"]))
        if task["release_min"]-task["occupation_start_min"] > end * .025:
            axis.text((task["occupation_start_min"]+task["release_min"])/2, y, label,
                      ha="center", va="center", fontsize=7, color="#172c3a")
    axis.set_yticks(range(len(machines)), [m["id"] for m in machines])
    axis.invert_yaxis()
    axis.set_xlim(0, end)
    axis.set_xlabel("Minutes from schedule start")
    source = case.get("source_label", source_label(case["source"], case["selected_trial"], case.get("parent_source")))
    axis.set_title(f"{case['id']} | {source} | F1={case['f1']} | F2={float(case['f2']):.2f}", fontproperties=font)
    axis.grid(axis="x", alpha=.18)
    handles = [Patch(color=PHASE_COLORS[key], label=label) for key, label in PHASE_NAMES.items()]
    handles += [Patch(color="#e5e9ed", label="停班（任务继续占机）"),
                Patch(facecolor="#aeb9c5", hatch="///", label="期初不可用")]
    axis.legend(handles=handles, prop=font, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    figure.clear()


def render_html(data, path):
    """内嵌数据生成离线页面，并转义脚本边界中的业务文本。"""
    template = Path(__file__).with_name("gantt_view.html").read_text(encoding="utf-8")
    # JSON 脚本内转义尖括号，避免业务名称被解释成可执行 HTML。
    encoded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    Path(path).write_text(template.replace("__GANTT_DATA__", encoded), encoding="utf-8")


def export_gantt(run_directory, instances, *, checkpoint_name="stage2_latest.pt", output_directory=None,
                 trainer=None):
    """新实验读取精确交付，旧实验兼容历史重放，逐例验收并核对同轮指标和来源。"""
    run = Path(run_directory)
    instances = tuple(instances)
    if not instances:
        raise ValueError("至少需要一个实例生成甘特图")
    # 实例 ID 用作输出子目录，禁止路径分隔符和目录跳转。
    ids = [instance.config.instance_id for instance in instances]
    if len(ids) != len(set(ids)) or any(
            value in ("", ".", "..") or "/" in value or "\\" in value for value in ids):
        raise ValueError("实例 ID 必须唯一且可作为单个子目录名")
    seed_dir = run / "seed_0" if (run / "seed_0").is_dir() else run
    manifest = json.loads((seed_dir / "run_config.json").read_text(encoding="utf-8"))
    config = manifest["experiment"]
    if trainer is None:
        trainer = BusinessPPOTrainer.from_checkpoint(seed_dir / checkpoint_name, instances)
    else:
        # 复用已加载模型可补评估历史运行，不必复制模型文件或重新训练。
        for instance in instances:
            previous = trainer.instances.get(instance.config.instance_id)
            if previous is None or instance_signature(previous) != instance_signature(instance):
                raise ValueError("复用的训练会话与甘特图输入实例不一致")
    trainer.policy.eval()
    output = Path(output_directory) if output_directory else run / "gantt" / Path(checkpoint_name).stem
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    unified = manifest.get("final_selection_protocol") == FINAL_SELECTION_PROTOCOL
    for instance in instances:
        provenance = {}
        if unified:
            selected, provenance = unified_delivery(seed_dir, instance, trainer, config, checkpoint_name)
            source, trial = provenance["source"], provenance["selected_trial"]
            trial_count, valid_trials = provenance["trial_count"], provenance["valid_trials"]
        else:
            # 历史实验按当时的采样加基准协议重放，维持原日志的可追溯性。
            selected, source, trial, trial_count, valid_trials = legacy_delivery(instance, trainer, config)
        report = validate_schedule(instance, selected)
        cap = trainer.reward_configs[instance.config.instance_id].baseline if unified else None
        if cap is not None and report.valid and report.recomputed_metrics["f1"] > cap.f1_limit + trainer.reward_configs[instance.config.instance_id].f1_tolerance:
            raise ValueError("最终甘特图排程超过阶段二上限")
        if not report.valid or not report.complete:
            raise ValueError(f"最终甘特图排程未通过独立验收 {instance.config.instance_id}")
        recorded = check_recorded_metrics(seed_dir, instance.config.instance_id, trainer.stage,
                                          trainer.updater.update_count, report.recomputed_metrics,
                                          provenance if unified else None)
        if unified and not recorded:
            raise ValueError("统一选优排程缺少同轮评估记录")
        case = case_payload(instance, selected, report, source=source, trial=trial,
                            trial_count=trial_count, valid_trials=valid_trials, recorded=recorded)
        fields = ("parent_source", "selected_candidate_id", "selected_trial_seed", "selection_protocol",
                  "postprocess_attempts", "postprocess_valid", "baseline_origin")
        case.update({name: provenance[name] for name in fields if name in provenance})
        case["source_label"] = source_label(source, trial, provenance.get("parent_source"))
        if provenance.get("baseline_origin", "").startswith("heldout_rule:"):
            rule = provenance["baseline_origin"].split(":", 1)[1]
            if source == "retained_baseline":
                case["source_label"] = "新实例规则基准 · "+rule
            elif source == "ready_sinter" and provenance.get("parent_source") == "retained_baseline":
                case["source_label"] = "烧结重排 · 新实例规则基准 · "+rule
        directory = output / instance.config.instance_id
        directory.mkdir(parents=True, exist_ok=True)
        export_csv(instance, selected, directory)
        (directory / "schedule.json").write_text(json.dumps(
            dict(instance_id=instance.config.instance_id, source=source, selected_trial=trial,
                 **{name: provenance[name] for name in fields if name in provenance},
                 checkpoint=checkpoint_name, update=trainer.updater.update_count,
                 tasks=[task_to_dict(t) for t in selected]), ensure_ascii=False, indent=2), encoding="utf-8")
        render_static(case, directory / "gantt.png")
        cases.append(case)
    data = dict(checkpoint=checkpoint_name, update=trainer.updater.update_count, stage=trainer.stage,
                run=run.parent.name if run.name.startswith("seed_") else run.name,
                seed=manifest.get("seed", seed_dir.name),
                evaluation_seed=config["evaluation_seed"], cases=cases,
                phase_names=PHASE_NAMES, phase_colors=PHASE_COLORS)
    (output / "gantt_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    render_html(data, output / "index.html")
    return output


def legacy_delivery(instance, trainer, config):
    """仅为旧实验保留历史最终组合的重放口径。"""
    schedules = []
    rows = benchmark_trials(
        instance, trainer.reward_configs[instance.config.instance_id], trainer.candidate_config,
        trainer.episode_config, "ppo_sample", attempts=config["search_attempts"],
        seed=config["evaluation_seed"], policy=trainer.policy,
        inference_config=getattr(trainer, "inference_config", None),
        on_schedule=lambda tasks, report: schedules.append(tasks))
    summary = summarize_trials(rows)
    baseline = trainer.baselines[instance.config.instance_id]
    selected, trial, source = baseline.tasks, None, "retained_baseline"
    if summary["complete"] and (summary["f1"], summary["f2"]) <= baseline.key:
        trial = min((i for i, row in enumerate(rows) if row["complete"]),
                    key=lambda i: (rows[i]["f1"], rows[i]["f2"]))
        selected, source = schedules[trial], "policy_sample"
    return selected, source, trial, len(rows), summary["valid_trials"]


def export_experiment_gantts(run_directory, instances):
    """训练结束后导出全部种子的最后一轮甘特图，统一提供 gantt/index.html。"""
    run = Path(run_directory)
    instances = tuple(instances)
    folders = sorted(path.parent for path in run.glob("seed_*/run_config.json"))
    if not folders and (run / "run_config.json").is_file():
        folders = [run]
    if not folders:
        raise ValueError(f"未找到已完成的实验目录 {run}")
    output = run / "gantt"
    links = []
    for folder in folders:
        # 使用 latest 与同轮日志核对，避免最后排程与选中最佳模型的轮次混淆。
        target = output if len(folders) == 1 else output / folder.name
        export_gantt(folder, instances, checkpoint_name="stage2_latest.pt", output_directory=target)
        links.append((folder.name, f"{folder.name}/index.html"))
    if len(folders) > 1:
        # 多种子只增加一个轻量导航页，各种子的设备甘特图仍各自完整展示。
        items = "".join(f'<li><a href="{escape(href, quote=True)}">{escape(name)} 排程甘特图</a></li>'
                        for name, href in links)
        page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                '<title>排程甘特图</title><body style="font-family:sans-serif;padding:30px">'
                '<h1>最终排程甘特图</h1><p>选择种子查看最后一轮的排程及独立验收指标。</p>'
                f'<ul>{items}</ul></body></html>')
        (output / "index.html").write_text(page, encoding="utf-8")
    return output
