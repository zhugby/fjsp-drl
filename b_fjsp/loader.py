"""读取 JSON 并构造经过校验的业务实例。"""
import json
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

from . import models as m
from .validation import Validator


def _pairs(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError(f"JSON 对象键重复 {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"JSON 不允许非有限数值 {value}")


def _read(path):
    report = m.ValidationReport()
    try:
        content = Path(path).read_text(encoding="utf-8")
        data = json.loads(content,
                          parse_int=Decimal, parse_float=Decimal,
                          object_pairs_hook=_pairs, parse_constant=_constant)
    except (OSError, UnicodeError, ValueError, RecursionError) as error:
        report.issues.append(m.ValidationIssue("error", "READ_ERROR", str(error)))
        return None, report
    # 序号必须来自 JSON 整数词法，1.0 不作为整数序号接受。
    # 另读取整数 token 的类型，数量仍保留 Decimal 精度。
    typed = json.loads(content,
                       parse_float=Decimal, object_pairs_hook=_pairs, parse_constant=_constant)
    if isinstance(data, dict) and isinstance(data.get("operations"), list):
        for row, original in zip(data["operations"], typed["operations"]):
            if isinstance(row, dict) and isinstance(original, dict) and type(original.get("seq_no")) is int:
                row["seq_no"] = original["seq_no"]
    Validator(data, report).run()
    return data, report


def check_instance(path):
    """返回全部可检查的输入诊断。"""
    return _read(path)[1]


def _freeze(mapping):
    return MappingProxyType(dict(mapping))


def load_instance(path):
    """失败抛出 InstanceValidationError，成功返回只读 BusinessInstance。"""
    data, report = _read(path)
    if not report.valid:
        raise m.InstanceValidationError(report)
    config = data["instance_config"][0].copy()
    config["rules"] = m.BusinessRules(**config["rules"])
    config["objective"] = m.ObjectiveConfig(**config["objective"])
    config = m.InstanceConfig(**config)
    step = config.weight_step_kg
    table_types = {
        "jobs": m.Job, "operations": m.Operation, "machines": m.Machine,
        "operation_machine_options": m.OperationMachineOption,
        "machine_calendars": m.CalendarWindow,
        "machine_initial_states": m.MachineInitialState,
        "operation_initial_states": m.OperationInitialState,
    }
    tables = {}
    sources = {}
    for name, cls in table_types.items():
        records = []
        locations = {}
        for index, source in enumerate(data[name]):
            row = source.copy()
            if name == "operations":
                row["required_qty_units"] = int(row["required_qty_kg"] / step)
            if name == "machines" and "batch_capacity_kg" in row:
                row["batch_capacity_units"] = int(row["batch_capacity_kg"] / step)
            records.append(cls(**row))
            if name == "operation_machine_options":
                key = (row["operation_id"], row["machine_id"])
            elif name == "machine_calendars":
                key = (row["machine_id"], row["start_min"], row["end_min"])
            else:
                key = next(row[k] for k in ("operation_id", "job_id", "machine_id") if k in row)
            locations[key] = index
        tables[name] = records
        sources[name] = _freeze(locations)
    sources["instance_config"] = _freeze({config.instance_id: 0})
    jobs = {r.job_id:r for r in tables["jobs"]}
    ops = {r.operation_id:r for r in tables["operations"]}
    machines = {r.machine_id:r for r in tables["machines"]}
    initial = {r.operation_id:r for r in tables["operation_initial_states"]}
    by_job = {jid: tuple(sorted((o for o in ops.values() if o.job_id == jid), key=lambda o:o.seq_no))
              for jid in jobs}
    pred, succ = {}, {}
    for route in by_job.values():
        for left,right in zip(route,route[1:]):
            pred[right.operation_id] = left.operation_id
            succ[left.operation_id] = right.operation_id
    return m.BusinessInstance(
        config, _freeze(jobs), _freeze(ops), _freeze(machines),
        _freeze({op:tuple(r for r in tables["operation_machine_options"] if r.operation_id == op) for op in ops}),
        _freeze({(r.operation_id,r.machine_id):r for r in tables["operation_machine_options"]}),
        _freeze({mid:tuple(sorted((r for r in tables["machine_calendars"] if r.machine_id == mid),
                                  key=lambda r:r.start_min)) for mid in machines}),
        _freeze({r.machine_id:r for r in tables["machine_initial_states"]}), _freeze(initial),
        _freeze(by_job), _freeze(pred), _freeze(succ),
        tuple(op for op in ops if op not in initial), _freeze(sources),
        tuple(i for i in report.issues if i.severity == "warning"))
