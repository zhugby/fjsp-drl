"""分阶段输入校验。通过本模块只保证输入自洽，排程可行性由后续解码判断。"""
from datetime import datetime
from decimal import Decimal, ROUND_CEILING
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .models import ValidationIssue

ROUTES = {
    "press": ("Z0548", "Z0549", "Z0551", "Z0557"),
    "dry_bag": ("Z0548", "Z0549", "Z0588", "Z0557"),
    "extrusion": ("Z0548", "Z0549", "Z0706", "Z0553", "Z0557"),
}
MACHINE_TYPES = dict(zip(
    ("Z0548", "Z0549", "Z0551", "Z0588", "Z0706", "Z0553", "Z0557"),
    ("ball_mill", "spray_dryer", "press", "dry_bag", "rubber_mixer", "extruder", "sintering_furnace")))
# 字段规格为 (类型, 必填)。数字统一使用 Decimal，序号使用严格整数。
def specs(required, optional=""):
    """将紧凑字段声明展开为类型与必填性规格，供基础结构校验使用。"""
    result = {}
    for entries, mandatory in ((required, True), (optional, False)):
        for entry in entries.split():
            name, kind = entry.split(":")
            result[name] = (kind, mandatory)
    return result

# s/n/i/b/o 分别表示字符串、Decimal、整数、布尔和对象；? 允许显式 null。
SCHEMAS = {
    "instance_config": specs("instance_id:s name:s schedule_start:s timezone:s horizon_min:n weight_step_kg:n rule_version:s rules:o objective:o"),
    "jobs": specs("job_id:s route_code:s material_code:s product_name:s material_type:s particle_grade:s"),
    "operations": specs("operation_id:s job_id:s seq_no:i operation_code:s required_qty_kg:n material_ready_min:n"),
    "machines": specs("machine_id:s machine_name:s machine_type:s", "batch_capacity_kg:n"),
    "operation_machine_options": specs("operation_id:s machine_id:s intrinsic_setup_min:n processing_mode:s post_process_min:n post_process_clock:s",
                                       "fixed_processing_min:n rate_kg_per_hour:n"),
    "machine_calendars": specs("machine_id:s start_min:n end_min:n"),
    "machine_initial_states": specs("machine_id:s available_min:n",
        "last_material_code:s? last_material_type:s? last_particle_grade:s? qty_since_wash_kg:n last_wash_end_min:n? is_clean_start:b"),
    "operation_initial_states": specs("operation_id:s status:s flow_ready_min:n", "machine_id:s production_end_min:n"),
}
RULES = specs("ball_detection_min:n ball_detection_clock:s spray_first_start_enabled:b spray_first_start_min:n spray_change_min:n spray_wash_min:n spray_wash_threshold_kg:n spray_pretreatment_waits_for_material:b mixing_transport_step_kg:n mixing_transport_step_min:n mixing_transport_base_min:n")
OBJECTIVE = specs("alpha:n beta:n k1:n k2:n")


class Validator:
    """按结构、数值、引用和业务关系分阶段收集输入问题。"""
    def __init__(self, data, report):
        """持有原始输入和调用方报告，行号始终对应原始数组。"""
        self.data = data
        self.report = report

    def issue(self, code, message, table=None, row=None, field=None, severity="error"):
        """记录带中文说明的诊断，并附上可识别的工单、工序和设备 ID。"""
        ids = {}
        if table and row is not None and isinstance(self.data.get(table), list):
            record = self.data[table][row]
            if isinstance(record, dict):
                ids = {k: record[k] for k in ("job_id", "operation_id", "machine_id")
                       if isinstance(record.get(k), str)}
        self.report.issues.append(ValidationIssue(severity, code, message, table, row, field, ids))

    def fields(self, record, schema, table, index, prefix=""):
        """检查一行字段，prefix 用于定位 rules、objective 等嵌套字段。"""
        if not isinstance(record, dict):
            self.issue("INVALID_TYPE", "记录必须是对象", table, index, prefix or None)
            return
        for key in record.keys() - schema.keys():
            self.issue("UNKNOWN_FIELD", "不支持的字段", table, index, prefix + key)
        for key, (kind, required) in schema.items():
            path = prefix + key
            if key not in record:
                if required:
                    self.issue("MISSING_FIELD", "缺少必填字段", table, index, path)
                continue
            value = record[key]
            if value is None and kind.endswith("?"):
                continue
            valid = {
                "s": lambda: isinstance(value, str) and bool(value.strip()),
                "n": lambda: isinstance(value, Decimal) and value.is_finite(),
                "i": lambda: type(value) is int,
                "b": lambda: type(value) is bool,
                "o": lambda: isinstance(value, dict),
            }[kind.rstrip("?")]()
            if not valid:
                self.issue("INVALID_TYPE", "字段类型或取值无效", table, index, path)

    def run(self):
        """先检查表和字段结构，结构通过后再检查数值及跨表业务约束。"""
        if not isinstance(self.data, dict):
            self.issue("INVALID_ROOT", "顶层必须是对象")
            return
        for name in self.data.keys() - SCHEMAS.keys():
            self.issue("UNKNOWN_TABLE", "不支持的输入表", name)
        for table, schema in SCHEMAS.items():
            rows = self.data.get(table)
            if not isinstance(rows, list):
                self.issue("INVALID_TABLE", "缺少表或表不是数组", table)
                continue
            if table in ("instance_config", "jobs", "operations", "machines") and not rows:
                self.issue("EMPTY_TABLE", "此表不能为空", table)
            if table == "instance_config" and len(rows) != 1:
                self.issue("CONFIG_COUNT", "配置表必须恰有一行", table)
            for index, row in enumerate(rows):
                self.fields(row, schema, table, index)
                if table == "instance_config" and isinstance(row, dict):
                    for name, nested in (("rules", RULES), ("objective", OBJECTIVE)):
                        if isinstance(row.get(name), dict):
                            self.fields(row[name], nested, table, index, name + ".")
        # 结构错误尚未修复时，跳过依赖字段完整性的后续检查，避免连锁异常。
        if not self.report.valid:
            return
        self.semantic()

    def semantic(self):
        """检查参数范围、日期、唯一键及外键，避免后续索引覆盖或悬空。"""
        d = self.data
        cfg = d["instance_config"][0]
        # JSON 中所有数值先按 Decimal 读取，序号已单独转换为 int。
        positive = {"horizon_min", "weight_step_kg", "required_qty_kg", "batch_capacity_kg",
                    "fixed_processing_min", "rate_kg_per_hour"}
        for table, rows in d.items():
            for i, row in enumerate(rows):
                for key, value in row.items():
                    if not isinstance(value, Decimal):
                        continue
                    if key in positive and value <= 0:
                        self.issue("NON_POSITIVE", "字段必须大于零", table, i, key)
                    elif key not in ("flow_ready_min", "production_end_min", "last_wash_end_min") and value < 0:
                        self.issue("NEGATIVE_VALUE", "字段不得为负数", table, i, key)
        for section in ("rules", "objective"):
            for key, value in cfg[section].items():
                if isinstance(value, Decimal) and value < 0:
                    self.issue("NEGATIVE_VALUE", "参数不得为负数", "instance_config", 0, section + "." + key)
        for section, names in (("rules", ("spray_wash_threshold_kg", "mixing_transport_step_kg")),
                               ("objective", ("k1", "k2"))):
            for key in names:
                if cfg[section][key] <= 0:
                    self.issue("NON_POSITIVE", "参数必须大于零", "instance_config", 0, section + "." + key)
        if cfg["objective"]["alpha"] + cfg["objective"]["beta"] <= 0:
            self.issue("INVALID_WEIGHTS", "目标权重至少一个为正", "instance_config", 0, "objective")
        if cfg["rule_version"] != "demo_v1":
            self.issue("UNSUPPORTED_VERSION", "不支持的规则版本", "instance_config", 0, "rule_version")
        if cfg["rules"]["ball_detection_clock"] != "work_calendar":
            self.issue("UNSUPPORTED_CLOCK", "当前仅支持检测按工作日历推进", "instance_config", 0, "rules.ball_detection_clock")
        if cfg["rules"]["spray_first_start_enabled"]:
            self.issue("UNSUPPORTED_RULE", "当前首版仅支持关闭首次开机规则", "instance_config", 0, "rules.spray_first_start_enabled")
        try:
            start = datetime.fromisoformat(cfg["schedule_start"])
            zone = ZoneInfo(cfg["timezone"])
            if start.utcoffset() is None or start.utcoffset() != start.astimezone(zone).utcoffset():
                raise ValueError()
        except (ValueError, ZoneInfoNotFoundError):
            self.issue("INVALID_DATETIME", "日期须带合法时区偏移且与业务时区一致", "instance_config", 0, "schedule_start")
        # 先发现唯一键冲突，再允许关系校验使用索引。
        self.index = {}
        keys = {
            "jobs": ("job_id",), "operations": ("operation_id",), "machines": ("machine_id",),
            "operation_machine_options": ("operation_id", "machine_id"),
            "machine_initial_states": ("machine_id",), "operation_initial_states": ("operation_id",),
        }
        for table, names in keys.items():
            mapping = {}
            for i, row in enumerate(d[table]):
                key = tuple(row[n] for n in names)
                if key in mapping:
                    self.issue("DUPLICATE_KEY", "唯一键重复", table, i, names[0])
                mapping[key] = row
            self.index[table] = mapping
        refs = {"job_id": "jobs", "operation_id": "operations", "machine_id": "machines"}
        for table, rows in d.items():
            for i, row in enumerate(rows):
                for field, target in refs.items():
                    if field in row and table != target and (row[field],) not in self.index[target]:
                        self.issue("UNKNOWN_" + field[:-3].upper(), "引用的对象不存在", table, i, field)
        if not self.report.valid:
            return
        self.relationships()

    def relationships(self):
        """检查路线、数量刻度、产能、日历和初始状态的相互一致性。"""
        d, idx = self.data, self.index
        cfg = d["instance_config"][0]
        horizon, step = cfg["horizon_min"], cfg["weight_step_kg"]
        jobs = {k[0]: v for k,v in idx["jobs"].items()}
        ops = {k[0]: v for k,v in idx["operations"].items()}
        machines = {k[0]: v for k,v in idx["machines"].items()}
        initial = {k[0]: v for k,v in idx["operation_initial_states"].items()}
        states = {k[0]: v for k,v in idx["machine_initial_states"].items()}

        def enum(row, key, allowed, table, i):
            """检查枚举取值，并把错误定位到对应表行字段。"""
            if row[key] not in allowed:
                self.issue("INVALID_ENUM", "不支持的字段取值", table, i, key)

        for i, row in enumerate(d["jobs"]):
            enum(row, "route_code", ROUTES, "jobs", i)
            enum(row, "particle_grade", ("coarse", "fine"), "jobs", i)
            route = sorted((o for o in ops.values() if o["job_id"] == row["job_id"]), key=lambda o:o["seq_no"])
            if [o["seq_no"] for o in route] != list(range(1, len(route)+1)) or tuple(o["operation_code"] for o in route) != ROUTES.get(row["route_code"]):
                self.issue("INVALID_ROUTE", "工序顺序或编码与路线不符", "jobs", i, "route_code")
            if len({o["required_qty_kg"] for o in route}) > 1:
                self.issue("INCONSISTENT_QUANTITY", "首版要求同工单各工序需求量一致", "jobs", i)
            # 库存覆盖在前，在制可作为已覆盖前缀末端，之后应全部待排。
            seen_pending = False
            seen_wip = False
            previous_flow = None
            for op in route:
                state = initial.get(op["operation_id"])
                if state is None:
                    seen_pending = True
                    continue
                if seen_pending or seen_wip:
                    self.issue("INVALID_INITIAL_PREFIX", "已覆盖工序须构成前缀，在制后应全部待排", "operation_initial_states",
                               d["operation_initial_states"].index(state), "status")
                seen_wip = state["status"] == "in_progress"
                if previous_flow is not None and state["flow_ready_min"] < previous_flow:
                    self.issue("INITIAL_TIME_CONFLICT", "后续已覆盖工序流转早于前序流转", "operation_initial_states",
                               d["operation_initial_states"].index(state), "flow_ready_min")
                if state["status"] == "in_progress" and previous_flow is not None and state.get("production_end_min", previous_flow) < previous_flow:
                    self.issue("INITIAL_TIME_CONFLICT", "在制结束早于前序流转完成", "operation_initial_states",
                               d["operation_initial_states"].index(state), "production_end_min")
                previous_flow = state["flow_ready_min"]
        for table, field in (("operations","required_qty_kg"), ("machines","batch_capacity_kg")):
            for i,row in enumerate(d[table]):
                if field in row and row[field] % step:
                    self.issue("WEIGHT_PRECISION", "重量无法按最小单位准确表达", table, i, field)
        for i,row in enumerate(d["operations"]):
            if row["material_ready_min"] > horizon:
                self.issue("OUTSIDE_HORIZON", "齐套时间超过日历范围", "operations", i, "material_ready_min")
            if row["operation_id"] not in initial and not any(k[0] == row["operation_id"] for k in idx["operation_machine_options"]):
                self.issue("MISSING_OPTION", "待排工序没有候选设备", "operations", i, "operation_id")
        calendars = {mid: [] for mid in machines}
        for i,row in enumerate(d["machine_calendars"]):
            if not 0 <= row["start_min"] < row["end_min"] <= horizon:
                self.issue("INVALID_WINDOW", "日历窗口须在覆盖范围内且长度为正", "machine_calendars", i)
            calendars[row["machine_id"]].append((row["start_min"], row["end_min"], i))
        # 相邻窗口端点可相接；只有真正的时间重叠才报错。
        for mid, windows in calendars.items():
            windows.sort()
            if not windows:
                self.issue("MISSING_CALENDAR", "设备缺少日历", "machines", d["machines"].index(machines[mid]))
            for left,right in zip(windows,windows[1:]):
                if left[1] > right[0]:
                    self.issue("OVERLAPPING_WINDOWS", "同设备日历窗口重叠", "machine_calendars", right[2])
        for i,row in enumerate(d["machines"]):
            enum(row, "machine_type", MACHINE_TYPES.values(), "machines", i)
            if row["machine_type"] in ("rubber_mixer","sintering_furnace") and "batch_capacity_kg" not in row:
                self.issue("MISSING_CAPACITY", "批处理设备须提供容量", "machines", i, "batch_capacity_kg")
            if row["machine_id"] not in states:
                self.issue("MISSING_INITIAL_STATE", "设备缺少初始状态", "machines", i)
        for i,row in enumerate(d["operation_machine_options"]):
            op, mid = ops[row["operation_id"]], row["machine_id"]
            if machines[mid]["machine_type"] != MACHINE_TYPES.get(op["operation_code"]):
                self.issue("MACHINE_TYPE_MISMATCH", "设备类型与工序不匹配", "operation_machine_options", i, "machine_id")
            enum(row, "processing_mode", ("fixed","rate"), "operation_machine_options", i)
            enum(row, "post_process_clock", ("elapsed",), "operation_machine_options", i)
            required = "fixed_processing_min" if row["processing_mode"] == "fixed" else "rate_kg_per_hour"
            other = "rate_kg_per_hour" if required == "fixed_processing_min" else "fixed_processing_min"
            if required not in row or other in row:
                self.issue("INVALID_PROCESSING_FIELDS", "时长字段须与加工模式匹配且互斥", "operation_machine_options", i, required)
        self.initial_states(ops, machines, states, initial, horizon)
        # 保守必要条件只使用生产和前置，不把未知排序相关换洗作为硬下界。
        if self.report.valid:
            self.capacity_bounds(ops, machines, states, initial, calendars, jobs)

    def initial_states(self, ops, machines, states, initial, horizon):
        """检查在制时间边界、设备占用及喷雾历史的完整性和一致性。"""
        # 当前初始状态只表达一台设备正在执行的一项在制活动。
        used = set()
        for i,row in enumerate(self.data["machine_initial_states"]):
            if row["available_min"] > horizon:
                self.issue("OUTSIDE_HORIZON", "设备可用时间超过日历范围", "machine_initial_states", i, "available_min")
            if machines[row["machine_id"]]["machine_type"] != "spray_dryer":
                continue
            required = ("last_material_code", "last_material_type", "last_particle_grade",
                        "qty_since_wash_kg", "last_wash_end_min", "is_clean_start")
            for key in required:
                if key not in row:
                    self.issue("MISSING_SPRAY_HISTORY", "喷雾设备须明确提供历史字段，可空历史应显式填 null",
                               "machine_initial_states", i, key)
            if row.get("last_particle_grade") not in (None, "coarse", "fine"):
                self.issue("INVALID_ENUM", "历史颗粒度无效", "machine_initial_states", i, "last_particle_grade")
            attributes = [row.get(k) for k in required[:3]]
            if any(v is None for v in attributes) and not all(v is None for v in attributes):
                self.issue("INCOMPLETE_SPRAY_ATTRIBUTES", "喷雾上一单属性须同时已知或同时为空", "machine_initial_states", i)
            if row.get("is_clean_start") and (any(v is not None for v in attributes) or row.get("qty_since_wash_kg", 0) != 0):
                self.issue("INCONSISTENT_CLEAN_STATE", "干净首次开机状态应无上一单属性且累计量为零", "machine_initial_states", i, "is_clean_start")
            wash = row.get("last_wash_end_min")
            if wash is not None and wash > row["available_min"]:
                self.issue("INITIAL_TIME_CONFLICT", "历史洗塔结束晚于设备可用时间", "machine_initial_states", i, "last_wash_end_min")
            if wash is None:
                self.issue("UNKNOWN_WASH_HISTORY", "缺少可信洗塔历史，首次新洗塔无法形成完整历史间隔",
                           "machine_initial_states", i, "last_wash_end_min", "warning")
        for i,row in enumerate(self.data["operation_initial_states"]):
            if row["status"] not in ("inventory_covered","in_progress"):
                self.issue("INVALID_ENUM", "工序初始状态无效", "operation_initial_states", i, "status")
                continue
            if row["flow_ready_min"] > horizon:
                self.issue("OUTSIDE_HORIZON", "初始工序流转时间超过覆盖终点", "operation_initial_states", i, "flow_ready_min")
            if row["status"] == "inventory_covered":
                if "machine_id" in row or "production_end_min" in row:
                    self.issue("INVALID_STATE_FIELDS", "库存覆盖记录含在制专用字段", "operation_initial_states", i)
                continue
            if "machine_id" not in row or "production_end_min" not in row:
                self.issue("MISSING_WIP_FIELDS", "在制记录须提供设备和生产结束时刻", "operation_initial_states", i)
                continue
            mid = row["machine_id"]
            if mid in used:
                self.issue("MULTIPLE_WIP", "首版同设备仅允许一条当前在制记录", "operation_initial_states", i, "machine_id")
            used.add(mid)
            if machines[mid]["machine_type"] != MACHINE_TYPES.get(ops[row["operation_id"]]["operation_code"]):
                self.issue("MACHINE_TYPE_MISMATCH", "在制设备类型与工序不匹配", "operation_initial_states", i, "machine_id")
            if mid in states and not 0 <= row["production_end_min"] <= states[mid]["available_min"] <= row["flow_ready_min"] <= horizon:
                self.issue("INITIAL_TIME_CONFLICT", "在制须满足 0≤生产结束≤设备释放≤流转完成≤覆盖终点",
                           "operation_initial_states", i)
            op = ops[row["operation_id"]]
            if row["production_end_min"] < op["material_ready_min"]:
                self.issue("INITIAL_TIME_CONFLICT", "在制生产结束早于自身物料齐套", "operation_initial_states", i)

    def capacity_bounds(self, ops, machines, states, initial, calendars, jobs):
        """用最小必需作业量检查明显日历不足，并检查批次前置规则是否明确。"""
        feasible = set()
        setup_groups = {}
        for i,row in enumerate(self.data["operation_machine_options"]):
            op = ops[row["operation_id"]]
            mid = row["machine_id"]
            # 拌胶已有明确的最长前置合并规则；烧结仍要求输入工艺前置一致。
            if op["operation_code"] == "Z0557":
                group = jobs[op["job_id"]]["product_name"] if op["operation_code"] == "Z0706" else None
                key = (mid, group)
                previous = setup_groups.setdefault(key, row["intrinsic_setup_min"])
                if previous != row["intrinsic_setup_min"]:
                    self.issue("AMBIGUOUS_BATCH_SETUP", "同设备可合批成员固有前置不一致且缺少合并规则",
                               "operation_machine_options", i, "intrinsic_setup_min")
            if row["operation_id"] in initial:
                continue
            # 批处理可拆至一个重量刻度，采用最小合法份额的必要时长。
            qty = op["required_qty_kg"]
            if "batch_capacity_kg" in machines[mid]:
                qty = self.data["instance_config"][0]["weight_step_kg"]
            production = row.get("fixed_processing_min")
            if production is None:
                production = (qty * 60 / row["rate_kg_per_hour"]).to_integral_value(rounding=ROUND_CEILING)
            duration = row["intrinsic_setup_min"] + production
            if op["operation_code"] == "Z0548":
                duration += self.data["instance_config"][0]["rules"]["ball_detection_min"]
            earliest = max(op["material_ready_min"], states[mid]["available_min"])
            # 只计算候选设备下界之后的工作容量，此必要条件未加入设备间竞争。
            available = sum(max(Decimal(0), end-max(start,earliest)) for start,end,_ in calendars[mid])
            if duration <= available:
                feasible.add(row["operation_id"])
        for i,op in enumerate(self.data["operations"]):
            if op["operation_id"] not in initial and op["operation_id"] not in feasible:
                self.issue("INSUFFICIENT_CALENDAR", "所有候选设备均无法容纳该工序的最小必需加工量",
                           "operations", i, "operation_id")
