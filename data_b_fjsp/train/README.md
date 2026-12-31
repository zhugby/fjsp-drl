# 业务柔性作业车间排程 Demo 数据

本目录包含 7 个案例。每个子目录中的 `instance.json` 提供 8 张输入表，`expected.json` 提供固定动作下的参考排程、试排检查和目标指标。同一实例可有多个参考场景，每个场景从该实例的初始状态独立开始。

数据采用技术方案的首版范围。常规工序整单加工，球磨与喷雾联合排时，拌胶和烧结支持拆分、跨工单合批。拌胶采用同品名和重量容量约束，烧结采用有效重量容量约束。直径极差、烧结兼容组、料号种数和炉槽整层规则留待后续扩展。当前文件用于业务模型开发与验收，仓库现有 `.fjs` 加载器尚未接入此格式。

## 单位、关联与时间口径

- 重量单位为 kg，时长和相对时刻单位为分钟。所有实例的重量最小单位为 1 kg。
- `schedule_start` 是相对时刻 0 的业务日期，`timezone` 固定日期转换的时区。负数表示排程起点以前的历史时刻，历史洗塔结束和库存流转时间可以为负数。
- 日历窗口、设备占用区间采用左闭右开区间 `[start, end)`，允许前一任务释放时刻与后一任务占机开始时刻相同。
- 前置、生产、球磨检测、喷雾换洗、拌胶占机转运均按设备工作日历累计有效时长。停班期间暂停作业并继续占机。不占机后置采用本批数据声明的 `elapsed` 自然时间。
- `job_id`、`operation_id`、`machine_id` 在各自主表内唯一。工序通过 `job_id` 关联工单，产能通过 `(operation_id, machine_id)` 关联工序和候选设备。
- 同一工单按 `seq_no` 从小到大流转。库存已满足、在制工序仍保留在工序表中，由初始状态表指定其本轮处理方式。
- 8 个顶层字段都是数组，`instance_config` 固定只有一行，`operation_initial_states` 可以为空数组。下文标为可空的字段在不适用时可省略，喷雾历史中 `null` 表示未知或没有历史，数值 `0` 表示已知为零。

## 8 张输入表

### 1. instance_config — 实例配置

一行对应整个实例。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| instance_id | string | 实例编号，与案例目录名、expected.json 中的编号一致 |
| name | string | 中文案例名称 |
| schedule_start | string | 带时区偏移的 ISO 8601 排程起点 |
| timezone | string | 业务时区，当前为 Asia/Shanghai |
| horizon_min | number | 日历覆盖的相对终点，当前为 20000 |
| weight_step_kg | number | 数量分配的最小重量单位 |
| rule_version | string | 当前规则版本 demo_v1 |
| rules | object | 以下业务参数 |
| objective | object | 以下分层目标参数 |

`rules` 的字段如下。

| 字段 | 当前值 | 含义 |
| --- | --- | --- |
| ball_detection_min | 1440 | 球磨基础生产结束后追加的检测有效时长，检测期间占用球磨设备 |
| ball_detection_clock | work_calendar | 检测随球磨设备工作日历推进 |
| spray_first_start_enabled | false | 首次开机规则开关 |
| spray_first_start_min | 120 | 开关启用时的首次开机时长，当前参考排程关闭该规则 |
| spray_change_min | 120 | 喷雾换型有效时长 |
| spray_wash_min | 600 | 喷雾洗塔有效时长 |
| spray_wash_threshold_kg | 12000 | 历史累计量加本单达到此值，在本单前触发洗塔 |
| spray_pretreatment_waits_for_material | false | 当前允许前处理先于喷雾物料齐套，固有前置和生产仍须满足齐套 |
| mixing_transport_step_kg | 120 | 拌胶转运计算的重量阶梯 |
| mixing_transport_step_min | 10 | 每个重量阶梯对应的转运时长 |
| mixing_transport_base_min | 10 | 转运基础时长 |

拌胶转运有效时长按下式计算，生产结束后紧接转运，并持续占机。

```text
transport_min = mixing_transport_base_min
              + ceil(batch_qty_kg / mixing_transport_step_kg)
                × mixing_transport_step_min
```

`objective` 包含 `alpha=0.6`、`beta=0.4`、`k1=3600`、`k2=10000`，分别为第一层两项指标的权重和固定正归一化基准。完整公式见下文指标说明。

### 2. jobs — 工单

一行对应一张原始工单。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| job_id | string | 工单唯一编号 |
| route_code | string | 路线编码，press、dry_bag 或 extrusion |
| material_code | string | 料号，用于喷雾换型判断 |
| product_name | string | 品名，用于拌胶同品名合批判断 |
| material_type | string | 材质，用于喷雾洗塔判断 |
| particle_grade | string | 颗粒度，coarse 为粗颗粒，fine 为细颗粒，粗转细触发洗塔 |

工艺路线与设备类型如下。

| route_code | 工序编码顺序 |
| --- | --- |
| press | Z0548 球磨 → Z0549 喷雾 → Z0551 压制 → Z0557 烧结 |
| dry_bag | Z0548 球磨 → Z0549 喷雾 → Z0588 干袋成型 → Z0557 烧结 |
| extrusion | Z0548 球磨 → Z0549 喷雾 → Z0706 拌胶 → Z0553 挤压 → Z0557 烧结 |

### 3. operations — 工序

一行对应原始工单的一道工序。批处理拆分后仍使用原 `operation_id` 追踪分配量。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| operation_id | string | 工序唯一编号，当前形如 J01-Z0548 |
| job_id | string | 所属工单 |
| seq_no | integer | 工单路线内的顺序号，从 1 开始 |
| operation_code | string | 上表中的作业编码 |
| required_qty_kg | number | 该工序全部需求重量，各子任务分配量最终须合计为此值 |
| material_ready_min | number | 该工序自身物料齐套的相对时刻 |

工序就绪还受前序约束。前序全部待排量安排完毕后，后序按前序所有子任务的最晚 `flow_ready_min` 和自身齐套时间共同确定就绪时刻。

### 4. machines — 设备

一行对应一台设备。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| machine_id | string | 设备唯一编号 |
| machine_name | string | 设备显示名称 |
| machine_type | string | 设备类型，见下表 |
| batch_capacity_kg | number，可省略 | 拌胶机、烧结炉的有效单批重量容量 |

| machine_type | 工序 |
| --- | --- |
| ball_mill | 球磨 |
| spray_dryer | 喷雾 |
| press | 压制 |
| dry_bag | 干袋成型 |
| rubber_mixer | 拌胶 |
| extruder | 挤压 |
| sintering_furnace | 烧结 |

### 5. operation_machine_options — 候选设备与产能

一行对应某道工序在某台候选设备上的加工选项。`(operation_id, machine_id)` 联合唯一。库存覆盖和在制工序可以省略本轮新增加工选项。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| operation_id | string | 工序编号 |
| machine_id | string | 候选设备编号 |
| intrinsic_setup_min | number | 固有前置有效时长 |
| processing_mode | string | fixed 为固定生产时长，rate 为按加工重量和速率计算 |
| fixed_processing_min | number，条件必填 | fixed 模式的基础生产时长 |
| rate_kg_per_hour | number，条件必填 | rate 模式的加工速率，kg/h |
| post_process_min | number | 设备释放后的不占机后置时长 |
| post_process_clock | string | 后置时间口径，当前全部为 elapsed |

两种生产时长字段按模式填写。rate 模式为 `ceil(qty_kg × 60 / rate_kg_per_hour)`。固定单批时长适用于本次分配量，拆小批次仍采用该固定时长。批次生产取各成员本次分配量对应生产时长的最大值，拌胶固有前置取成员最大值，烧结仍要求同设备合批成员前置一致。现有 demo 的前置恰好相同。

球磨产能字段填写基础时长，解码时另加 1440 分钟检测。喷雾序列前处理和拌胶转运也由规则另行计算。以 `01_regular` 为例，P2 对 J01 的 200 kg 以 300 kg/h 加工，生产时长为 40 分钟。

### 6. machine_calendars — 设备日历

一行对应一个可生产窗口，同一设备可以有多行。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| machine_id | string | 设备编号 |
| start_min | number | 窗口开始时刻 |
| end_min | number | 窗口结束时刻，须大于 start_min |

同一设备的窗口按时间递增且互不重叠。窗口之外为停班时间。全时段可用设备用一条 `[0, horizon_min)` 窗口表达。

### 7. machine_initial_states — 设备初始状态

每台设备一行。喷雾历史描述该设备处理本轮首个新任务前的比较基准，需包含已知在制任务对历史的影响。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| machine_id | string | 设备编号 |
| available_min | number | 受既有占用约束，新任务最早可占机的时刻，空闲设备为 0 |
| last_material_code | string/null，喷雾适用 | 上一单料号 |
| last_material_type | string/null，喷雾适用 | 上一单材质 |
| last_particle_grade | string/null，喷雾适用 | 上一单颗粒度 |
| qty_since_wash_kg | number，喷雾适用 | 上次洗塔后累计投入量 |
| last_wash_end_min | number/null，喷雾适用 | 最近一次可信洗塔结束时刻，可早于排程起点，null 表示未知 |
| is_clean_start | boolean，喷雾适用 | 是否为干净首次开机状态，配合配置开关使用 |

当前首次开机开关关闭。喷雾按材质变化、粗转细、累计量加本单达到阈值中的任一条件触发洗塔，优先于料号变化触发的换型。洗塔后累计量置为当前单重量，其他情况继续累计。历史料号、材质为空时，当前约定允许首单无历史属性切换，重量阈值仍按初始累计量判断。

### 8. operation_initial_states — 工序初始状态

一行对应一道库存已满足或在制工序。缺少该表记录的工序按全部待排处理。当前每条记录覆盖整道工序的需求量。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| operation_id | string | 工序编号 |
| status | string | inventory_covered 表示库存已满足，in_progress 表示已有在制任务 |
| machine_id | string，在制必填 | 在制任务占用的设备 |
| production_end_min | number，在制必填 | 预计生产结束时刻，在制球磨包含检测结束，用于固定零等待锚点 |
| flow_ready_min | number | 库存或在制工序可向后序流转的时刻 |

在制任务的设备释放约束由设备初始状态中的 `available_min` 给出。首版数据把库存和在制工序的剩余待排量置为零，参考排程从其后续需求继续构造。

## 7 个案例及规则覆盖

| 子目录 | 工单 / 设备数 | 参考场景 | 关键验收内容 |
| --- | --- | --- | --- |
| 01_regular | 2 / 4 | faster_eligible_machine、slower_eligible_machine | 压制、干袋路线，库存前序跳过，齐套时间，候选设备和 rate 模式，不占机后置。P2 在 90 开始，95 开始生产，135 释放，160 可流转；两方案 F1 均为 0，F2 为 540 和 570 |
| 02_spray_setup | 6 / 4 | fixed_spray_sequence | 前处理依次为 0、120、600、600、600、0 分钟，累计量恰达 12000 触发洗塔，材质变化和粗转细优先触发洗塔，历史状态更新。3 次洗塔、1 次换型，总计 1920 分钟，最大洗塔间隔 4300 分钟 |
| 03_zero_wait_calendar | 1 / 5 | continuous_spray_calendar、spray_calendar_gap | 球磨检测占机，喷雾起点已有占用。连续日历锚点 1820，跨班锚点 2020。S2 在 1800—2000 停班，仍保持 1700—2350 占机，试图预约 1850—1900 被拒绝 |
| 04_mixing_split_merge | 3 / 3 | split_and_merge | 同品名合批、异品名拒绝、重量上限、尾量守恒和全部子批完成后再放行挤压。首锅 J01 的 400 kg 加 J02 的 200 kg，100 占机、230 生产结束、290 转运结束；J02 剩 100 kg，挤压须等到 440。120 kg 和 121 kg 的转运预期分别为 20 和 30 分钟 |
| 05_sinter_split | 1 / 1 | sinter_split | 炉容量 300 kg，301 kg 超载被拒绝。400 kg 拆为 300 和 100，生产结束分别为 1000、1400；加权完工 1100，最晚生产结束 1400，最终流转 1460 |
| 06_in_progress | 2 / 6 | fixed_in_progress_anchor | 跳过库存及在制工序，在制球磨固定结束于 1700。S2 从 1580 换型可准时衔接；S1 在 1650 才释放，最早固有前置为 1770，试排失败 |
| 07_mixed_routes | 9 / 12 | grouped_spray_sequence、interleaved_spray_sequence | 三路线、并行设备、错峰齐套、不同批容量、跨班和拆合批。F1 炉在 3800—4000 停班；分组参考首批从 3740 占机，4230 生产结束。两方案展示换洗顺序对两层指标的影响 |

## expected.json 的阅读方法

### 场景与动作

顶层 `instance_id` 对应输入实例，`scenarios` 是参考场景数组。每个场景包含以下字段。

| 字段 | 含义 |
| --- | --- |
| scenario_id | 场景编号 |
| steps | 按数组顺序提交的参考动作及每步预期 |
| checks | 在指定参考状态上独立进行的试排检查 |
| reference.complete | 参考排程是否已安排全部待排量，当前全部为 true |
| reference.remaining_qty_kg | 参考结束时的未排量，当前全部为空对象 |
| metrics | 该参考排程的目标分项和工单完工信息 |

`steps` 的顺序是排程构造顺序，任务在时间轴上的先后请看具体时刻。一步可以提前预订未来任务，后一步也可能安排另一台设备上更早开始的任务。

每步的 `action.type` 决定动作内容。

| 类型 | 其他字段 | 含义 |
| --- | --- | --- |
| regular | operation_id、machine_id | 整道常规工序指派设备 |
| joint | job_id、ball_machine_id、spray_machine_id | 一起安排该工单的球磨和喷雾 |
| batch | operation_code、machine_id、members | 安排一个批次，members 给出每个 operation_id 的 qty_kg |
| spray_after_in_progress_ball | operation_id、machine_id | 给已有在制球磨安排后续喷雾，球磨结束时刻固定 |

### 预期任务时间线

每步的 `expected.tasks` 给出任务数组，联合动作通常包含球磨和喷雾两个任务。每个任务包含下列字段。

| 字段 | 含义 |
| --- | --- |
| machine_id | 执行设备 |
| occupation_start_min | 占机开始，也是喷雾序列前处理开始 |
| intrinsic_setup_start_min | 固有前置开始，也是喷雾序列前处理结束 |
| production_start_min | 固有前置结束、生产开始 |
| detection_start_min | 球磨基础生产结束、检测开始，仅球磨出现 |
| detection_work_min | 球磨检测有效时长 |
| production_end_min | 生产结束，球磨包含检测，末道工序以此计算完工目标 |
| transport_work_min | 拌胶转运有效时长，仅拌胶出现 |
| release_min | 设备释放，拌胶须等到转运结束 |
| members | 任务成员，每项包含 operation_id、qty_kg 和该成员的 flow_ready_min |

`flow_ready_min` 为设备释放加不占机后置，约束后序开工。日历间隙包含在占机区间内，因此有效作业时长可能小于两个时刻的自然时间差。

部分动作还包含以下预期字段。

| 字段 | 含义 |
| --- | --- |
| anchor_min | 球磨含检测生产结束与喷雾固有前置开始的共同零等待锚点 |
| pretreatment | 喷雾前处理类型，none、change 或 wash |
| pretreatment_work_min | 前处理有效时长 |
| pretreatment_causes | 命中的触发原因，可含 material_type_changed、coarse_to_fine、wash_threshold_reached、material_code_changed |
| spray_state_after | 动作后的喷雾属性历史、累计量与最近洗塔结束时刻 |
| batch_qty_kg | 本批次成员重量之和 |
| remaining_qty_kg | 本次参与工序在动作后的剩余待排量，键为 operation_id |

例如 `05_sinter_split` 两步均引用 `J01-Z0557`，分别投入 300 kg 和 100 kg，第一步后该工序剩余 100 kg，第二步后为 0。两个任务归属于同一道原始工序。

### checks 的试排语义

`after_steps=n` 表示从初始输入状态提交前 n 个参考步骤，再对 `action` 做一次试排。`0` 表示初始状态。各检查都使用对应状态的独立副本，试排后丢弃副本，各检查之间互不累计，也不影响后续参考步骤。

`expected.feasible` 给出该次试排能否通过。失败时 `reason` 给出规则原因，其他字段辅助定位。成功检查可以只列出需要核对的部分预期。当前原因如下。

| reason | 含义 |
| --- | --- |
| overlaps_occupation | 与已有任务完整占机区间冲突 |
| batch_capacity_exceeded | 批重量超过设备容量 |
| different_product_names | 拌胶成员品名不同 |
| predecessor_not_fully_allocated | 前序还有剩余待排量 |
| fixed_zero_wait_anchor_unreachable | 设备无法满足已固定的在制球磨零等待锚点 |
| operation_in_progress | 该工序已在制，本轮跳过新增加工 |
| operation_inventory_covered | 该工序已由库存满足，本轮跳过新增加工 |


检查附带的定位字段包括以下内容。

| 字段 | 含义 |
| --- | --- |
| occupied_interval_min | 已被任务占用的完整区间，包含停班段 |
| capacity_kg | 当前设备的批重量上限 |
| predecessor_remaining_qty_kg | 阻止后序放行的前序剩余重量 |
| fixed_anchor_min | 在制球磨决定的固定衔接时刻 |
| earliest_intrinsic_setup_min | 当前候选喷雾设备最早能开始固有前置的时刻 |

`reserve_window` 是案例 03 中用于探测占用冲突的检查动作，字段为 `machine_id`、`start_min`、`end_min`。它只用于校验占机关系。一次候选试排失败描述的是该候选在该状态下的结果，实例中的参考完整排程仍可行。

### metrics 的指标口径

| 字段 | 含义 |
| --- | --- |
| wash_count | 本轮参考排程触发的洗塔次数 |
| change_count | 本轮参考排程触发的换型次数 |
| change_and_wash_min | 洗塔和换型的有效时长合计 |
| max_wash_interval_min | 所有喷雾设备完整洗塔间隔中的最大值 |
| wash_events | 每次新洗塔的 machine_id、operation_id、start_min、end_min、interval_min |
| f1 | 第一层喷雾换洗复合目标 |
| job_completion | 以 job_id 为键的末道完工汇总 |
| f2 | 全部工单的加权生产完工时刻之和 |

指标计算如下。

```text
change_and_wash_min = 600 × wash_count + 120 × change_count

interval_min = 本次洗塔开始 - 同设备上次洗塔结束
max_wash_interval_min = max(全部已形成的完整洗塔间隔)，空集合取 0

f1 = alpha × change_and_wash_min / k1
   + beta × max_wash_interval_min / k2

工单 j 的 weighted_production_end_min
   = sum(末道子任务投入量 × 该子任务生产结束时刻) / 末道总需求量

f2 = sum(各工单 weighted_production_end_min)
```

可信的初始 `last_wash_end_min` 可以和本轮第一次洗塔形成一个完整间隔。历史未知时，对应 `wash_events[].interval_min` 为 null。洗塔间隔计入停班自然时间，排程末次洗塔之后的尾段按当前目标定义跳过。历史洗塔事件仅提供间隔起点，本轮洗塔次数只统计新事件。

`job_completion` 中还有 `last_production_end_min`，表示末道所有子任务的最晚生产结束，以及 `flow_ready_min`，表示末道全部流转完成时刻。案例 05 的对应值分别为 1100（加权生产完工）、1400（最晚生产结束）、1460（流转完成）。

案例 02 可手算出 `f1 = 0.6 × 1920 / 3600 + 0.4 × 4300 / 10000 = 0.492`。

比较完整可行排程时，先取较小 F1，F1 相同再取较小 F2。案例 07 的顶层 `lexicographic_comparison` 提供 `metric_order`、参与比较的 `compared_scenario_ids` 与 `preferred_scenario_id`。当前结果如下。

| scenario_id | F1 | F2 |
| --- | --- | --- |
| grouped_spray_sequence | 0.411 | 50976.23251748252 |
| interleaved_spray_sequence | 0.6652 | 56587.89918414919 |

因此在这两个参考排程中优先选择 grouped_spray_sequence。参考排程用于固定动作回放和规则核对，全局最优性尚未证明。求解器可以构造其他通过独立校验的完整排程，再按相同指标比较。回放同一动作时应核对时刻、数量、状态和指标，浮点加权值可按约定数值容差比较。

## 在 PyCharm 中回放解码器

直接运行项目根目录的 `validate_b_fjsp_decoder.py`。默认回放 7 个案例的 10 个参考场景及其独立检查，然后执行输入、日历和解码器测试。入口顶部的 `INPUT_PATH` 可改为某个案例目录，`RUN_TESTS=False` 可只运行参考回放。

Python 调用使用 `b_fjsp.load_instance`、`create_initial_state`、`preview`、`commit` 和 `metrics`。动作类定义在 `b_fjsp/actions.py`，批次成员的 `qty_units` 为整数重量刻度。试排结果包含状态、计划或诊断，只有成功计划可以提交。计划绑定原实例、原状态和版本，提交时重新试排校验并原子更新状态。

解码器采用设备末端追加，按有限工作窗口搜索球磨喷雾锚点。连续时间中，某些可行锚点区间左端开放，仅存在下确界。当前在该交集内固定取中点，保证可复现及严格零等待；闭合下界时优先取最早锚点。时间运算使用 Decimal，rate 模式基础生产时间按输入约定向上取整。

当前输入只记录末道库存覆盖工单的流转时刻，缺少其生产结束历史。此类实例仍能加载和安排其他需求，但完整 F2 计算会明确报告 `missing_completion_history`。已有 7 个 demo 的末道需求均参与排程，可完整计算目标。

## 在 PyCharm 中独立验收最终排程

直接运行项目根目录的 `validate_b_fjsp_schedule.py`。默认回放全部 10 个参考场景，将最终任务交给独立排程校验器，并分别对照参考文件和解码器状态中的指标，随后执行全部业务模块测试。`INPUT_PATH` 可改为单个案例目录，`RUN_TESTS=False` 可仅验收参考排程。

程序调用入口为 `b_fjsp.validate_schedule(instance, tasks, require_complete=True, claimed_metrics=None)`。校验器从输入产能、日历、原工序和实际任务序列核对数量、设备占用、阶段时长、齐套、前后序、零等待、换洗与批处理规则，通过日历区间求交独立检查作业量，不调用解码器的排时函数。

返回报告中的 `valid` 表示是否通过本次校验，`complete` 表示是否已完整覆盖本轮需求，`issues` 提供规则码、任务、工序、设备和实际/预期值，`remaining_qty_kg` 给出未排量。`recomputed_metrics` 只在任务能够可靠解释时计算，约束错误导致其为 None。

调试前缀排程可指定 `require_complete=False`。此时合法前缀可以 valid=True、complete=False，完整 F2 为 None。默认完整验收会对未排量报告 INCOMPLETE_SCHEDULE。末道已由初始状态覆盖但缺少生产完工历史时报告 MISSING_COMPLETION_HISTORY，完整 F2 仍为 None。只有 F1、F2 和加权生产完工值允许 1e-8 的序列化舍入差，其余数量、时间和计数精确比较。

## 在 PyCharm 中验证候选动作和掩码

直接运行项目根目录的 `validate_b_fjsp_candidates.py`。入口会从各实例初始状态自动生成候选，从掩码为真的动作中选择预计最早释放的方案，以候选 ID 打破平局，提交后重新生成，直至完成。最终任务由独立校验器验收，并对照状态指标。默认随后执行全部业务模块测试。`INPUT_PATH` 可选单个案例，`RUN_TESTS=False` 可只运行闭环验证。

调用 `generate_candidates(instance, state, CandidateConfig())` 返回 `CandidateBatch`。其中 `candidates[i]` 和 `mask[i]` 一一对应，可行候选的 `plan` 可以直接提交。批次 ID 对成员按原工序 ID 和整数数量规范化，同一组成员的不同排列只有一个候选。提交成功后应重新生成候选，旧批次计划会因版本过期而被拒绝。

配置字段及默认值如下。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| max_candidates | 128 | 普通搜索试排和返回候选上限，独立保底可另行扩展 |
| initial_candidates | 32 | 初始试排数量，找到可行候选后返回 |
| regular_budget | 48 | 常规候选硬上限 |
| joint_budget | 48 | 联排及在制球磨后喷雾候选硬上限 |
| batch_budget | 64 | 批处理候选硬上限 |
| per_machine_batch_budget | 16 | 每台设备保留的批处理候选上限 |
| batch_seed_limit | 8 | 每兼容组参与构造的种子工序上限 |
| subset_threshold | 6 | 兼容组不超过此成员数时补充子集方案，0 表示关闭，最大为 10 |
| max_expansions | 2 | 普通搜索翻倍次数；为 0 时也关闭独立保底 |
| fallback_max_previews | 512 | 普通候选全空后的额外保底试排上限，为 0 时关闭 |
| operators | BatchOperatorConfig | 已有策略开关及每兼容组每算子配额，见根目录 README |

常规候选按工序轮转设备，联排按工单轮转设备组合，批次按设备和兼容组轮转。批次先保留单成员，再从不同种子按就绪、剩余量升降序填充容量；小组另补子集方案。所有时间及可行性判断仍来自解码器。

结果的 `status` 为 AVAILABLE（有可提交候选）、COMPLETE（全部需求已安排）或 NO_CANDIDATE_FOUND（当前受限搜索未找到动作）。`stats` 给出各类型生成、试排、可行、预算截断和失败原因统计。`coverage` 标明预算截断、预定候选池是否试排完以及启发式批次搜索边界。扩展仅增加本轮实际试排的预定候选范围，各类型、设备和种子硬限制继续生效。批次没有枚举全部成员数量分配，无候选时也不构成实例全局不可行证明。

该固定选择规则用于验证自动排程闭环。候选限制可能影响排程质量，当前测试通过仅表明这些 demo 能构造完整合法排程，优化效果需后续受控实验评价。

## 在 PyCharm 中验证业务排程环境

直接运行项目根目录的 `validate_b_fjsp_environment.py`。默认对 7 个案例分别执行阶段一和阶段二完整回合，再运行全部业务模块测试。每个回合使用最早设备释放规则选择当前候选，最终任务须通过独立排程校验，并核对累计奖励与最终目标。`INPUT_PATH` 可指定单个案例目录，`RUN_TESTS=False` 可只运行完整回合。

公共接口为 `BusinessSchedulingEnv(instance, candidate_config=..., reward_config=..., episode_config=..., inference_config=...)`。调用 `reset(seed=0)` 返回 `(observation, info)`，调用 `step(action_index)` 返回 `(observation, reward, terminated, truncated, info)`。`step_candidate(candidate_id)` 可按当前稳定候选 ID 执行。`get_schedule()` 导出任务元组，`validate_current_schedule(require_complete=False)` 可验收当前合法前缀。

观察对象及其工序、设备、候选记录均为冻结数据类，候选中保留动作与时间摘要，正式计划由环境私有保存。`observation.action_mask` 与候选顺序一致。工序数量分为本轮已分配、剩余和初始覆盖三个部分；前序未全排时，完整就绪时刻为 None。设备占机累计包含跨班停机时间。一回合的 decision_step 按成功提交次数递增，联合动作的一次提交可以产生两个任务。当前行为确定性，seed 只记录复现元数据。

奖励配置使用 `RewardConfig`。训练采样不传推理覆盖；评估可传 `InferenceConfig(True)` 单独启用 F1 目标掩码。`False` 同时关闭推理掩码和超限提前终止，`None` 继承旧奖励配置。该开关不改写训练奖励，最终交付仍检查 F1 基准。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| stage | stage1 | stage1 使用负 F1 增量，stage2 使用负 F2 已排份额增量 |
| baseline | None | 阶段二必填 F1Baseline，绑定实例 ID、规则版本、目标参数和 F1 上限 |
| f2_scale | 1 | 阶段二固定正缩放基准 |
| f1_tolerance | 0 | 阶段二 F1 上限的非负容差 |
| failure_penalty | 1 | 搜索失败、目标超限或最终验收失败的额外非负惩罚 |

阶段二基准可由同一实例的阶段一可行结果建立，运行入口展示了用法。阶段二在观察中提供 F1 上限、容差和 F2 缩放，便于后续策略感知约束。每步 reward 为 Decimal，info 中同时提供 delta_f1、delta_f2、reward_components 和 cumulative_reward。阶段一正常完整回合的奖励和等于负最终 F1，阶段二硬模式正常完整回合的奖励和等于负最终 F2 除以 f2_scale；软模式还扣除终局 F1 超额惩罚。发生失败时奖励另减配置的惩罚。初始化即失败时没有提交或转移，累计奖励为零。

`EpisodeConfig.max_steps` 默认取初始剩余整数刻度总和作为有限上界，可指定非负整数。`time_limit_seconds` 默认 None，可设置非负自然秒数。时间预算包含 reset、候选生成和调用方选择动作的时间，在操作边界检查。正在运行的候选生成及原子提交会先执行完毕。阶段二超限会截断当前轨迹，外层求解流程可另行保留已有可行基准方案。

| episode_status | 含义 |
| --- | --- |
| RUNNING | 存在可选动作，可继续 step |
| COMPLETED | 全部需求安排完，独立验收及目标约束通过，terminated=True |
| STEP_LIMIT | 到达决策步数上限，truncated=True |
| TIME_LIMIT | 到达自然时间预算，truncated=True |
| NO_CANDIDATE_FOUND | 受限候选搜索未找到后续动作，truncated=True |
| OBJECTIVE_LIMIT_EXCEEDED | 仅硬模式：阶段二 F1 超出上限加容差，truncated=True |
| VALIDATION_FAILED | 最终约束、历史完整性或目标重算校验失败，truncated=True |

info 返回 action_available、结束标志、剩余量、当前目标、候选统计和覆盖信息；完成后返回独立校验报告及最终指标。运行中以及保留有效后继观察的步数、时间截断允许 bootstrap，正常完成、候选耗尽、目标超限和验收失败关闭 bootstrap。预算截断时掩码可以保留为真用于价值估计，但 action_available=False，继续 step 会要求先 reset。初始化已结束时也应先检查 info 的标志。

非法下标、布尔下标、假掩码和未知候选 ID 抛出 InvalidActionError，不消耗状态、步数或累计奖励。首次使用前和回合结束后需要 reset，否则抛出 EpisodeStateError。结构化环境可独立运行，后续可在此接口上增加图编码和训练适配。

## 在 PyCharm 中验证 HGNN 与候选动作编码

选用项目 `.venv` 解释器，直接运行项目根目录的 `validate_b_fjsp_encoding.py`。入口使用现有 PyTorch，默认建立 demo 专用词表，初始化两层 128 维编码器；在 7 个环境完整回合的初始、每个后继和结束观察上执行编码，最终任务仍交给独立校验器。默认随后执行全部测试。`INPUT_PATH` 可选单个案例，`RUN_TESTS=False` 可只运行回合编码验证。

业务编码模块放在 `b_fjsp/encoding/`，单独导入以保持基础输入和排程工具可独立使用。主要调用顺序如下。

```python
from b_fjsp.encoding import (
    FeatureSchema, EncoderConfig, build_graph_template, build_encoding_input,
    BusinessHGNN, CandidateActionEncoder,
)

# 实际学习实验只对训练实例 fit，保存该配置，验证和推理时 from_json 恢复。
schema = FeatureSchema.fit(training_instances)
config = EncoderConfig(hidden_dim=128, layers=2, category_dim=8)
template = build_graph_template(instance, schema)
inputs = build_encoding_input(instance, observation, template, schema)

graph_encoder = BusinessHGNN(schema, config)
action_encoder = CandidateActionEncoder(schema, config)
graph = graph_encoder(inputs.graph)
actions = action_encoder(graph, inputs.candidates)
```

`GraphTemplate` 缓存静态 ID 与工艺、加工关系。每步 `build_encoding_input` 只从实例和只读观察组装特征，不访问环境私有状态，不调用试排；动态喷雾换洗边特征复用已有纯规则函数。`collate_encoding_inputs([...])` 拼接不同规模图，偏移节点及成员索引，图间无消息边。`inputs.to(device)` 可整体搬移张量，网络也需移动到同一设备。

| 输出 | 形状 |
| --- | --- |
| graph.operations | 全部工序节点数 × hidden_dim |
| graph.machines | 全部设备节点数 × hidden_dim |
| graph.global_embedding | 图数 × hidden_dim，单图也保留第一维 |
| actions.embeddings | 全部候选数 × hidden_dim |
| actions.mask | 全部候选数，保持环境掩码顺序 |

每个输出保留实例、状态版本、节点和候选 ID 元数据。图与候选来自不同版本或类别布局时拒绝混用。空候选返回 `[0, hidden_dim]`，全假掩码仍保留候选行；当前模块只产生表示，策略评分和概率计算留待后续接入。

特征顺序以 `encoding/schema.py` 中 OP_FEATURES、MACHINE_FEATURES、OO_FEATURES、OM_FEATURES、GLOBAL_FEATURES、CANDIDATE_FEATURES、MEMBER_FEATURES 为准。数值缺失以零占位并配合已知/适用标记，历史负时刻保留符号。默认时间、重量、计数基准分别为 10000 分钟、12000 kg、100；F1 保留原归一化量，比例特征直接输入。模型配置和类别布局需与参数一同保存，`schema.to_json()` 与 `FeatureSchema.from_json()` 可完整恢复词表、缩放和版本。

类别词表 0 为 PAD、1 为 UNK，未知料号和材质不会在推理时扩充词表。加工边仍直接提供“同料号”“同材质”“粗转细”和达到阈值等关系，多个不同未知料号不会因同为 UNK 而丢失换型区别。ID 只用于索引，不作为可学习类别。库存和在制节点保留，已覆盖工序允许没有加工边。

四类稀疏关系分别为工艺前向、工艺反向、工序到设备、设备到工序；关系内均值聚合后残差更新及 LayerNorm。全局表示汇总全部工序、待排工序、设备和目标上下文。常规候选编码单工序及设备，联合候选编码球磨、喷雾及两设备，在制球磨使用相同联合分支并带在制标记。批次成员共享 MLP，按本批重量占比求加权均值并做最大池化，再结合设备、批次统计和全局表示。

编码器当前为随机初始化，固定规则负责验证中的动作选择。通过测试表明特征、张量、梯度和排程链路可运行，学习效果需在接入策略与训练后评价。

## 在 PyCharm 中训练和验证 Actor-Critic / PPO

选择项目 `.venv` 解释器。直接运行 `validate_b_fjsp_ppo.py` 会对全部 7 个 demo 做阶段一、阶段二各一次真实 PPO 更新（每阶段 128 个转移），执行完整策略推理、独立排程验收、checkpoint 保存恢复和全部回归测试。验证入口使用临时目录，结束后清理 checkpoint。策略每个实例先做一次贪心推理，再做配置数量内的采样，所有完整结果须通过独立校验。

直接运行 `train_b_fjsp_ppo.py` 开始可配置的两阶段训练。默认使用 64 维两层 HGNN，两阶段各更新 2 次，每次采样 128 步、2 轮更新、minibatch=32。入口顶部可设置以下参数。

| 参数 | 含义 |
| --- | --- |
| TRAIN_DATA | 训练案例目录，支持全部案例或单个子目录 |
| VALIDATION_DATA | 独立验证目录；None 表示复用 demo 做功能评估 |
| OUTPUT_DIR | 默认 save/b_fjsp_ppo，保存训练状态与选中模型 |
| RESUME_PATH | None 开始新训练，指定 checkpoint 则恢复其阶段和配置 |
| STAGE1_UPDATES / STAGE2_UPDATES | 本次各阶段追加的更新次数 |
| ROLLOUT_STEPS | 每次更新采样的真实提交次数 |
| EVALUATION_ATTEMPTS | 每实例推理尝试数，包含一次贪心及其余随机采样 |
| ENCODER_CONFIG / PPO_CONFIG | 网络规模和学习超参数 |
| CANDIDATE_CONFIG / EPISODE_CONFIG | 候选预算、步数和运行时间限制 |
| F2_SCALE / FAILURE_PENALTY | 默认 10000 和 1，固定奖励缩放及失败惩罚 |
| SEED | 初始化和训练采样的随机种子 |

默认同一组 demo 用于训练和功能评估，输出用于验证学习链路。真实效果实验需设置独立验证目录，训练与验证实例 ID 分离，类别词表仅从训练实例建立。验证使用固定随机序列，并隔离对训练 RNG 的影响。优化效果通过受控基线实验评估。

### 策略和轨迹接口

`b_fjsp.learning.BusinessActorCritic` 组合已有 HGNN、候选动作编码器以及 Actor/Critic 两个 MLP。Actor 为原候选列表产生 logits，仅在合法候选内建立分类分布，再把动作映射回原列表下标。单个合法动作的概率为 1、log probability 和熵为 0；空候选或全假掩码不能采样，但仍支持 Critic 估值。

`policy.act(encoded_input, deterministic=False)` 返回候选下标、ID、旧概率、熵和价值。`evaluate_actions(batched_input, indices)` 按每张图的原始局部下标重评估，保留梯度。`value(encoded_input)` 可以只运行状态估值。不同候选数量用已有不相交图批量编码对齐。PPO 更新重新计算节点和候选嵌入，梯度覆盖全部编码器和两个头。

`RolloutCollector.collect(steps, policy_version=...)` 轮转训练实例，仅记录成功提交。原始编码张量以脱离计算图的 CPU 副本保存，旧 log probability、价值和奖励作为常数。回合可以跨 rollout 继续；策略计算期间超时且未提交的动作不会生成训练样本。初始无动作或持续超时都有明确重试上限。

### 奖励、GAE 和更新边界

阶段一直接使用环境的负 F1 增量。阶段二固定每实例 F1Baseline。`hard_limit` 模式使用目标掩码和超限提前结束；统一入口默认 `soft_terminal`，保留超基准轨迹，仅在完整终局扣除 F1 超额惩罚。两种模式都使用末道已排份额的负 F2 增量除以固定 f2_scale。阶段切换继承 HGNN、候选编码和 Actor，Critic 及 Adam 重新初始化，采样器从新回合开始。阶段二训练期间不收紧或替换基准上限。

| 后继状态 | 价值补偿 | GAE 向下一回合传播 |
| --- | --- | --- |
| 正常运行 | V(next_observation) | 同回合内允许 |
| 正常完整终止 | 0 | 关闭 |
| 步数、时间截断且允许 bootstrap | V(final_observation) | 关闭 |
| 候选耗尽、目标超限、独立验收失败 | 0 | 关闭 |

后继价值在 reset 前计算。rollout 自身结束也保留后继价值补偿，优势在缓冲区边界停止递推。同一 rollout 拒绝混合奖励阶段，更新后旧策略版本的轨迹不能再次使用。

PPO 采用裁剪策略损失、价值均方误差及合法动作熵。通用 PPOConfig 默认学习率 2e-4、gamma=1、lambda=0.95、clip=0.2、value_coef=0.5、entropy_coef=0.01、最大梯度范数 0.5、4 轮更新和 minibatch=64；训练入口可覆盖。优势在本阶段 rollout 内以总体标准差归一化，小样本也能保持有限值。日志的 grad_norm 为裁剪前范数。任一 minibatch 出现非有限损失、梯度或参数时，整个更新回滚模型、Adam 和随机状态，并明确抛出异常。

### 模型选择、完整解及恢复

每阶段用固定验证实例选择模型。模型选择先比较策略全部尝试失败的实例数，再比较策略可行结果的 F1、F2 汇总，失败实例的汇总项使用已验收基准补齐。交付结果单独与基准逐实例按原始 F1、F2 字典序比较，避免较强基准掩盖不同策略的质量差异。输出 source 为 policy_greedy、policy_sample 或 retained_baseline，分别表示本次策略贪心、策略采样、保留基准。日志分别报告所有策略尝试均失败的实例数与最终选择保留基准的实例数；策略已经找到可行解但基准更优时，也会保留基准。所有交付任务均需独立验收。

训练入口保存 stage1_latest.pt、stage2_latest.pt 供继续训练，stage1.pt、stage2.pt 保存验证选中的完整模型与对应优化器状态。恢复训练通常指定对应 latest 文件。checkpoint 包含模型、Adam、词表、缩放、网络与训练配置、阶段、固定基准任务、更新及样本计数、历史日志、采样位置和随机状态；业务输入的规范化内容也保存并在恢复时逐项核对。加载使用 weights_only，任务从基础结构重建并重新独立验收。

恢复从新回合开始，未完回合和旧轨迹不跨 checkpoint 复用；采样游标和随机状态恢复，因此与不中断训练的逐步轨迹可能不同。恢复时保留原候选、奖励和回合配置，入口的新更新次数和 rollout 步数用于本次追加训练。checkpoint 采用同目录临时文件加原子替换，避免写入中断破坏旧文件。

当前验证在 CPU 上完成。少量 demo 更新用于确认掩码、两阶段奖励、梯度、终止截断、保存恢复及排程验收链路可运行，模型学习收益需后续实验评价。

## 训练日志、学习曲线与规则对照实验

在 PyCharm 中使用项目 `.venv` 解释器，直接运行 `run_b_fjsp_experiment.py`。默认种子为 `(0,)`，两阶段各训练 2 次更新，每次采集 128 个真实提交动作；不会自动展开三种子长训练。运行目录为 `save/b_fjsp_experiments/时间戳/`。顶部的 CONFIG、ENCODER_CONFIG、PPO_CONFIG 可调整预算。已有运行目录拒绝覆盖。

`validate_b_fjsp_experiment.py` 使用临时目录，每阶段只更新一次，核对日志、对照、失败语义和 PNG，再运行全部回归测试。临时验证产物结束后清理，正常实验入口保留产物。

| 产物 | 含义 |
| --- | --- |
| seed_0/run_config.json | 种子、数据规范化内容、网络与 PPO 配置、代码版本和 dirty 状态、解释器及 PyTorch 版本 |
| stage_config.jsonl | 各阶段候选、回合、奖励配置、固定 F1 上限及基准准备时间 |
| updates.jsonl | 每次真实更新的损失、熵、KL、裁剪比例、裁剪前梯度范数、优势及目标统计、采样和更新耗时 |
| episodes.jsonl | 已结束训练回合的原因、步数、奖励分解、目标、未排量、候选及可行数 |
| evaluation_trials.csv | 每条评估轨迹，包括失败轨迹、固定种子、未排量及完整运行时间 |
| baseline_results.csv | 各阶段固定规则、随机及阶段初始模型的对照 |
| evaluations.csv | 每个评估点、每实例、每种方法的结果及预算类别 |
| per_instance_results.csv | 同一逐实例评估表，便于直接筛选对比 |
| evaluation_timing.jsonl | 持续日志评估的附加耗时和结果行数 |
| run_status.json | 完成或异常状态及总运行时间 |
| stage1_initial.pt / stage2_initial.pt | 各阶段开始训练前的模型 |
| 各阶段 latest.pt 和选中模型 .pt | 继续训练状态及验证选中的模型，沿用原 checkpoint 口径 |
| curves/ | 从落盘日志重建的 7 张曲线 |

训练回合可能跨 rollout，回合奖励和候选统计会跨更新累计。episodes 中的墙钟耗时也包含中间更新或评估的等待；求解速度比较使用 evaluation_trials 的独立单轨迹计时。Trainer.train 支持 evaluation_interval 和 on_update 回调，默认行为保持每次更新评估；配置间隔时结束前仍强制评估。更新日志的 evaluation_seconds 对应训练器内部验证，额外公平对照耗时在 evaluation_timing 中单独记录。

### 对照方法及预算

| method | 行为 |
| --- | --- |
| earliest_release | 当前最早释放规则 |
| f1_increment | 最小 delta_f1，依次以释放时间和稳定 ID 打破平局 |
| load_priority | 存在批次时优先最大装载率，再按释放时间和 ID；其余使用最早释放 |
| random_single | 在当前可行掩码内均匀采样一条轨迹 |
| random_sample | 同样随机策略运行 K 条，取最佳完整结果 |
| initial_greedy / initial_sample | 本阶段初始模型的贪心或 K 次采样结果 |
| ppo_greedy / ppo_sample | 当前实际更新后模型的贪心或 K 次采样结果 |
| ppo_best_so_far | 截至本评估点策略历史最佳结果，累计其搜索预算与时间 |
| ready_sinter | 对保留基准、贪心和每条有效采样分别重排末道烧结后的最佳完整方案 |
| final_combined | 贪心、K 次采样、保留基准及上述烧结重排结果统一字典序选优 |

K 由 search_attempts 控制。single、multi、historical、composite、postprocess 五种 budget_class 分别表示单轨迹、等 K 搜索、历史搜索、最终组合和后处理。最终组合使用 1 条贪心加 K 条采样，trajectory_budget=K+1；后处理不新增模型轨迹，trajectory_budget=0，并用 input_trajectory_budget 记录它依赖的 K+1 条输入轨迹。单轨迹曲线和等 K 曲线分开绘制。

每实例、每条轨迹用固定 evaluation_seed 推导种子，与训练种子隔离。规则、随机和初始模型在同阶段只运行一次，后续复制固定结果并标记 cached=True。阶段二重新捕获切换后的初始模型，所有方法使用同一个冻结 F1 上限。训练器内部模型选择仍采用固定种子 0 的“一次贪心加 K-1 次采样”，该协议与持续对照的独立单轨迹、K 次采样分别记录到配置中。

每条轨迹都使用相同环境与候选配置，并独立验收。成功完整目标才填写 f1、f2，失败留空，同时保留 episode_status、quantity_complete、independent_valid 和未排量。valid_trials、trials、trajectory_success_rate 统计搜索自身成功率；complete 表示该方法最后是否交付完整结果。组合方法即使采用基准而成功，也不会把策略失败的尝试计为成功。

source 标明实际结果来源，取值为 ppo_greedy、ppo_sample、retained_baseline 或 ready_sinter。烧结重排使用 parent_source 记录原始父来源，selected_trial 和 selected_trial_seed 保留原采样编号与种子，selected_candidate_id 指向选优审计中的候选。未改善的重排与原方案同分时优先记录原始模型方案。

每个候选都重新独立验收，阶段二还须满足冻结 F1 上限。只有完整合法的原方案才进入烧结重排；重排失败、非法或更差时，原方案仍保留。final_combined 的 valid_trials/trials 只统计原始贪心加采样的成功情况，不把重排或保留基准算作策略成功。postprocess_attempts、postprocess_valid、postprocess_seconds 单独记录重排预算。组合计时包含原始策略尝试、基准准备和整个选优/重排耗时，不重复追加后处理子计时。

selection_audit.jsonl 按评估轮记录全部候选的重算目标、接受/拒绝原因、父来源及最终选择；final_schedules/<阶段>/<案例>.json 保存该阶段最后一轮的精确交付、指标和完整来源。旧轮的审计保留在 JSONL 中，交付文件在同阶段更新为最新结果。基准准备成本随 checkpoint 保留，参考 expected.json 目标不参与选优。

vs_initial 使用同预算初始策略作为参照；vs_rule 固定指向 earliest_release，其他规则保留各自独立结果。比较使用精确 Decimal 字典序，失败分为 loss 或 both_failed，F1 为零时仍使用绝对值比较。历史、组合的对比字段是目标参照，运行成本需结合 budget_class 一起解读。

### 曲线阅读

| 文件 | 内容 |
| --- | --- |
| learning_curves.png | 单轨迹的阶段一 F1、阶段二 F2 和完整率 |
| search_curves.png | 等 K 轨迹的对应目标与完整率 |
| per_instance.png | 每个案例的策略、固定规则及历史、组合结果 |
| optimizer.png | 策略损失、价值损失、熵、KL、裁剪比例及梯度范数 |
| rewards.png | 完整训练回合的累计、目标及失败惩罚奖励分解 |
| failure_reasons.png | 各评估区间已结束训练回合的失败原因比例 |
| baseline_retention.png | 组合结果采用保留基准的比例 |

横轴按各阶段采样数分别计数。多种子结果先逐种子汇总，再显示中位数和最小最大范围。目标曲线只统计完整且满足阶段目标的结果，失败点不填零，某评估点全部失败时保留空缺。均值覆盖的实例可能变化，需要同时看完整率和逐实例表；F1 改善而 F2 变大时，仍按字典序判断。图内标签采用英文便于跨平台显示。

曲线可通过 `b_fjsp.learning.curves.generate_curves(run_directory)` 从日志重新生成，支持单个 seed 目录或包含多个 seed_* 的运行目录。当前短运行用于验证日志及实验链路，PPO 是否稳定学到有效选择需在后续更充分的固定预算实验中判断。

### 最终排程甘特图

日常直接运行项目根目录的 `run_b_fjsp_experiment.py`，训练结束后会自动导出最后一轮排程甘特图。统一入口为本次输出目录的 `gantt/index.html`；单种子直接展示 7 个案例，多种子先选择对应种子。每个案例同时输出 PNG、任务和成员 CSV、精确排程 JSON，控制台会打印甘特图路径。

补导出历史运行时，可运行 `export_b_fjsp_gantt.py`。入口顶部的 `RUN_DIRECTORY` 指定已完成的实验目录，`INPUT_PATH` 指定这 7 个 demo，`CHECKPOINT_NAME` 默认 `stage2_latest.pt`，对应阶段二最后一次更新。改为 `stage2.pt` 可以查看训练器验证选中的模型。此补导出入口只加载和评估模型，生成图表。

自动导出写入 `save/b_fjsp_experiments/<运行目录>/gantt/`；历史补导出脚本默认写入其下的 `stage2_latest/`。双击对应的 `index.html` 用本机浏览器打开，页面内嵌全部数据，无需启动服务或联网。支持切换案例、筛选工单、隐藏无关设备、放大时间轴、横向滚动、切换业务日期和相对分钟、查看工单流转连线。悬停查看摘要，点击任务查看阶段和批次成员。默认展示业务较完整的 `07_mixed_routes`。

| 图上内容 | 阅读方式 |
| --- | --- |
| 纵轴 | 每行一台设备，按工艺类型分组 |
| 横轴 | 从实例 `schedule_start` 开始的相对分钟，可切换业务时区日期 |
| 换洗前处理、固有前置、生产、球磨检测、占机转运 | 分别使用红、黄、绿、蓝、紫色，跨班阶段仅在工作窗口内着色 |
| 任务外框 | 从占机开始到设备释放，跨停班仍保持占机；停班区间会留下浅色间隔 |
| 灰色背景 | 设备日历停班区间 |
| 期初不可用条 | 输入规定的设备初始不可用时间，可点击查看关联在制记录 |
| 工单流转连线 | 选择工单并勾选后显示前后序关系；成员的流转完成时刻包含其不占机后置 |
| 顶部 F1 / F2 | 独立校验器重算的第一层换洗目标、工单加权生产完工和，均越小越好 |
| 本轮最晚生产结束 | 本轮生成任务的最后生产结束时刻，与 F2 和设备最终释放时刻分别展示 |
| 结果来源 | PPO 贪心、PPO 采样、保留基准或烧结重排；重排继续显示父来源，例如“烧结重排 · PPO 贪心” |

新实验使用 greedy_sample_sinter_v1 协议。自动导出直接读取 final_schedules/stage2/ 的精确交付，重新独立验收并核对同轮 final_combined 的 F1/F2 和来源；不会为画图重新随机采样或另选一次。若交付缺失、轮次不符、任务被篡改或来源不一致，会明确报错。

历史实验没有这些交付快照，导出时继续按其旧的 K 次采样加保留基准协议重放，维持旧日志可追溯性。新协议不会偷偷重写旧实验指标。手动导出其他选中模型时按该实验对应的协议复现并核对。

组合排程可能采用保留基准，需要结合页面来源判断 PPO 的贡献；单独评价 PPO 仍需查看日志中的 `ppo_greedy` 和 `ppo_sample`。训练主入口自动导出全部种子。历史补导出脚本若指定总实验目录，默认选择 `seed_0`；补导出其他种子时，把 `RUN_DIRECTORY` 直接指向对应 `seed_*` 子目录。

| 输出文件 | 用途 |
| --- | --- |
| index.html / gantt_data.json | 七例交互页面及其数值展示数据 |
| 每例 gantt.png | 可分享的设备甘特图，完整时间跨度下短任务可能较窄 |
| 每例 tasks.csv | 每行一个任务，包含全部阶段的开始、结束、有效分钟，以及占机、生产结束、释放的相对和绝对时间 |
| 每例 members.csv | 每行一个任务成员，包含工单、工序、投入 kg、流转完成分钟和日期，可查看拆批、合批 |
| 每例 schedule.json | 任务精确小数字符串、结果来源、checkpoint 和更新轮，供复核和后续加工 |

再次导出同一个 checkpoint 会更新其甘特图目录。新增测试 `tests/test_b_fjsp_gantt.py` 覆盖七例参考任务、CSV 时间与数量、HTML 数据转义、同轮指标核对、评估任务回调、策略与基准选择分支和输出目录检查。

### 阶段二奖励、F1 目标掩码与烧结基线

日常训练统一运行项目根目录的 `run_b_fjsp_experiment.py`。阶段二的奖励修正与 F1 目标掩码自动接入主流程；必要的开发测试集中在 `tests/test_b_fjsp_ppo.py`，无需额外的阶段二短对照入口。两轮效果直接用下文的结果比较模块读取已有输出目录。

新增配置位于 `RewardConfig`，新建阶段二会话默认启用：

| 字段或行为 | 含义 |
| --- | --- |
| stage2_failure_floor=True | 环境和训练器按实例提高有效失败惩罚 |
| 有效 failure_penalty | `max(配置惩罚, 工单数 × horizon_min / f2_scale + 1)`；案例 07、scale=10000 时为 19 |
| f1_target_mask=True | 仅硬模式生效：解码可行且投影 `F1 ≤ 上限+容差` 时才允许策略选择 |
| F1_TARGET_MASKED | 候选保留任务和目标投影，但因超过目标预算而被屏蔽 |
| F1_TARGET_EXHAUSTED | 扩展预算内物理解码可行候选均未通过 F1 目标过滤，作为失败关闭 bootstrap |

完整成功回合继续使用 `-F2/f2_scale`，因此成功方案之间的目标顺序不变。有效失败惩罚严格大于完整代价上界，使当前 gamma=1 下未折扣累计回报中的失败结果劣于完整成功。`STEP_LIMIT`、`TIME_LIMIT` 继续按预算截断处理，不应用业务失败惩罚，并按已有条件保留 bootstrap；阶段一的奖励不变。

F1 目标过滤全空时，候选生成器会在原 `max_candidates` 和 `max_expansions` 内继续扩大覆盖，只试排新增候选。不能把目标全空解释成实例全局不可行；此前决策可能已耗尽未来可用的换洗预算。仅增加目标掩码也不保证回合一定完成。

Checkpoint 保存两个新开关及已经解析的有效惩罚。历史文件缺少开关时显式恢复为 False，维持旧奖励和旧掩码，保证历史结果可以继续复现。若要用历史模型按新语义训练，应显式升级配置、清空旧轨迹与旧最佳快照，并从新回合开始。

`b_fjsp.sintering_baseline.ready_priority_sintering(instance, tasks)` 接收独立验收通过的完整排程，保留非末道烧结任务的设备、数量和阶段时间，按末道工单就绪时刻排序，在可行烧结炉中选择预计生产结束最早的方案。大于容量时拆批，设备编号用于稳定打破平局；重建任务统一编号，避免与上游旧编号冲突。输出再次独立验收，并检查 F1 未变。该函数已接入主入口的统一选优，对保留基准、贪心及每条有效采样分别执行；有限日历失败时保留原方案。

训练和评估日志中的 `target_masked_total` 统计实际决策观察中的目标过滤数量，`physical_feasible_total` 统计物理解码可行数量。失败行的 F1/F2 留空，`partial_f1`、`f2_contribution` 保留失败前的累计值。

`tests/test_b_fjsp_ppo.py` 集中覆盖奖励上下界、旧配置兼容、掩码等号和容差、扩展预算、案例 07 历史失败动作、编码掩码一致性、目标耗尽的 GAE/bootstrap、七例十组参考排程的烧结重排，以及阶段二保存恢复。

### 只比较两轮已有运行结果

结果对比独立于训练。在 PyCharm 中打开并直接运行 `b_fjsp/learning/result_comparison.py`，每次只需设置文件底部的 `OLD_DIRECTORY` 和 `NEW_DIRECTORY`。也可调用 `compare_result_directories(old_directory, new_directory)`，默认在新结果目录的 `comparison/` 中写入 `report.md` 和 `differences.csv`。该模块只读取评估 CSV 和已有运行配置，不读取或保存模型，不运行训练，也不建立代码或版本历史。

目录可指向包含 `seed_*` 的实验总目录，或直接包含 `evaluations.csv` 的单运行目录。仍在运行或未成功结束的结果会被拒绝，避免把半轮输出误当成最终结果。

对比按种子、阶段、案例、方法和预算类别配对，各取最后一次评估。报告区分完整交付数与有效采样轨迹数，展示 F1、F2、耗时、来源、结束原因及新增/缺失评估项；存在 `evaluation_trials.csv` 时还会展开同轮实际失败原因。精确 CSV 中，差值为新减旧，目标和耗时的改善百分比为 `(旧-新)/abs(旧)×100`。旧目标为零时百分比留空，失败目标不填零，目标均值只使用两轮都成功的共同案例。预算、种子、F1 上限和评估轮数不一致时会保留差异说明。
