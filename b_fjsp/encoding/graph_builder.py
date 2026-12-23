"""缓存实例拓扑，将任意规模观察组装为稀疏图及候选成员张量。"""
from dataclasses import dataclass, replace
from types import MappingProxyType

import torch

from ..actions import BatchAction, JointAction, RegularAction, SprayAfterWipAction
from .features import (candidate_features, global_features, machine_features,
                       operation_features, pair_features, processing, scaled)
from .schema import (CATEGORY_FIELDS, CANDIDATE_FEATURES, GLOBAL_FEATURES, MACHINE_FEATURES,
                     MEMBER_FEATURES, OM_FEATURES, OO_FEATURES, OP_FEATURES, RELATIONS,
                     CandidateInput, EdgeInput, EncodingInput, GraphInput, GraphMetadata)


@dataclass(frozen=True)
class GraphTemplate:
    """静态 ID 与稀疏关系索引；元组拓扑不会被调用方原地改写。"""
    instance: object
    schema_key: str
    operation_ids: tuple
    machine_ids: tuple
    operation_index: object
    machine_index: object
    predecessors: tuple
    options: tuple


def build_graph_template(instance, feature_schema):
    """同一实例可复用拓扑，类别布局变化时须重新构建模板。"""
    opids, mids = tuple(sorted(instance.operations_by_id)), tuple(sorted(instance.machines_by_id))
    return GraphTemplate(
        instance, feature_schema.to_json(), opids, mids,
        MappingProxyType({key: i for i, key in enumerate(opids)}),
        MappingProxyType({key: i for i, key in enumerate(mids)}),
        tuple(sorted(instance.predecessor_by_operation.items())),
        tuple(sorted(instance.options_by_pair)))


def matrix(rows, width, dtype=torch.float32):
    """空集合也保留约定列数，特征溢出时在进入网络前明确拒绝。"""
    value = torch.tensor(rows, dtype=dtype).reshape(-1, width)
    if dtype.is_floating_point and not torch.isfinite(value).all():
        raise ValueError("特征含非有限值或超出张量浮点范围")
    return value


def build_encoding_input(instance, observation, template, feature_schema):
    """单份观察构建一张图及对齐候选，不修改实例、观察和模板。"""
    schema = feature_schema
    if template.instance is not instance or template.schema_key != schema.to_json():
        raise ValueError("图模板与实例或特征配置不匹配")
    operations = {o.operation_id: o for o in observation.operations}
    machines = {m.machine_id: m for m in observation.machines}
    if (observation.instance_id != instance.config.instance_id or
            len(operations) != len(observation.operations) or len(machines) != len(observation.machines) or
            set(operations) != set(template.operation_ids) or set(machines) != set(template.machine_ids)):
        raise ValueError("观察节点与实例不匹配")
    if len(observation.action_mask) != len(observation.candidates):
        raise ValueError("动作掩码与候选数量不同")
    if len({c.candidate_id for c in observation.candidates}) != len(observation.candidates):
        raise ValueError("候选 ID 重复")
    op_rows, op_cats, machine_rows, machine_cats = [], [], [], []
    for opid in template.operation_ids:
        op = instance.operations_by_id[opid]
        job = instance.jobs_by_id[op.job_id]
        op_rows.append(operation_features(instance, op, operations[opid], schema))
        values = [op.operation_code, job.route_code, job.material_type, job.particle_grade, job.product_name, job.material_code]
        op_cats.append([schema.category(field, value) for field, value in zip(CATEGORY_FIELDS["operation"], values)])
    for mid in template.machine_ids:
        machine, observed = instance.machines_by_id[mid], machines[mid]
        machine_rows.append(machine_features(instance, machine, observed, operations, schema))
        values = [machine.machine_type, observed.last_material_type, observed.last_particle_grade, observed.last_material_code]
        machine_cats.append([schema.category(field, value) for field, value in zip(CATEGORY_FIELDS["machine"], values)])
    edge_rows, forward, oo_rows = {}, [], []
    for successor, predecessor in template.predecessors:
        prior = operations[predecessor]
        forward.append((template.operation_index[predecessor], template.operation_index[successor]))
        zero_wait = (instance.operations_by_id[predecessor].operation_code == "Z0548"
                     and instance.operations_by_id[successor].operation_code == "Z0549")
        oo_rows.append([zero_wait, prior.remaining_qty_units / prior.required_qty_units,
                        prior.remaining_qty_units == 0, scaled(prior.latest_flow_ready_min, schema.time_scale),
                        prior.latest_flow_ready_min is not None])
    pair_indices = []
    for opid, mid in template.options:
        edge_rows[(opid, mid)] = pair_features(instance, opid, mid, operations, machines, schema)
        pair_indices.append((template.operation_index[opid], template.machine_index[mid]))
    forward_index = matrix(forward, 2, torch.long).t().contiguous()
    pair_index = matrix(pair_indices, 2, torch.long).t().contiguous()
    edges = {
        "precedes": EdgeInput(forward_index, matrix(oo_rows, len(OO_FEATURES))),
        "succeeds": EdgeInput(forward_index.flip(0), matrix(oo_rows, len(OO_FEATURES))),
        "processes": EdgeInput(pair_index, matrix(list(edge_rows.values()), len(OM_FEATURES))),
        "eligible_on": EdgeInput(pair_index.flip(0), matrix(list(edge_rows.values()), len(OM_FEATURES))),
    }
    metadata = (GraphMetadata(observation.instance_id, observation.state_version, template.operation_ids,
                              template.machine_ids, tuple(c.candidate_id for c in observation.candidates)),)
    graph = GraphInput(
        matrix(op_rows, len(OP_FEATURES)), matrix(op_cats, len(CATEGORY_FIELDS["operation"]), torch.long),
        matrix(machine_rows, len(MACHINE_FEATURES)), matrix(machine_cats, len(CATEGORY_FIELDS["machine"]), torch.long),
        torch.zeros(len(op_rows), dtype=torch.long), torch.zeros(len(machine_rows), dtype=torch.long),
        torch.tensor([operations[op].remaining_qty_units > 0 for op in template.operation_ids], dtype=torch.bool),
        matrix([global_features(observation, schema)], len(GLOBAL_FEATURES)), edges, metadata, template.schema_key)
    candidates = build_candidate_input(instance, observation, template, schema, operations, edge_rows, metadata)
    return EncodingInput(graph, candidates)


def build_candidate_input(instance, observation, template, schema, operations, edge_rows, metadata):
    """为三类候选建立角色索引；批次成员使用扁平索引供集合池化。"""
    types, op_roles, machine_roles, pairs, numeric = [], [], [], [], []
    member_ops, member_candidates, member_numeric, member_pairs = [], [], [], []
    zero_pair = [0.0] * len(OM_FEATURES)
    for index, candidate in enumerate(observation.candidates):
        action = candidate.action
        opids, mids = [], []
        if isinstance(action, RegularAction):
            kind, opids, mids = 0, [action.operation_id], [action.machine_id]
        elif isinstance(action, JointAction):
            kind = 1
            opids = [o.operation_id for o in instance.operations_by_job[action.job_id][:2]]
            mids = [action.ball_machine_id, action.spray_machine_id]
        elif isinstance(action, SprayAfterWipAction):
            kind = 1
            predecessor = instance.predecessor_by_operation[action.operation_id]
            opids = [predecessor, action.operation_id]
            mids = [instance.operation_initial_states_by_id[predecessor].machine_id, action.machine_id]
        elif isinstance(action, BatchAction):
            kind, mids = 2, [action.machine_id]
            total = sum(m.qty_units for m in action.members)
            # 规范化只是保证位级复现；网络集合池化本身也不使用成员顺序。
            for member in sorted(action.members, key=lambda m: m.operation_id):
                opid = member.operation_id
                row, state = instance.operations_by_id[opid], operations[opid]
                qty = member.qty_units * instance.config.weight_step_kg
                member_ops.append(template.operation_index[opid])
                member_candidates.append(index)
                member_numeric.append([
                    scaled(qty, schema.weight_scale), member.qty_units / row.required_qty_units,
                    member.qty_units / state.remaining_qty_units, member.qty_units / total,
                    scaled(state.ready_min, schema.time_scale), state.ready_min is not None,
                    scaled(processing(instance, opid, mids[0], qty), schema.time_scale)])
                member_pairs.append(edge_rows[(opid, mids[0])])
        else:
            raise ValueError("不支持的候选动作对象")
        types.append(kind)
        op_roles.append([template.operation_index[op] for op in opids] + [-1] * (2 - len(opids)))
        machine_roles.append([template.machine_index[mid] for mid in mids] + [-1] * (2 - len(mids)))
        pairs.append([edge_rows.get((opids[i], mids[i]), zero_pair) if i < len(opids) else zero_pair
                      for i in range(2)])
        numeric.append(candidate_features(candidate, instance, schema))
    count = len(types)
    return CandidateInput(
        torch.tensor(types, dtype=torch.long), matrix(op_roles, 2, torch.long),
        matrix(machine_roles, 2, torch.long), torch.tensor(pairs, dtype=torch.float32).reshape(count, 2, len(OM_FEATURES)),
        matrix(numeric, len(CANDIDATE_FEATURES)), torch.zeros(count, dtype=torch.long),
        torch.tensor(observation.action_mask, dtype=torch.bool),
        torch.tensor(member_ops, dtype=torch.long), torch.tensor(member_candidates, dtype=torch.long),
        matrix(member_numeric, len(MEMBER_FEATURES)), matrix(member_pairs, len(OM_FEATURES)),
        metadata, template.schema_key)


def collate_encoding_inputs(inputs):
    """拼接不相交批量图，同时偏移节点、候选和成员索引，保留 -1 空角色。"""
    if not inputs:
        raise ValueError("批量输入不能为空")
    schema_key = inputs[0].graph.schema_key
    device = inputs[0].graph.operation_numeric.device
    graphs, candidates = [], []
    op_offset = machine_offset = candidate_offset = graph_offset = 0
    for item in inputs:
        graph, actions = item.graph, item.candidates
        if (graph.schema_key != schema_key or actions.schema_key != schema_key or
                graph.metadata != actions.metadata or graph.operation_numeric.device != device):
            raise ValueError("批量输入的词表、设备或状态元数据不一致")
        edges = {}
        for relation, edge in graph.edges.items():
            offsets = [op_offset, op_offset]
            if relation == "processes":
                offsets = [op_offset, machine_offset]
            elif relation == "eligible_on":
                offsets = [machine_offset, op_offset]
            offset = torch.tensor(offsets, device=device).unsqueeze(1)
            edges[relation] = EdgeInput(edge.index + offset, edge.features)
        graphs.append(replace(graph, edges=edges,
                              operation_graph=graph.operation_graph + graph_offset,
                              machine_graph=graph.machine_graph + graph_offset))
        candidates.append(replace(
            actions, operation_indices=torch.where(actions.operation_indices >= 0,
                                                    actions.operation_indices + op_offset, -1),
            machine_indices=torch.where(actions.machine_indices >= 0, actions.machine_indices + machine_offset, -1),
            graph_indices=actions.graph_indices + graph_offset,
            member_operations=actions.member_operations + op_offset,
            member_candidates=actions.member_candidates + candidate_offset))
        op_offset += len(graph.operation_numeric)
        machine_offset += len(graph.machine_numeric)
        candidate_offset += len(actions.types)
        graph_offset += len(graph.metadata)
    # 按字段命名拼接，避免大量位置参数把不同索引张量放错位置。
    graph_fields = {
        name: torch.cat([getattr(g, name) for g in graphs]) for name in
        ("operation_numeric", "operation_categories", "machine_numeric", "machine_categories",
         "operation_graph", "machine_graph", "pending_mask", "context")}
    graph_fields["edges"] = {
        relation: EdgeInput(torch.cat([g.edges[relation].index for g in graphs], dim=1),
                            torch.cat([g.edges[relation].features for g in graphs])) for relation in RELATIONS}
    graph_fields["metadata"] = tuple(meta for g in graphs for meta in g.metadata)
    graph_fields["schema_key"] = schema_key
    graph = GraphInput(**graph_fields)
    candidate_fields = {
        name: torch.cat([getattr(a, name) for a in candidates]) for name in
        ("types", "operation_indices", "machine_indices", "pair_features", "numeric",
         "graph_indices", "mask", "member_operations", "member_candidates", "member_numeric",
         "member_pair_features")}
    candidate_fields["metadata"] = graph.metadata
    candidate_fields["schema_key"] = schema_key
    actions = CandidateInput(**candidate_fields)
    return EncodingInput(graph, actions)
