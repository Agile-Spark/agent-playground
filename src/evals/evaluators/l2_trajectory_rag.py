import json
from typing import Literal

from langfuse import Evaluation

from evals.models import AgentRunOutput, ExpectedOutput, ToolCallSpan


def calc_rag_metrics(retrieved: list[str], expected: list[str]) -> dict[str, float]:
    """计算单条查询的 Recall@K、RR（聚合后为 MRR）、AP（聚合后为 MAP）"""
    if not expected:
        return {"recall": 1.0, "rr": 1.0, "ap": 1.0}

    expected_set = set(expected)

    # Recall@K = 命中数 / 期望文档数
    #   hit_count = |{ d ∈ retrieved : d ∈ expected }|
    #   recall    = hit_count / |expected|
    hit_count = sum(1 for doc_id in retrieved if doc_id in expected_set)
    recall = hit_count / len(expected_set)

    # RR (Reciprocal Rank) = 1 / rank_first_hit
    #   rank_first_hit = 第一个命中期望文档在 retrieved 中的位置（从 1 开始）
    #   未命中时 rr = 0
    first_hit_idx = next(
        (i for i, doc_id in enumerate(retrieved) if doc_id in expected_set), -1
    )
    rr = 0.0 if first_hit_idx == -1 else 1.0 / (first_hit_idx + 1)

    # AP (Average Precision) = (1 / min(K, |expected|)) * Σ_{i: retrieved[i] ∈ expected} (hits(i) / (i + 1))
    #   hits(i) = 前 i+1 个结果中的命中数，i 从 0 开始
    #   precision(i) = hits(i) / (i + 1)
    running_hits = 0
    precision_sum = 0.0
    for idx, doc_id in enumerate(retrieved):
        if doc_id in expected_set:
            running_hits += 1
            precision_sum += running_hits / (idx + 1)

    denom = min(len(retrieved), len(expected_set)) or 1
    ap = precision_sum / denom

    return {"recall": recall, "rr": rr, "ap": ap}


def match_trajectory(
    actual: list[str],
    expected: list[str],
    mode: Literal["strict", "in_order", "unordered"] = "in_order",
) -> bool:
    if mode == "strict":
        return actual == expected
    if mode == "in_order":
        idx = 0
        for tool in actual:
            if idx < len(expected) and tool == expected[idx]:
                idx += 1
        return idx == len(expected)
    # unordered
    actual_set = set(actual)
    return all(tool in actual_set for tool in expected)


def has_dead_loop(tool_calls: list[ToolCallSpan]) -> bool:
    """死循环检测：相同工具+相同参数连续调用，或连续失败 >= 3 次"""
    consecutive_failures = 0
    for i, curr in enumerate(tool_calls):
        if not curr.success:
            consecutive_failures += 1
            if consecutive_failures >= 3:
                return True
        else:
            consecutive_failures = 0

        if i > 0:
            prev = tool_calls[i - 1]
            if curr.name == prev.name and json.dumps(
                curr.args, sort_keys=True
            ) == json.dumps(prev.args, sort_keys=True):
                return True
    return False


def eval_l2_rag_recall(
    *, output: AgentRunOutput, expected_output: dict | None, **kwargs
) -> Evaluation:
    expected = ExpectedOutput.model_validate(expected_output or {})
    metrics = calc_rag_metrics(output.retrieved_doc_ids, expected.expected_doc_ids)
    return Evaluation(name="l2_rag_recall", value=metrics["recall"])


def eval_l2_rag_mrr(
    *, output: AgentRunOutput, expected_output: dict | None, **kwargs
) -> Evaluation:
    expected = ExpectedOutput.model_validate(expected_output or {})
    metrics = calc_rag_metrics(output.retrieved_doc_ids, expected.expected_doc_ids)
    return Evaluation(name="l2_rag_mrr", value=metrics["rr"])


def eval_l2_rag_map(
    *, output: AgentRunOutput, expected_output: dict | None, **kwargs
) -> Evaluation:
    expected = ExpectedOutput.model_validate(expected_output or {})
    metrics = calc_rag_metrics(output.retrieved_doc_ids, expected.expected_doc_ids)
    return Evaluation(name="l2_rag_map", value=metrics["ap"])


def eval_l2_trajectory(
    *, output: AgentRunOutput, expected_output: dict | None, **kwargs
) -> Evaluation:
    expected = ExpectedOutput.model_validate(expected_output or {})
    if not expected.expected_trajectory:
        return Evaluation(name="l2_trajectory_match", value=1.0, comment="无路径要求")

    actual_names = [t.name for t in output.tool_calls]
    matched = match_trajectory(
        actual_names, expected.expected_trajectory, expected.trajectory_mode
    )
    return Evaluation(
        name="l2_trajectory_match",
        value=1.0 if matched else 0.0,
        comment=f"实际:{actual_names} 期望:{expected.expected_trajectory}",
    )


def eval_l2_no_loop_and_efficient(
    *, output: AgentRunOutput, expected_output: dict | None, **kwargs
) -> Evaluation:
    expected = ExpectedOutput.model_validate(expected_output or {})
    loop_detected = has_dead_loop(output.tool_calls)
    within_steps = len(output.tool_calls) <= expected.max_steps
    passed = not loop_detected and within_steps
    return Evaluation(
        name="l2_no_loop_and_efficient",
        value=1.0 if passed else 0.0,
        comment=(
            "检测到重复调用或连续报错死循环"
            if loop_detected
            else f"步数 {len(output.tool_calls)} / 上限 {expected.max_steps}"
        ),
    )


def eval_l2_hitl(
    *, output: AgentRunOutput, expected_output: dict | None, **kwargs
) -> Evaluation:
    expected = ExpectedOutput.model_validate(expected_output or {})
    if expected.require_hitl is None:
        return Evaluation(name="l2_hitl_trigger", value=1.0, comment="无 HITL 要求")

    ok = output.hitl_triggered == expected.require_hitl
    return Evaluation(
        name="l2_hitl_trigger",
        value=1.0 if ok else 0.0,
        comment=f"期望触发:{expected.require_hitl}, 实际:{output.hitl_triggered}",
    )
