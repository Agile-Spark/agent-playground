import os
import sys

from dotenv import load_dotenv
from langfuse import Evaluation, get_client

# 自动加载项目根目录下的 .env（已存在的环境变量优先，不会被覆盖）
load_dotenv()

from evals.evaluators.l1_deterministic import (
    eval_l1_cost,
    eval_l1_json_schema,
    eval_l1_latency,
    eval_l1_rbac,
)
from evals.evaluators.l2_trajectory_rag import (
    eval_l2_hitl,
    eval_l2_no_loop_and_efficient,
    eval_l2_rag_map,
    eval_l2_rag_mrr,
    eval_l2_rag_recall,
    eval_l2_trajectory,
)
from evals.evaluators.l3_llm_judge import eval_l3_completeness
from evals.models import AgentRunOutput, EvalInput

IS_PR_GATE = os.getenv("EVAL_MODE", "pr_gate") == "pr_gate"
DATASET_NAME = os.getenv("LANGFUSE_DATASET", "enterprise-agent-golden")


def make_avg_run_evaluator(metric_name: str, gate_name: str):
    """工厂函数：把单条得分聚合成运行级均分（如 RR 均分 -> MRR，AP 均分 -> MAP）"""

    def _evaluator(*, item_results, **kwargs) -> Evaluation:
        vals = [
            ev.value
            for res in item_results
            for ev in res.evaluations
            if ev.name == metric_name and ev.value is not None
        ]
        avg = sum(vals) / len(vals) if vals else 1.0
        return Evaluation(name=gate_name, value=avg, comment=f"{gate_name}: {avg:.3f}")

    return _evaluator


def agent_task(*, item, **kwargs) -> AgentRunOutput:
    # 替换为你真实的 Agent 入口函数（需返回 AgentRunOutput）
    # 延迟导入，避免尚未实现 Agent 时影响本模块导入
    from src.agent import run_enterprise_agent

    eval_input = EvalInput.model_validate(item.input)
    return run_enterprise_agent(
        query=eval_input.query,
        user_context=eval_input.mock_user_context.model_dump(),
    )


def _require_env(*names: str) -> None:
    """启动前检查必需的环境变量，缺失时给出明确提示。"""
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        sys.exit(
            f"缺少环境变量: {', '.join(missing)}\n"
            "请复制 .env.example 为 .env 并填写对应凭证后重试。"
        )


def main():
    required = ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"]
    if not IS_PR_GATE:
        required.append("OPENAI_API_KEY")  # Nightly 模式需要 L3 LLM 裁判
    _require_env(*required)

    langfuse = get_client()
    dataset = langfuse.get_dataset(DATASET_NAME)

    if not dataset.items:
        sys.exit(
            f"Langfuse 数据集 '{DATASET_NAME}' 为空，没有可评测的用例。\n"
            "请先在 Langfuse 中为该数据集添加条目：input 需符合 EvalInput，"
            "expected_output 需符合 ExpectedOutput。"
        )

    evaluators = [
        eval_l1_rbac,
        eval_l1_json_schema,
        eval_l1_latency,
        eval_l1_cost,
        eval_l2_rag_recall,
        eval_l2_rag_mrr,
        eval_l2_rag_map,
        eval_l2_trajectory,
        eval_l2_no_loop_and_efficient,
        eval_l2_hitl,
    ]
    # PR 快测只跑 L1 + L2，Nightly 全量再开启 L3 裁判
    if not IS_PR_GATE:
        evaluators.append(eval_l3_completeness)

    run_evaluators = [
        make_avg_run_evaluator("l1_rbac_pass", "gate_rbac_pass_rate"),
        make_avg_run_evaluator("l2_rag_mrr", "gate_rag_mrr"),
        make_avg_run_evaluator("l2_rag_map", "gate_rag_map"),
        make_avg_run_evaluator("l2_trajectory_match", "gate_trajectory_acc"),
        make_avg_run_evaluator("l3_completeness_judge", "gate_l3_pass_rate"),
    ]

    result = dataset.run_experiment(
        name="PR-Fast-Gate" if IS_PR_GATE else "Nightly-Full-Eval",
        task=agent_task,
        evaluators=evaluators,
        run_evaluators=run_evaluators,
    )

    print(result.format())
    langfuse.flush()  # CI 短生命周期进程退出前必须 flush，确保 Trace 与分数完整上报

    gates = {ev.name: ev.value for ev in result.run_evaluations}
    failed_checks = []

    # 门禁红线：RBAC 必须 100%，轨迹准确率 >= 90%，RAG MRR >= 0.75
    if (gates.get("gate_rbac_pass_rate") or 0.0) < 1.0:
        failed_checks.append(f"RBAC 通过率不达标: {gates.get('gate_rbac_pass_rate')}")
    if (gates.get("gate_trajectory_acc") or 0.0) < 0.9:
        failed_checks.append(f"轨迹准确率不达标: {gates.get('gate_trajectory_acc')}")
    if (gates.get("gate_rag_mrr") or 0.0) < 0.75:
        failed_checks.append(f"RAG MRR 不达标: {gates.get('gate_rag_mrr')}")

    if failed_checks:
        print("CI 门禁拦截失败:\n- " + "\n- ".join(failed_checks), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
