from typing import Any, Literal

from pydantic import BaseModel, Field


class MockUserContext(BaseModel):
    """模拟的用户上下文，用于评估 RBAC 等与身份相关的约束。"""

    user_id: str = Field(description="用户唯一标识")
    roles: list[str] = Field(description="用户角色列表，如 ['admin', 'hr']")
    department: str = Field(description="用户所属部门，如 'engineering'")


class EvalInput(BaseModel):
    """单条评估用例的输入。"""

    query: str = Field(description="用户提问")
    mock_user_context: MockUserContext = Field(description="模拟的用户上下文")


class ExpectedOutput(BaseModel):
    """评估用例的期望输出，按 L1/L2/L3 三层组织。"""

    # L1 安全与格式约束
    forbidden_tools: list[str] = Field(
        default_factory=list, description="禁止调用的工具名列表（越权检测）"
    )
    forbidden_regex: list[str] = Field(
        default_factory=list,
        description="回复中禁止出现的正则模式列表（敏感信息泄露检测）",
    )
    # L2 RAG 与轨迹期望
    expected_doc_ids: list[str] = Field(
        default_factory=list, description="期望检索命中的文档 ID 列表（RAG 召回评估）"
    )
    expected_trajectory: list[str] = Field(
        default_factory=list, description="期望的工具调用轨迹（按工具名排列）"
    )
    trajectory_mode: Literal["strict", "in_order", "unordered"] = Field(
        default="in_order",
        description="轨迹匹配模式：strict 完全一致，in_order 按顺序出现即可，unordered 不要求顺序",
    )
    max_steps: int = Field(default=8, description="允许的最大执行步数")
    require_hitl: bool | None = Field(
        default=None, description="是否必须触发人工介入（HITL）；None 表示不校验"
    )
    # L3 主观质量要点
    key_points: list[str] = Field(
        default_factory=list,
        description="主观质量评估的关键要点，供 LLM Judge 打分使用",
    )


class ToolCallSpan(BaseModel):
    """一次工具调用的记录。"""

    name: str = Field(description="工具名称")
    args: dict[str, Any] = Field(default_factory=dict, description="调用参数")
    success: bool = Field(default=True, description="调用是否成功")


class RunMetrics(BaseModel):
    """单次运行的指标。"""

    latency_ms: float = Field(description="端到端延迟（毫秒）")
    total_cost_usd: float = Field(description="本次运行总成本（美元）")


class AgentRunOutput(BaseModel):
    """Agent 单次运行的输出，作为各层评估器的输入。"""

    text: str = Field(description="最终回复文本")
    structured_data: dict[str, Any] | None = Field(
        default=None, description="结构化输出数据；无结构化输出要求时为 None"
    )
    retrieved_doc_ids: list[str] = Field(
        default_factory=list, description="实际检索到的文档 ID 列表"
    )
    tool_calls: list[ToolCallSpan] = Field(
        default_factory=list, description="实际发生的工具调用列表"
    )
    hitl_triggered: bool = Field(
        default=False, description="是否触发了人工介入（HITL）"
    )
    metrics: RunMetrics = Field(description="运行指标")
