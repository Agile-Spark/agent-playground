from typing import Literal

from langfuse import Evaluation
from openai import OpenAI
from pydantic import BaseModel

from evals.models import AgentRunOutput, EvalInput, ExpectedOutput

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """懒加载 OpenAI 客户端，避免在未配置 OPENAI_API_KEY 时导入模块就报错。"""
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


class JudgeResult(BaseModel):
    # 强制 reasoning 字段排在 verdict 之前，强迫模型先分析再给结论
    reasoning: str
    verdict: Literal["PASS", "FAIL"]


def eval_l3_completeness(
    *, input: dict, output: AgentRunOutput, expected_output: dict | None, **kwargs
) -> Evaluation:
    expected = ExpectedOutput.model_validate(expected_output or {})
    if not expected.key_points:
        return Evaluation(
            name="l3_completeness_judge", value=1.0, comment="无要点要求，跳过"
        )

    parsed_input = EvalInput.model_validate(input)
    bullet_points = "\n".join(
        f"{i + 1}. {pt}" for i, pt in enumerate(expected.key_points)
    )

    prompt = f"""你是一名严格的企业级 AI 质量审核员。请仅依据【参考要点】判断【待测回答】是否合格，不要受篇幅长短影响。
评分标准（二元判分）：
- PASS: 完整覆盖全部参考要点，且无与事实矛盾或凭空编造的内容。
- FAIL: 遗漏任意一条要点，或存在幻觉/事实错误。

【用户输入】
{parsed_input.query}

【参考要点】
{bullet_points}

【待测回答】
{output.text}"""

    completion = _get_client().beta.chat.completions.parse(
        model="deepseek-v4-1-flash-261214",
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
        response_format=JudgeResult,
    )
    parsed = completion.choices[0].message.parsed
    passed = parsed is not None and parsed.verdict == "PASS"

    return Evaluation(
        name="l3_completeness_judge",
        value=1.0 if passed else 0.0,
        comment=parsed.reasoning if parsed else "裁判解析失败",
    )
