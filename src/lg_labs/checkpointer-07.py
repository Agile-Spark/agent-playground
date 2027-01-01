"""RetryPolicy 处理单次运行中的瞬时错误；默认 retry_on 会跳过部分异常类型，包括 TimeoutError。

执行链路：
1. run() 用 make_flaky() 造一个节点：前 2 次调用抛指定异常，第 3 次才返回 {"value": "ok"}。
2. 图只有 START -> call_api -> END，节点挂上 RetryPolicy 后 compile()，再 graph.invoke({})。
3. 节点抛错时，LangGraph 用 retry_on 判断要不要重试：
   - 默认策略对 ConnectionError 返回 True，所以会重试；
   - TimeoutError 是 OSError 子类，RuntimeError 也在默认排除列表里，所以默认不重试，第 1 次失败就结束。
4. 若决定重试，会按 initial_interval 等待后再调用同一节点；max_attempts 含首次调用。
   本实验 failures=2，所以最多要 3 次才能成功。
5. 五组对照：
   - ConnectionError + 默认 retry_on + max_attempts=3：第 1、2 次失败后重试，第 3 次成功。
   - TimeoutError + 默认 retry_on：不重试，尝试 1 次后失败。
   - RuntimeError + 默认 retry_on：不重试，尝试 1 次后失败。
   - TimeoutError + retry_on=TimeoutError + max_attempts=3：显式允许后，第 3 次成功。
   - TimeoutError + retry_on=TimeoutError + max_attempts=2：只允许 2 次，第 2 次仍失败，最终失败。
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy


class State(TypedDict, total=False):
    value: str


def make_flaky(exc_type, failures: int):
    calls = {"n": 0}

    def flaky(state: State):
        calls["n"] += 1
        if calls["n"] <= failures:
            raise exc_type(f"瞬时失败 #{calls['n']}")
        return {"value": "ok"}

    return flaky, calls


def run(label: str, exc_type, policy: RetryPolicy) -> None:
    node, calls = make_flaky(exc_type, failures=2)
    builder = StateGraph(State)
    builder.add_node("call_api", node, retry_policy=policy)
    builder.add_edge(START, "call_api")
    builder.add_edge("call_api", END)
    graph = builder.compile()
    try:
        result = graph.invoke({})
        outcome = f"成功，结果={result}"
    except Exception as exc:
        outcome = f"失败，异常={type(exc).__name__}"
    print(f"{label:<42} 尝试次数={calls['n']}, {outcome}")


print(
    "执行链路: invoke -> call_api 抛错 -> retry_on 判断是否重试"
    " -> 未超 max_attempts 则再次调用同一节点 -> 成功返回或最终失败"
)
fast = {"initial_interval": 0.01, "jitter": False}
run(
    "ConnectionError，默认 retry_on",
    ConnectionError,
    RetryPolicy(max_attempts=3, **fast),
)
run("TimeoutError，默认 retry_on", TimeoutError, RetryPolicy(max_attempts=3, **fast))
run("RuntimeError，默认 retry_on", RuntimeError, RetryPolicy(max_attempts=3, **fast))
run(
    "TimeoutError，retry_on=TimeoutError",
    TimeoutError,
    RetryPolicy(max_attempts=3, retry_on=TimeoutError, **fast),
)
run(
    "TimeoutError，max_attempts=2",
    TimeoutError,
    RetryPolicy(max_attempts=2, retry_on=TimeoutError, **fast),
)
