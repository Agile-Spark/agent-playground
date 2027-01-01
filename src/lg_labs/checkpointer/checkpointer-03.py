"""Pending writes：并行节点中有一个失败时，已经完成的兄弟节点在恢复时不会重新执行。"""

import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

CALLS = {"fast": 0, "flaky": 0}


class State(TypedDict, total=False):
    results: Annotated[list, operator.add]


def fast(state: State):
    CALLS["fast"] += 1
    return {"results": ["fast"]}


def flaky(state: State):
    CALLS["flaky"] += 1
    if CALLS["flaky"] == 1:
        raise RuntimeError(f"CALLS['flaky']={CALLS['flaky']} upstream 503")
    return {"results": ["flaky"]}


builder = StateGraph(State)
builder.add_node("fast", fast)
builder.add_node("flaky", flaky)
builder.add_node("join", lambda state: {})
builder.add_edge(START, "fast")
builder.add_edge(START, "flaky")
builder.add_edge("fast", "join")
builder.add_edge("flaky", "join")
builder.add_edge("join", END)
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "t1"}}


try:
    graph.invoke({"results": []}, config)
except RuntimeError as exc:
    print("第 1 次运行崩溃:", exc)
result = graph.invoke(None, config)
print("恢复结果:", sorted(result["results"]))
print("调用次数:", CALLS)
