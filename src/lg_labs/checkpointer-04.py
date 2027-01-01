"""checkpoint 只保存已完成的节点，不会保存做到一半的节点：副作用要用幂等键保护。"""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

PAYMENT_PROVIDER: dict = {}  # 幂等键 -> 金额；用来模拟真实支付接口
CALLS = {"count": 0}


class State(TypedDict, total=False):
    order_id: str
    receipt: str


def charge_naive(state: State):
    CALLS["count"] += 1
    PAYMENT_PROVIDER[f"naive-{CALLS['count']}"] = 99  # 每次调用都会生成一笔新扣款
    if CALLS["count"] == 1:
        raise TimeoutError("扣款已成功，但响应丢失")
    return {"receipt": "ok"}


def charge_idempotent(state: State):
    CALLS["count"] += 1
    PAYMENT_PROVIDER[f"order-{state['order_id']}"] = 99  # 同一幂等键：支付方会去重
    if CALLS["count"] == 1:
        raise TimeoutError("扣款已成功，但响应丢失")
    return {"receipt": "ok"}


def run(node, label: str) -> None:
    PAYMENT_PROVIDER.clear()
    CALLS["count"] = 0
    builder = StateGraph(State)
    builder.add_node("charge", node)
    builder.add_edge(START, "charge")
    builder.add_edge("charge", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": label}}
    try:
        graph.invoke({"order_id": "A1"}, config)
    except TimeoutError:
        graph.invoke(None, config)  # 恢复时会重新执行失败的那个节点
    print(
        f"{label}: 节点执行了 {CALLS['count']} 次，支付方扣款笔数 = {len(PAYMENT_PROVIDER)}"
    )


run(charge_naive, "naive")
run(charge_idempotent, "idempotent")
