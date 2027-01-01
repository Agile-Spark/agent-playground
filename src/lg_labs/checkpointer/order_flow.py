"""一个带可见副作用的三步订单工作流，供恢复实验共用。

每次副作用都会追加到 LEDGER，方便实验展示实际执行了什么、执行了多少次。
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

LEDGER: list = []  # one entry per executed side effect
FAIL = {"ship": 0}  # node name -> remaining number of simulated crashes


class State(TypedDict, total=False):
    order_id: str
    charged: bool
    shipped: bool
    notified: bool


def charge(state: State):
    LEDGER.append(f"扣款 {state['order_id']}")
    return {"charged": True}


def ship(state: State):
    if FAIL["ship"] > 0:
        FAIL["ship"] -= 1
        raise RuntimeError("carrier API timeout")
    LEDGER.append(f"发货 {state['order_id']}")
    return {"shipped": True}


def notify(state: State):
    LEDGER.append(f"通知 {state['order_id']}")
    return {"notified": True}


def build(checkpointer=None):
    builder = StateGraph(State)
    for name, fn in [("charge", charge), ("ship", ship), ("notify", notify)]:
        builder.add_node(name, fn)
    builder.add_edge(START, "charge")
    builder.add_edge("charge", "ship")
    builder.add_edge("ship", "notify")
    builder.add_edge("notify", END)
    return builder.compile(checkpointer=checkpointer)
