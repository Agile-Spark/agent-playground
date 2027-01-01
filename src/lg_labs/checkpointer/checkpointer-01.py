"""Crash in the middle of the flow: without a checkpointer vs. with one."""

from langgraph.checkpoint.memory import InMemorySaver

from lg_labs.order_flow import FAIL, LEDGER, build


def attempt(graph, payload, config=None):
    try:
        graph.invoke(payload, config)
        return "ok"
    except RuntimeError as exc:
        return f"crashed: {exc}"


print("A) 无 checkpointer：重试会从头开始")
FAIL["ship"] = 1
graph = build()
print("  第 1 次运行:", attempt(graph, {"order_id": "A1"}))
print("  第 2 次运行:", attempt(graph, {"order_id": "A1"}))
print("  账本:", LEDGER)

print("B) 有 checkpointer：恢复时从失败节点继续")
LEDGER.clear()
FAIL["ship"] = 1
graph = build(InMemorySaver())
config = {"configurable": {"thread_id": "order-A1"}}
print("  第 1 次运行:", attempt(graph, {"order_id": "A1"}, config))
snapshot = graph.get_state(config)
print("  已保存状态:", snapshot.values, "| 下一步:", snapshot.next)
print("  恢复:", attempt(graph, None, config))
print("  账本:", LEDGER)
print("  最终状态:", graph.get_state(config).values)
