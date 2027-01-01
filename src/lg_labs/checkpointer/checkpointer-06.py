"""查看 checkpoint 历史，再从更早的 checkpoint 重放（副作用会再次执行）。"""

from langgraph.checkpoint.memory import InMemorySaver

from lg_labs.order_flow import LEDGER, build

graph = build(InMemorySaver())
config = {"configurable": {"thread_id": "order-A1"}}
graph.invoke({"order_id": "A1"}, config)

history = list(graph.get_state_history(config))  # 最新的在前
print("checkpoints（从旧到新）:")
for snap in reversed(history):
    print(f"  step={snap.metadata['step']:>2} next={snap.next} values={snap.values}")

before_ship = next(s for s in history if s.next == ("ship",))
LEDGER.clear()
graph.invoke(None, before_ship.config)
print("从 'ship' 执行前的 checkpoint 重放:", LEDGER)
