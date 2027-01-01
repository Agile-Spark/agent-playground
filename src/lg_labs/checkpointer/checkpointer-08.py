"""配置错误会让恢复静默失败，或直接报错。"""

from langgraph.checkpoint.memory import InMemorySaver

from lg_labs.order_flow import FAIL, LEDGER, build


def show(label: str, fn) -> None:
    try:
        print(f"{label}: {fn()}")
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {str(exc).splitlines()[0]}")


print("1) 图在没有 checkpointer 的情况下编译")
plain = build()
show("  get_state", lambda: plain.get_state({"configurable": {"thread_id": "t"}}))

print("2) 有 checkpointer，但 config 里没有 thread_id")
saved = build(InMemorySaver())
show("  invoke", lambda: saved.invoke({"order_id": "A1"}))

print("3) 用不同的 thread_id 恢复，会开启一次新运行")
FAIL["ship"] = 1
saved = build(InMemorySaver())
show(
    "  首次运行（thread order-A1）",
    lambda: saved.invoke(
        {"order_id": "A1"}, {"configurable": {"thread_id": "order-A1"}}
    ),
)
FAIL["ship"] = 0
show(
    "  在 thread order-A1-retry 上恢复",
    lambda: saved.invoke(None, {"configurable": {"thread_id": "order-A1-retry"}}),
)
show(
    "  在 thread order-A1-retry 上重新传入输入",
    lambda: saved.invoke(
        {"order_id": "A1"}, {"configurable": {"thread_id": "order-A1-retry"}}
    ),
)
print("  账本:", LEDGER)
