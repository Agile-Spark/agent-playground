"""interrupt() 会暂停节点；恢复时节点会从第一行重新开始执行。"""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

LOG: list = []


class State(TypedDict, total=False):
    decision: str


def review(state: State):
    LOG.append("interrupt 之前")  # 恢复时会再次执行
    answer = interrupt({"question": "是否批准退款 99？"})
    LOG.append("interrupt 之后")
    return {"decision": answer}


builder = StateGraph(State)
builder.add_node("review", review)
builder.add_edge(START, "review")
builder.add_edge("review", END)
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "t1"}}

paused = graph.invoke({}, config)
print("暂停时返回:", paused["__interrupt__"][0].value)
print("暂停后的日志:", LOG)
final = graph.invoke(Command(resume="已批准"), config)
print("最终状态:", final)
print("恢复后的日志:", LOG)
