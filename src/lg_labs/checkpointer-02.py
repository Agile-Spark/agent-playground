"""进程整体退出后仍可恢复：SQLite checkpointer 能扛过重启。

不带参数运行时，本脚本作为编排器：会把自己拉起两次，作为独立的操作系统进程
（先 "crash" 再 "resume"），二者共享同一个 SQLite 文件。
"""

import subprocess
import sys
from pathlib import Path

CONFIG = {"configurable": {"thread_id": "order-A1"}}


def worker(phase: str, db: str) -> None:
    from langgraph.checkpoint.sqlite import SqliteSaver

    from lg_labs.order_flow import FAIL, LEDGER, build

    FAIL["ship"] = 1 if phase == "crash" else 0
    with SqliteSaver.from_conn_string(db) as saver:
        saver.setup()  # 首次打开时建表，否则 SELECT 会报 no such table
        # 把恢复的进程信息打印出来
        print(
            f"saver: {saver.conn.execute('SELECT thread_id FROM checkpoints').fetchall()}"
        )
        graph = build(saver)
        try:
            graph.invoke({"order_id": "A1"} if phase == "crash" else None, CONFIG)
            print(f"[{phase}] 已完成，状态={graph.get_state(CONFIG).values}")
        except RuntimeError as exc:
            print(f"[{phase}] 崩溃: {exc}; 下一步={graph.get_state(CONFIG).next}")
    print(f"[{phase}] 本进程中的副作用: {LEDGER}")


def main() -> None:
    db_dir = Path.cwd() / "db"
    db_dir.mkdir(exist_ok=True)
    db_path = db_dir / "checkpoints.sqlite"
    # 每次从干净库开始，避免上次运行留下的 checkpoint 干扰演示
    for leftover in db_dir.glob("checkpoints.sqlite*"):
        leftover.unlink()
    db = str(db_path)
    print(f"db: {db}")
    for phase in ("crash", "resume"):
        proc = subprocess.run(
            [sys.executable, __file__, phase, db],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.returncode != 0:
            if proc.stderr:
                print(proc.stderr, end="", file=sys.stderr)
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(sys.argv[1], sys.argv[2])
    else:
        main()
