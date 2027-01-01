"""一个本地的 OpenAI 兼容服务，可脚本化地模拟延迟、错误状态码和流式卡住。

用来测量模型提供方异常时，一次模型调用最长会耗多久。只使用标准库；服务绑定在
127.0.0.1，不会接触真实凭证。
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class LatencyServer:
    """行为开关（全部可选）：

    delay            每次请求在应答前等待的秒数
    fail_first       前 N 次请求使用的 (status, headers) 列表，之后返回 200
    always_status    每次请求都返回这个状态码（响应头来自 always_headers）
    stream_chunks    流式回复中内容分片的数量
    stream_interval  流式分片之间的间隔秒数
    stall_after      发送这么多分片后停止（None 表示永不卡住）
    stall_seconds    卡住持续多久后流才会恢复
    """

    def __init__(
        self,
        delay=0.0,
        fail_first=(),
        always_status=None,
        always_headers=None,
        stream_chunks=5,
        stream_interval=0.0,
        stall_after=None,
        stall_seconds=0.0,
    ):
        self.delay = delay
        self.fail_first = list(fail_first)
        self.always_status = always_status
        self.always_headers = dict(always_headers or {})
        self.stream_chunks = stream_chunks
        self.stream_interval = stream_interval
        self.stall_after = stall_after
        self.stall_seconds = stall_seconds
        self.count = 0
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # 保持 stdout 干净
                pass

            def do_POST(self):
                try:
                    self._handle()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # 客户端已放弃（超时或取消）
                except Exception as exc:  # 这个假服务自己的 bug 必须表现为可读的 500
                    self._json(
                        500, {"error": {"message": f"latency server bug: {exc!r}"}}
                    )

            def _handle(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                with outer._lock:
                    outer.count += 1
                    seen = outer.count
                if outer.delay:
                    time.sleep(outer.delay)
                if outer.always_status is not None:
                    return self._error(outer.always_status, outer.always_headers)
                if seen <= len(outer.fail_first):
                    status, headers = outer.fail_first[seen - 1]
                    return self._error(status, headers)
                if body.get("stream"):
                    return self._stream()
                return self._json(
                    200,
                    {
                        "id": "c1",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "fake-model",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "total_tokens": 2,
                        },
                    },
                )

            def _error(self, status, headers):
                self._json(
                    status,
                    {
                        "error": {
                            "message": f"scripted status {status}",
                            "type": "scripted",
                        }
                    },
                    headers,
                )

            def _json(self, status, payload, headers=None):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)

            def _stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for index in range(outer.stream_chunks):
                    if outer.stall_after is not None and index == outer.stall_after:
                        time.sleep(outer.stall_seconds)
                    chunk = {
                        "id": "c1",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "fake-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": f"w{index} "},
                                "finish_reason": None,
                            }
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    time.sleep(outer.stream_interval)
                done = {
                    "id": "c1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "fake-model",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(done)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
