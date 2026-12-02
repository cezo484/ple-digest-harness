import asyncio
import base64
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import harness


class FakeWS:
    """Minimal evaluator stand-in: answers protocol requests, records frames."""

    def __init__(self, task):
        self.task = task
        self.sent = []
        self.files = {}
        self._queue = asyncio.Queue()
        self._queue.put_nowait(json.dumps(task))

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def recv(self):
        return await self._queue.get()

    async def send(self, raw):
        msg = json.loads(raw)
        self.sent.append(msg)
        if msg.get("type") == "exec":
            await self._queue.put(json.dumps({"type": "result", "id": msg["id"], "exit_code": 0, "output": "file.txt", "truncated": False, "timed_out": False}))
        elif msg.get("type") == "write_file":
            self.files[msg["path"]] = base64.b64decode(msg["content_b64"])
            await self._queue.put(json.dumps({"type": "result", "id": msg["id"], "ok": True, "size": len(self.files[msg["path"]])}))
        elif msg.get("type") == "done":
            await self._queue.put(None)


def make_task():
    return {
        "type": "task",
        "protocol": 1,
        "session": "test",
        "instruction": "Write /app/hello.txt containing hello.",
        "workdir": "/app",
        "limits": {"agent_timeout_sec": 600, "exec_timeout_sec": 600, "max_output_bytes": 100000, "max_write_bytes": 10000000},
        "mcp_servers": [],
    }


def test_smoke_without_model_writes_hello_and_done(monkeypatch):
    monkeypatch.delenv("MODEL_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    ws = FakeWS(make_task())
    asyncio.run(harness.solve(ws, make_task()))
    assert ws.files["/app/hello.txt"].startswith(b"hello")
    done = [m for m in ws.sent if m.get("type") == "done"]
    assert done and done[0]["final_message"]


def test_agent_loop_executes_tool_calls(monkeypatch):
    monkeypatch.setenv("MODEL_BASE_URL", "http://model.test/v1")
    calls = {"n": 0}

    async def fake_chat(self, messages, tools):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "/app/hello.txt", "content": "hello"})}}
                ]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Wrote /app/hello.txt."}}], "usage": {"prompt_tokens": 12, "completion_tokens": 4}}

    monkeypatch.setattr(harness.ModelClient, "chat", fake_chat)
    ws = FakeWS(make_task())
    asyncio.run(harness.solve(ws, make_task()))
    assert ws.files["/app/hello.txt"] == b"hello"
    usage = [m for m in ws.sent if m.get("type") == "usage"]
    assert usage and usage[0]["input_tokens"] == 10
    done = [m for m in ws.sent if m.get("type") == "done"]
    assert done[0]["final_message"] == "Wrote /app/hello.txt."


def test_truncate_keeps_head_and_tail():
    text = "a" * 100 + "b" * 100
    out = harness.truncate(text, 50)
    assert out.startswith("a") and out.endswith("b") and "truncated" in out


def test_compact_shrinks_long_history():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    messages += [{"role": "user", "content": "x" * 50000} for _ in range(10)]
    out = harness.compact(messages)
    assert len(out) < len(messages)
    assert out[0]["role"] == "system"
