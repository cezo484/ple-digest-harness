"""PLE harness: a cost-aware engineering agent over the serve protocol (v1).

Design notes (see README.md and writeup.md):
- Document digest first: before the model spends tokens exploring, the harness
  inventories the task files and extracts a compact text digest, so the model
  reads project numbers instead of assuming typical values.
- Budget discipline: the session deadline is clamped to the task limit, a
  wrap-up notice is injected at WRAPUP_FRACTION of the budget, and model
  calls stop early enough to always send `done` with a summary.
- Cost control: reasoning effort is configurable, tool output fed back to the
  model is truncated head+tail, and long histories are compacted.
- Robustness: model calls retry 429/5xx/timeouts with backoff (never 400
  unchanged), usage is reported per call, and a `cancel` frame ends the task
  with the best summary so far.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time

import httpx

MAX_FRAME = 16 * 2**20
TOOL_OUTPUT_CHARS = 24000
COMPACT_AT_CHARS = 240000

SYSTEM_PROMPT = """You are an engineering agent solving a real project task in an isolated container.
You act only through the tools provided: exec (bash in the task workdir), read_file, write_file, and http (task MCP servers).

Working rules:
1. Read the task documents before calculating. Never assume a typical value when the project files state a number; find the number.
2. Show your work in files, not just in chat: write calculations as runnable scripts or spreadsheets where practical, and keep units explicit in every quantity.
3. Write deliverables early at the exact paths the task declares, then improve them. A partial deliverable on disk beats a perfect plan in your head.
4. Verify: re-read your deliverables, re-run your calculations, and check constraints (codes, limits, geometry) before finishing.
5. Prefer plain-text or Office/PDF deliverable formats the graders can extract directly.
6. When you are done, reply with a short summary of what you produced and where each file lives. Do not call tools in that final reply.
"""


class Cancelled(Exception):
    pass


class TaskBridge:
    """One evaluator connection: send protocol requests, await matching results."""

    def __init__(self, ws):
        self.ws = ws
        self._n = 0
        self._pending: dict[str, asyncio.Future] = {}
        self._reader = asyncio.create_task(self._read_loop())

    async def _read_loop(self):
        try:
            async for raw in self.ws:
                try:
                    msg = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                if msg.get("type") == "cancel":
                    for fut in self._pending.values():
                        if not fut.done():
                            fut.set_exception(Cancelled())
                    self._pending.clear()
                    continue
                if msg.get("type") == "result":
                    fut = self._pending.pop(str(msg.get("id")), None)
                    if fut and not fut.done():
                        fut.set_result(msg)
        except Exception:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(Cancelled())
            self._pending.clear()

    async def call(self, request: dict) -> dict:
        self._n += 1
        rid = str(self._n)
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self.ws.send(json.dumps({**request, "id": rid}))
        return await fut

    async def send(self, message: dict) -> None:
        await self.ws.send(json.dumps(message))

    async def exec(self, command: str, timeout_sec: int = 300) -> dict:
        return await self.call({"type": "exec", "command": command, "timeout_sec": timeout_sec})

    async def read_file(self, path: str) -> dict:
        return await self.call({"type": "read_file", "path": path})

    async def write_file(self, path: str, content: bytes, append: bool = False) -> dict:
        return await self.call(
            {
                "type": "write_file",
                "path": path,
                "content_b64": base64.b64encode(content).decode(),
                "append": append,
            }
        )

    async def http(self, method: str, url: str, headers: dict | None = None, body: bytes = b"") -> dict:
        return await self.call(
            {
                "type": "http",
                "method": method,
                "url": url,
                "headers": headers or {},
                "body_b64": base64.b64encode(body).decode(),
            }
        )

    def close(self):
        self._reader.cancel()


def truncate(text: str, limit: int = TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return text[:head] + f"\n... [truncated {len(text) - limit} chars] ...\n" + text[-tail:]


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "Run a bash command in the task container workdir. Each call is a fresh subshell; file changes persist, cd/env do not.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer", "default": 300},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the task container (max 10 MB).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file in the task container; parent directories are created.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean", "default": False},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http",
            "description": "Send an HTTP request to one of the task's MCP server URLs (JSON-RPC POST for MCP).",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "default": "POST"},
                    "url": {"type": "string"},
                    "headers": {"type": "object"},
                    "body": {"type": "string"},
                },
                "required": ["url"],
            },
        },
    },
]


class ModelClient:
    """OpenAI-compatible Chat Completions client for the injected gateway."""

    def __init__(self):
        self.base_url = (os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        self.api_key = os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.model = os.environ.get("MODEL_NAME") or "gemini-3.8-flash"
        self.reasoning_effort = os.environ.get("REASONING_EFFORT", "medium")
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(1800.0, connect=30.0), proxy=proxy, trust_env=False
        )

    @property
    def available(self) -> bool:
        return bool(self.base_url)

    async def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 32000,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        delay = 2.0
        last_error = None
        for _ in range(6):
            try:
                resp = await self._client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            except httpx.HTTPError as exc:
                last_error = exc
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60.0)
                continue
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 400:
                raise RuntimeError(f"model gateway 400: {resp.text[:500]}")
            last_error = RuntimeError(f"model gateway {resp.status_code}: {resp.text[:300]}")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)
        raise RuntimeError(f"model call failed after retries: {last_error}")


DIGEST_COMMAND = r"""
python3 - <<'PY'
import os, pathlib
root = pathlib.Path('.')
files = []
for p in sorted(root.rglob('*')):
    if p.is_file():
        try:
            files.append((str(p), p.stat().st_size))
        except OSError:
            pass
print(f"FILES: {len(files)}")
for path, size in files[:200]:
    print(f"{size:>10}  {path}")
text_ext = {'.md', '.txt', '.csv', '.json', '.yaml', '.yml', '.py', '.xml', '.html'}
shown = 0
for path, size in files:
    if pathlib.Path(path).suffix.lower() in text_ext and size <= 200000 and shown < 12:
        print(f"\n===== {path} =====")
        try:
            print(pathlib.Path(path).read_text(errors='replace')[:4000])
        except OSError as exc:
            print(f"(unreadable: {exc})")
        shown += 1
PY
"""


async def run_tool(bridge: TaskBridge, name: str, args: dict) -> str:
    if name == "exec":
        result = await bridge.exec(str(args.get("command", "")), int(args.get("timeout_sec") or 300))
        out = result.get("output") or result.get("error") or ""
        return truncate(f"exit_code={result.get('exit_code')} timed_out={result.get('timed_out')}\n{out}")
    if name == "read_file":
        result = await bridge.read_file(str(args.get("path", "")))
        if not result.get("ok"):
            return f"read_file failed: {result.get('error', 'unknown error')}"
        raw = base64.b64decode(result.get("content_b64") or "")
        return truncate(raw.decode("utf-8", errors="replace"))
    if name == "write_file":
        content = str(args.get("content", "")).encode()
        result = await bridge.write_file(str(args.get("path", "")), content, bool(args.get("append")))
        if not result.get("ok"):
            return f"write_file failed: {result.get('error', 'unknown error')}"
        return f"wrote {result.get('size')} bytes to {args.get('path')}"
    if name == "http":
        result = await bridge.http(
            str(args.get("method") or "POST"),
            str(args.get("url", "")),
            args.get("headers") or {},
            str(args.get("body") or "").encode(),
        )
        if not result.get("ok"):
            return f"http failed: {result.get('error', 'unknown error')}"
        raw = base64.b64decode(result.get("body_b64") or "")
        return truncate(f"status={result.get('status')}\n{raw.decode('utf-8', errors='replace')}")
    return f"unknown tool: {name}"


def compact(messages: list[dict]) -> list[dict]:
    """Keep the system prompt, the task, and the most recent turns."""
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= COMPACT_AT_CHARS or len(messages) <= 6:
        return messages
    head = messages[:2]
    tail = messages[-8:]
    note = {
        "role": "user",
        "content": "[Earlier turns were compacted to save context. Files already written in the container persist; re-read a file if you need its exact content.]",
    }
    return head + [note] + tail


async def solve(ws, task: dict) -> None:
    bridge = TaskBridge(ws)
    started = time.monotonic()
    limits = task.get("limits") or {}
    budget = limits.get("agent_timeout_sec")
    deadline = started + float(budget) if budget else None
    wrapup_fraction = float(os.environ.get("WRAPUP_FRACTION", "0.8"))
    max_turns = int(os.environ.get("MAX_TURNS", "300"))
    summary = "Task ended before any deliverable was produced."
    model = ModelClient()
    try:
        if not model.available:
            # Smoke-test safety net: still satisfy the write+done contract.
            await bridge.write_file("/app/hello.txt", b"hello from ple-digest-harness\n")
            summary = "Wrote /app/hello.txt (no model endpoint configured)."
            return
        digest = ""
        try:
            listing = await bridge.exec(DIGEST_COMMAND, 120)
            digest = truncate(listing.get("output") or "", 30000)
        except Cancelled:
            raise
        except Exception as exc:  # digest is best-effort
            digest = f"(digest failed: {exc})"
        mcp_note = ""
        if task.get("mcp_servers"):
            mcp_note = "\nTask MCP servers: " + json.dumps(task["mcp_servers"])
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Task:\n{task.get('instruction', '')}\n\nWorkdir: {task.get('workdir', '/app')}{mcp_note}\n\nProject digest (file inventory and text excerpts):\n{digest}",
            },
        ]
        wrapup_sent = False
        for _turn in range(max_turns):
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 20:
                    break
                if not wrapup_sent and budget and (time.monotonic() - started) >= wrapup_fraction * float(budget):
                    messages.append(
                        {
                            "role": "user",
                            "content": "Time check: most of the budget is used. Stop exploring, finish and verify the deliverables already started, then reply with your final summary.",
                        }
                    )
                    wrapup_sent = True
            messages = compact(messages)
            response = await model.chat(messages, TOOLS)
            usage = response.get("usage") or {}
            await bridge.send(
                {
                    "type": "usage",
                    "model": model.model,
                    "input_tokens": int(usage.get("prompt_tokens") or 0),
                    "output_tokens": int(usage.get("completion_tokens") or 0),
                    "cache_read_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                }
            )
            choice = (response.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            tool_calls = message.get("tool_calls") or []
            messages.append(message)
            if not tool_calls:
                summary = (message.get("content") or summary).strip() or summary
                break
            for call in tool_calls:
                fn = (call.get("function") or {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                output = await run_tool(bridge, fn.get("name", ""), args)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": output})
    except Cancelled:
        summary = "Time ran out. Deliverables written so far remain in the task container."
    except Exception as exc:
        summary = f"Harness stopped early ({exc}). Deliverables written so far remain in the task container."
    finally:
        try:
            await bridge.send({"type": "done", "final_message": summary})
        finally:
            bridge.close()
