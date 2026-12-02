"""WebSocket entrypoint for the PLE serve protocol (version 1)."""

import asyncio
import json
import os

import websockets

import harness


async def session(ws):
    raw = await ws.recv()
    task = json.loads(raw)
    await harness.solve(ws, task)


async def main():
    port = int(os.environ["PORT"])
    async with websockets.serve(
        session, "0.0.0.0", port, max_size=harness.MAX_FRAME, ping_interval=None
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
