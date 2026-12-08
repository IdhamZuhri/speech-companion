r"""End-to-end check of the Mentor's memory against a running server (not part of the test suite).

Usage: .venv\Scripts\python scripts\mentor_smoke.py [port]
Run the server with MENTOR_DB pointing at a scratch file so your real memory is never touched.
"""
import asyncio
import json
import sys
import time

import httpx
import websockets

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
TURNS = ["I want to get fit but I keep skipping the gym.", "I'll go three times next week, promise."]


async def chat() -> None:
    history: list[dict] = []
    async with websockets.connect(f"ws://127.0.0.1:{PORT}/ws", max_size=None) as ws:
        for turn, text in enumerate(TURNS, start=1):
            history.append({"role": "user", "content": text})
            await ws.send(json.dumps({"type": "chat", "turn": turn, "mode": "mentor", "history": history}))
            reply = ""
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("turn") != turn:
                    continue
                if msg["type"] == "token":
                    reply += msg["text"]
                elif msg["type"] == "error":
                    raise SystemExit(f"Server error: {msg['message']}")
                elif msg["type"] == "done":
                    break
            print(f"You:    {text}\nMentor: {reply.strip()}\n")
            history.append({"role": "assistant", "content": reply})
        await ws.send(json.dumps({"type": "end_session"}))


def learned() -> tuple[list, list, list]:
    base = f"http://127.0.0.1:{PORT}/api/mentor"
    return (httpx.get(f"{base}/growth").json(), httpx.get(f"{base}/commitments?status=open").json(),
            httpx.get(f"{base}/notes").json())


def main() -> int:
    before = [len(x) for x in learned()]
    asyncio.run(chat())
    deadline = time.time() + 90
    while time.time() < deadline:
        growth, commitments, notes = learned()
        if [len(growth), len(commitments), len(notes)] != before and len(notes) > before[2]:
            break
        time.sleep(2)
    growth, commitments, notes = learned()
    print("Growth:     ", [g["title"] for g in growth])
    print("Commitments:", [c["text"] for c in commitments])
    print("Notes:      ", [n["text"] for n in notes][:6])
    ok = len(notes) > before[2]  # every processed session leaves at least a summary note
    print("PASS" if ok else "FAIL: the session was not learned from")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
