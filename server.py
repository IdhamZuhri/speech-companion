"""Speech Companion server: browser chat <-> Ollama (text) <-> Kokoro (voice)."""
import asyncio
import base64
import logging
import os
import sys
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from llm import (BEGIN, CHECK_IN, SCENARIOS, LLMError, build_messages, build_recap_messages, complete_json,
                 embed, stream_reply)
from mentor.api import get_service, provide, router as mentor_router
from mentor.service import MentorService, create_service
from text import SentenceSplitter, clean_for_speech
from tts import DEFAULT_VOICE, MAX_PAUSE, PAUSE_RANGE, SPEED, SPEED_RANGE, TTS, clamp_settings

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("companion")
state: dict = {}


def keep_full_speed() -> None:
    """Stop Windows from throttling this process (EcoQoS) and give it a slight priority boost,
    so voice generation stays faster than playback even when the window is in the background."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    me = k32.GetCurrentProcess()
    state = PowerThrottling(1, 0x1, 0x0)  # control EXECUTION_SPEED, state off = never throttle
    k32.SetProcessInformation(me, 4, ctypes.byref(state), ctypes.sizeof(state))  # 4 = ProcessPowerThrottling
    k32.SetPriorityClass(me, 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")
    keep_full_speed()
    log.info("Loading Kokoro voice model...")
    state["tts"] = await asyncio.to_thread(TTS, ROOT / "models")
    log.info("Voice ready.")
    # The Mentor companion's memory. Only the Mentor mode uses it; if it can't open, the other modes still work.
    mentor = create_service(os.environ.get("MENTOR_DB") or ROOT / "data" / "mentor.db", complete_json, embed)
    state["mentor"] = mentor
    app.dependency_overrides[get_service] = provide(mentor)
    if mentor:
        await mentor.start()
    yield
    if mentor:
        await mentor.stop()
        mentor.store.close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.include_router(mentor_router)


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/voices")
async def voices():
    return {"voices": state["tts"].voices(), "default": DEFAULT_VOICE}


_samples: dict[str, bytes] = {}


@app.get("/api/sample/{voice}")
async def sample(voice: str):
    """A short greeting in the given voice, so the user can hear it before choosing."""
    tts: TTS = state["tts"]
    if voice not in tts.voices():
        raise HTTPException(404, "Unknown voice")
    if voice not in _samples:
        name = voice.split("_", 1)[-1].capitalize()
        _samples[voice] = await asyncio.to_thread(
            tts.synth_wav, f"Hi, I'm {name}. Let's have a conversation.", voice)
    return Response(_samples[voice], media_type="audio/wav")


@app.get("/api/options")
async def options():
    """Scenario list and voice-setting ranges for the settings UI."""
    return {
        "scenarios": [{"id": k, "name": v["name"], "desc": v["desc"]} for k, v in SCENARIOS.items()],
        "begin": BEGIN,
        "check_in": CHECK_IN,
        "speed": {"default": SPEED, "min": SPEED_RANGE[0], "max": SPEED_RANGE[1]},
        "pause": {"default": MAX_PAUSE, "min": PAUSE_RANGE[0], "max": PAUSE_RANGE[1]},
    }


class Connection:
    """One browser tab. Runs at most one reply ("turn") at a time."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.id = uuid.uuid4().hex  # identifies this tab's mentor session
        self.task: asyncio.Task | None = None
        self.lock = asyncio.Lock()

    async def send(self, msg: dict) -> None:
        async with self.lock:
            await self.ws.send_json(msg)

    def cancel(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
        self.task = None

    async def run_turn(self, turn: int, messages: list[dict], voice: str, speed: float, pause: float,
                       on_reply: Callable[[str], None] | None = None) -> None:
        """Stream one reply. on_reply gets the reply text (or what was said before a cancel)."""
        mentor: MentorService | None = state.get("mentor")
        if mentor:
            mentor.reply_started()  # the mentor's background learning waits while any reply runs
        said: list[str] = []
        try:
            await self._run_turn(turn, messages, voice, speed, pause, said)
        finally:
            if on_reply:
                on_reply("".join(said))
            if mentor:
                mentor.reply_finished()

    async def _run_turn(self, turn: int, messages: list[dict], voice: str, speed: float, pause: float,
                        said: list[str]) -> None:
        tts: TTS = state["tts"]
        sentences: asyncio.Queue[str | None] = asyncio.Queue()

        async def speaker() -> None:
            seq = 0
            while (sentence := await sentences.get()) is not None:
                spoken = clean_for_speech(sentence)
                if not any(c.isalnum() for c in spoken):
                    continue
                try:
                    started = time.perf_counter()
                    wav = await asyncio.to_thread(tts.synth_wav, spoken, voice, speed, pause)
                    took = time.perf_counter() - started
                except Exception:  # one bad sentence must not kill the reply
                    log.exception("TTS failed for %r", spoken)
                    continue
                audio_s = (len(wav) - 44) / (2 * 24000)  # 16-bit mono WAV at 24 kHz
                if took > audio_s * 0.8:
                    log.warning("Voice is generating slowly (%.1fs for %.1fs of speech) - "
                                "expect pauses. Is the PC busy or in power-saving mode?", took, audio_s)
                await self.send({"type": "audio", "turn": turn, "seq": seq,
                                 "wav": base64.b64encode(wav).decode()})
                seq += 1

        speaker_task = asyncio.create_task(speaker())
        splitter = SentenceSplitter()
        try:
            async for token in stream_reply(messages):
                said.append(token)
                await self.send({"type": "token", "turn": turn, "text": token})
                for s in splitter.feed(token):
                    sentences.put_nowait(s)
            for s in splitter.flush():
                sentences.put_nowait(s)
            sentences.put_nowait(None)
            await speaker_task
            await self.send({"type": "done", "turn": turn})
        except LLMError as e:
            speaker_task.cancel()
            await self.send({"type": "error", "turn": turn, "message": str(e)})
        except asyncio.CancelledError:
            speaker_task.cancel()
            raise


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    conn = Connection(ws)
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") in ("chat", "recap"):
                mode, history = msg.get("mode", "practice"), msg.get("history") or []
                on_reply = None
                if msg["type"] == "recap":
                    messages = build_recap_messages(mode, history)
                elif mode == "mentor":
                    mentor: MentorService | None = state.get("mentor")
                    if mentor is None:
                        await conn.send({"type": "error", "turn": int(msg.get("turn", 0)),
                                         "message": "Mentor memory is unavailable. Check data/mentor.db and the "
                                                    "server window for details."})
                        continue
                    messages = await mentor.prepare_turn(conn.id, history)
                    on_reply = lambda text, cid=conn.id: mentor.record_reply(cid, text)
                else:
                    correction, scenario = msg.get("correction"), msg.get("scenario")
                    messages = build_messages(mode, history,
                                              correction if isinstance(correction, str) else "gentle",
                                              scenario if isinstance(scenario, str) else None)
                speed, pause = clamp_settings(msg.get("speed", SPEED), msg.get("pause", MAX_PAUSE))
                conn.cancel()
                conn.task = asyncio.create_task(conn.run_turn(
                    int(msg.get("turn", 0)), messages, msg.get("voice", DEFAULT_VOICE), speed, pause, on_reply,
                ))
            elif msg.get("type") == "stop":
                conn.cancel()
            elif msg.get("type") == "end_session" and state.get("mentor"):
                state["mentor"].end(conn.id)
    except WebSocketDisconnect:
        conn.cancel()
    finally:
        if state.get("mentor"):
            state["mentor"].end(conn.id)
