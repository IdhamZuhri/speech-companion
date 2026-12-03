# Speech Companion — Design

Date: 2026-12-03
Status: Draft, awaiting approval

## 1. Intent

A local, free, voice-first companion for two things:

1. **Speaking practice** in English: talk to it, get gentle corrections and a follow-up question that keeps you talking.
2. **Thinking out loud**: talk through an idea, and have it reflect the idea back and ask probing questions.

You speak → OpenWhispr turns speech into text and types it into the app → the app sends it to the local LLM → the reply shows up as a chat bubble **and** is read aloud.

Everything runs on this laptop. No paid services, no cloud.

## 2. Goals, non-goals, anti-goals

**Goals**
- Conversation that feels natural: the reply starts being spoken within about 2 seconds of the message being sent.
- Two modes you can switch between in the UI: *Speaking practice* and *Thinking out loud*.
- Chat UI with alternating user/assistant bubbles, similar to a normal chat app.
- Fully local: Ollama (`qwen3.5:4b`) for replies, Kokoro for the voice.

**Non-goals (for now)**
- Built-in speech-to-text. OpenWhispr already handles it, and the app just receives typed text.
- Languages other than English.
- Saving conversation history between sessions, user accounts, or mobile use.
- Voice cloning or custom voices.

**Anti-goals (would be a failure even if it "works")**
- Long, lecture-style replies. These are spoken replies, so they must be short (2–4 sentences).
- Corrections that are harsh or that interrupt the flow (practice mode should encourage, not grade).
- Reading markdown symbols, emoji or lists aloud.
- Waiting for the full reply before any audio plays.

## 3. Constraints (from what's installed)

- Windows 11, Python 3.12.10, Node 24 (Node isn't needed).
- Ollama installed with `qwen3.5:4b` (3.3 GB). The Ollama API is at `http://localhost:11434`.
- GPU: RTX 4050 Laptop, 6 GB VRAM, mostly used by Qwen. **Kokoro runs on the CPU.**
- OpenWhispr inserts the transcribed text into whatever text box has focus, usually via a paste.

## 4. Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| **Local web app**: Python server plus a browser chat page | Least code, easy to change, and browsers handle audio playback well | **Chosen** |
| Desktop app (Electron/Tauri) | Feels like a native app, but roughly twice the work. Could wrap the web app later | Rejected for now |
| Terminal script | Simplest, but no chat bubbles | Rejected: doesn't meet the chat requirement |

**Voice engine:** Kokoro (82M parameters, Apache 2.0, faster than real time on a CPU, natural English voices) was chosen over Piper (faster but more robotic) and XTTS/Chatterbox (too heavy to run alongside Qwen on this GPU). Kokoro is used through the **`kokoro-onnx`** package, which runs on ONNX Runtime with no PyTorch install (my call: a much smaller install on Windows).

## 5. Design

### 5.1 Architecture

```
 ┌───────────────┐  types text   ┌──────────────────────────┐
 │  OpenWhispr   │ ────────────▶ │  Browser chat page       │
 │ (Parakeet +   │               │  (index.html + app.js)   │
 │  Qwen cleanup)│               │  - bubbles, mode switch  │
 └───────────────┘               │  - audio queue player    │
                                 └────────────┬─────────────┘
                                   WebSocket  │ /ws
                                 ┌────────────▼─────────────┐
                                 │  Python server (FastAPI) │
                                 │  - prompt per mode       │
                                 │  - sentence splitter     │
                                 │  - Kokoro TTS (CPU)      │
                                 └────────────┬─────────────┘
                                   HTTP stream│
                                 ┌────────────▼─────────────┐
                                 │  Ollama qwen3.5:4b       │
                                 │  (think: false)          │
                                 └──────────────────────────┘
```

### 5.2 One conversational turn

1. OpenWhispr pastes the text into the chat box.
2. **Auto-send** (decided): the page sends the message once it detects that a paste has finished. It waits about 800 ms with no further changes, so a multi-part paste isn't cut off. Manual typing still sends with Enter (my call: so typing by hand doesn't get sent halfway through a word). If OpenWhispr types by simulated keystrokes instead of a paste, the page also treats a burst of more than ~15 characters arriving within 100 ms as dictation and auto-sends it the same way (my call: covers both insertion methods without a setting).
3. The browser sends `{mode, history}` to the server over the WebSocket.
4. The server calls Ollama `/api/chat` with `stream: true` and **`think: false`** (decided), using a system prompt for the selected mode.
5. As tokens arrive, the server forwards them to the browser, which grows the assistant bubble live.
6. The server collects tokens into sentences. Each complete sentence is cleaned (markdown, emoji and list markers removed), converted to speech with Kokoro, and sent to the browser as a numbered audio chunk (WAV, base64).
7. The browser plays the audio chunks in order, one after another, so speech starts after the first sentence.

**Interruption** (my call): sending a new message, or pressing a Stop button, stops the current audio, clears the queue, and cancels the in-flight reply on the server.

### 5.3 Modes (system prompts)

Both prompts tell the model: reply in plain spoken English, 2–4 short sentences, no markdown, no lists, no emoji.

- **Speaking practice** (decided): respond naturally to what was said. If there was a notable grammar or word-choice mistake, give **one** gentle correction ("A more natural way to say that is …"). Always end with a follow-up question to keep the user talking. Ignore small disfluencies that come from speech-to-text.
- **Thinking out loud** (decided): briefly reflect the idea back in your own words, then ask one probing question (an assumption, a consequence, or a missing piece). Don't hand over solutions unless asked.

Switching modes takes effect from the next message (my call). The history is kept.

### 5.4 UI

```
┌──────────────────────────────────────────────┐
│ Speech Companion   [Practice | Think aloud]  │
│                          Voice: [af_heart ▾] │
├──────────────────────────────────────────────┤
│  ┌───────────────────────────┐               │
│  │ Hi! What did you do today?│  🔊           │
│  └───────────────────────────┘               │
│               ┌──────────────────────────┐   │
│               │ I go to the market...    │   │
│               └──────────────────────────┘   │
│  ┌──────────────────────────────────────┐    │
│  │ Sounds fun! A more natural way to    │ 🔊 │
│  │ say it: "I went to the market." What │    │
│  │ did you buy?                         │    │
│  └──────────────────────────────────────┘    │
├──────────────────────────────────────────────┤
│ [ speak with OpenWhispr or type…   ] [Stop]  │
│ ● speaking…                                  │
└──────────────────────────────────────────────┘
```

- The chat box keeps focus automatically (after sending, and when the window regains focus) so OpenWhispr always types into it.
- A 🔊 button on each assistant bubble replays that message (my call).
- A voice dropdown lists Kokoro's English voices. The default is `af_heart` (my call).
- A status line shows *thinking… / speaking… / ready*, plus clear errors if Ollama isn't running.
- "New conversation" button clears the history (my call).

### 5.5 History & context

- The browser keeps the history in memory only (non-goal: saving between sessions).
- Only the last ~20 messages are sent to keep replies fast with a 4B model (my call).

### 5.6 Files

```
speech-companion/
  server.py            FastAPI app, /ws endpoint, static files
  llm.py               Ollama streaming client + mode prompts
  tts.py               Kokoro wrapper, text cleaning, sentence splitting
  static/index.html
  static/app.js        WebSocket, auto-send, audio queue
  static/style.css
  models/              kokoro-v1.0.onnx + voices-v1.0.bin (downloaded, git-ignored)
  scripts/download_models.py
  requirements.txt     fastapi, uvicorn, httpx, kokoro-onnx, soundfile, numpy
  start.bat            starts Ollama if needed, starts server, opens browser
  tests/               sentence splitter, text cleaner, prompt builder
```

### 5.7 Running it

`start.bat` → checks Ollama is reachable (and starts `ollama serve` if not) → runs the server on `http://localhost:8765` → opens the browser. Kokoro loads once at server start and is warmed up with a short phrase so the first reply isn't slow.

## 6. Errors

- Ollama down or model missing → a message in the status line with the fix (`ollama serve` / `ollama pull qwen3.5:4b`).
- Kokoro model files missing → the server refuses to start and prints the download command.
- A TTS failure on one sentence → skip that sentence's audio and keep its text. Never block the reply.

## 7. Testing

- Unit tests: the sentence splitter (abbreviations like "Mr.", decimals, quotes), the text cleaner (markdown/emoji removed), and prompt building per mode.
- Manual end-to-end: dictate with OpenWhispr in both modes, then check auto-send, time to first audio (target under 2 s), interruption, and replay.

## 8. Left to the builder

- Exact sentence-splitting rules and the paste-detection timing (start at 800 ms).
- Whether audio chunks go as base64 JSON or binary WebSocket frames.
- Exact wording of the system prompts, tuned by trying them.
- Pinned package versions.
