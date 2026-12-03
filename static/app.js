// Speech Companion front end: conversation UI, auto-send for dictation, gapless voice playback, live companion visual.
const $ = (s) => document.querySelector(s);
const chat = $("#chat"), input = $("#input"), voiceSel = $("#voice"), statusText = $("#status-text");

// Wait this long after dictation stops before sending. A paste arrives all at once, so it can be
// short; keystroke-typed dictation arrives in bursts and needs a little longer to be sure it ended.
const PASTE_QUIET_MS = 250;
const TYPED_QUIET_MS = 600;
const BURST_CHARS = 15, BURST_WINDOW_MS = 100;  // keystroke-typed dictation detection

const COPY = {
  practice: {
    title: "Let's <em>talk</em>.",
    blurb: "Say anything at all. You'll get a gentle correction when it helps, and a question to keep you speaking.",
    chips: ["Tell me about your weekend", "Describe your dream job", "What did you eat today?"],
  },
  think: {
    title: "Think it <em>through</em>.",
    blurb: "Talk through an idea out loud. I'll reflect it back and ask the question that sharpens it.",
    chips: ["I'm deciding whether to switch careers", "I have an idea for a small business", "Help me plan my week"],
  },
};

let history = [];          // [{role, content}] sent to the server
let mode = "practice";
let turn = 0;              // id of the current reply; older replies are ignored
let current = null;        // {turn, el, body, text, clips: [base64], done, btn}
let ws;

// ---------- state & status ----------
function setState(state, text) {
  document.body.dataset.state = state;
  statusText.textContent = text;
  presence?.setState(state);
}
function idleStatus() {
  if (ws?.readyState !== WebSocket.OPEN) return setState("error", "Reconnecting to the companionâ€¦");
  if (player.playing) return setState("speaking", "Speaking");
  if (current && !current.done) return setState("thinking", "Thinking");
  setState("ready", "Listening for you");
}

// ---------- audio: chunks in order, back to back, with a level meter for the companion visual ----------
const player = {
  ctx: null, analyser: null, queue: new Map(), next: 0, turn: -1, sources: new Set(), endAt: 0,
  get playing() { return this.sources.size > 0; },
  ensure() {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 512;
      this.analyser.smoothingTimeConstant = 0.6;
      this.analyser.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") this.ctx.resume();
  },
  reset(t) {
    this.turn = t; this.queue.clear(); this.next = 0; this.endAt = 0;
    for (const s of this.sources) { s.onended = null; try { s.stop(); } catch {} }
    this.sources.clear();
  },
  async add(t, seq, b64) {
    if (t !== this.turn) return;
    this.ensure();
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const buf = await this.ctx.decodeAudioData(bytes.buffer);
    if (t !== this.turn) return;  // turn changed while decoding
    this.queue.set(seq, buf);
    this.pump();
  },
  // Schedule every ready chunk to start exactly when the previous one ends.
  pump() {
    while (this.queue.has(this.next)) {
      const buf = this.queue.get(this.next);
      this.queue.delete(this.next);
      this.next++;
      const src = this.ctx.createBufferSource();
      src.buffer = buf; src.connect(this.analyser);
      const startAt = Math.max(this.ctx.currentTime + 0.02, this.endAt);
      src.start(startAt);
      this.endAt = startAt + buf.duration;
      src.onended = () => { this.sources.delete(src); idleStatus(); };
      this.sources.add(src);
    }
    idleStatus();
  },
};

// Live voice data for the companion visual: loudness (rms) and frequency bins.
const wave = new Uint8Array(512), freq = new Uint8Array(256);
function getAudio() {
  if (!player.analyser || !player.playing) return null;
  player.analyser.getByteTimeDomainData(wave);
  player.analyser.getByteFrequencyData(freq);
  let sum = 0;
  for (const v of wave) { const x = (v - 128) / 128; sum += x * x; }
  return { rms: Math.sqrt(sum / wave.length), freq };
}

const presence = new CompanionVisual($("#presence"), { getAudio });
const splashPresence = new CompanionVisual($("#splash-presence"), { particles: 520 });

function stopSpeaking() {
  player.reset(-1);
  idleStatus();
}

function replay(clips) {
  if (current && !current.done) return;   // don't talk over a live reply
  player.reset(-2);
  clips.forEach((c, i) => player.add(-2, i, c));
}

// ---------- rendering ----------
const escapeHtml = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
// Highlight quoted phrases (the suggested corrections) in gold.
function renderRich(el, text) {
  el.innerHTML = escapeHtml(text).replace(/(["â€œ])([^"â€\n]{2,}?)(["â€])/g, '<span class="q">$1$2$3</span>');
}

function scrollDown() { chat.scrollTop = chat.scrollHeight; }

function addUser(text) {
  $(".empty")?.remove();
  document.body.classList.add("has-chat");
  const el = document.createElement("div");
  el.className = "msg user";
  el.textContent = text;
  chat.append(el);
  scrollDown();
}

function addAssistant() {
  const el = document.createElement("article");
  el.className = "msg assistant pending";
  el.innerHTML = `
    <div class="msg-head">
      <span class="msg-label">Companion</span>
      <button class="replay" hidden aria-label="Replay this reply" title="Replay">
        <svg class="ico" aria-hidden="true"><use href="#i-play"/></svg>
      </button>
    </div>
    <div class="msg-body"></div>`;
  chat.append(el);
  scrollDown();
  return { el, body: el.querySelector(".msg-body"), btn: el.querySelector(".replay") };
}

function showEmpty() {
  document.body.classList.remove("has-chat");
  const c = COPY[mode];
  chat.innerHTML = `
    <div class="empty">
      <h2>${c.title}</h2>
      <p>${c.blurb}</p>
      <div class="chips">${c.chips.map((t) => `<button class="chip">${t}</button>`).join("")}</div>
    </div>`;
  chat.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => send(b.textContent)));
}

// Keep whatever the assistant already said when a reply is cut short.
function finishCurrent() {
  if (current && !current.done && current.text.trim()) history.push({ role: "assistant", content: current.text });
  if (current) { current.done = true; current.el.classList.remove("pending"); }
}

function send(text) {
  text = text.trim();
  if (!text) return;
  if (ws?.readyState !== WebSocket.OPEN) return setState("error", "Not connected to the companion yet.");
  finishCurrent();
  turn++;
  player.ensure();
  player.reset(turn);
  addUser(text);
  history.push({ role: "user", content: text });
  const { el, body, btn } = addAssistant();
  current = { turn, el, body, text: "", clips: [], done: false, btn };
  btn.onclick = ((clips) => () => { replay(clips); input.focus(); })(current.clips);
  ws.send(JSON.stringify({ type: "chat", turn, mode, voice: voiceSel.value, history }));
  input.value = "";
  autosize();
  input.focus();
  idleStatus();
}

// ---------- server connection ----------
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = idleStatus;
  ws.onclose = () => { idleStatus(); setTimeout(connect, 1500); };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (!current || msg.turn !== current.turn) return;   // stale reply
    if (msg.type === "token") {
      current.text += msg.text;
      renderRich(current.body, current.text);
      scrollDown();
    } else if (msg.type === "audio") {
      current.clips.push(msg.wav);
      current.btn.hidden = false;
      player.add(msg.turn, msg.seq, msg.wav);
    } else if (msg.type === "done") {
      history.push({ role: "assistant", content: current.text });
      current.done = true;
      current.el.classList.remove("pending");
      idleStatus();
    } else if (msg.type === "error") {
      current.done = true;
      current.el.classList.remove("pending");
      current.el.classList.add("error");
      current.el.querySelector(".msg-label").textContent = "Something went wrong";
      current.body.textContent = msg.message;
      setState("error", msg.message);
    }
  };
}

// ---------- composer ----------
function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 160) + "px";
}

let dictating = null, quietTimer = null, recent = [];  // dictating: null | "paste" | "typed"
let lastLen = 0;

input.addEventListener("input", (e) => {
  autosize();
  const now = performance.now();
  const added = input.value.length - lastLen;
  lastLen = input.value.length;
  if (e.inputType === "insertFromPaste" || e.inputType === "insertFromDrop") dictating ??= "paste";
  if (added > 0) {
    recent.push([now, added]);
    recent = recent.filter(([t]) => now - t <= BURST_WINDOW_MS);
    if (recent.reduce((n, [, a]) => n + a, 0) > BURST_CHARS) dictating = "typed";
  }
  clearTimeout(quietTimer);
  if (dictating) {
    const wait = dictating === "paste" ? PASTE_QUIET_MS : TYPED_QUIET_MS;
    quietTimer = setTimeout(() => { dictating = null; recent = []; send(input.value); lastLen = 0; }, wait);
  }
});

function sendTyped() {
  clearTimeout(quietTimer); dictating = null; recent = [];
  send(input.value); lastLen = 0;
}
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendTyped(); }
});
$("#send").addEventListener("click", sendTyped);

// ---------- controls ----------
document.querySelectorAll(".modes button").forEach((b) => b.addEventListener("click", () => {
  mode = b.dataset.mode;
  document.body.dataset.mode = mode;
  document.querySelectorAll(".modes button").forEach((x) => x.setAttribute("aria-checked", x === b));
  if (!history.length) showEmpty();
  input.focus();
}));

$("#stop").addEventListener("click", () => {
  ws?.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "stop" }));
  finishCurrent();
  stopSpeaking();
  input.focus();
});

$("#new").addEventListener("click", () => {
  ws?.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "stop" }));
  current = null; history = [];
  stopSpeaking();
  showEmpty();
  input.focus();
});

$("#start-btn").addEventListener("click", () => {
  player.ensure();
  $("#start").classList.add("hide");
  setTimeout(() => splashPresence.stop(), 800);  // no need to animate it once hidden
  input.focus();
});

// Keep the text box focused so OpenWhispr always types into it.
window.addEventListener("focus", () => input.focus());
voiceSel.addEventListener("change", () => { localStorage.voice = voiceSel.value; input.focus(); });

// "af_heart" -> "Heart Â· American female"
function voiceLabel(v) {
  const accent = { a: "American", b: "British" }[v[0]] || "";
  const gender = { f: "female", m: "male" }[v[1]] || "";
  const name = v.slice(3).replace(/^\w/, (c) => c.toUpperCase());
  return `${name} Â· ${accent} ${gender}`.trim();
}

async function loadVoices() {
  try {
    const { voices, default: def } = await (await fetch("/api/voices")).json();
    voiceSel.innerHTML = voices.map((v) => `<option value="${v}">${voiceLabel(v)}</option>`).join("");
    voiceSel.value = voices.includes(localStorage.voice) ? localStorage.voice : def;
  } catch { voiceSel.innerHTML = `<option value="af_heart">${voiceLabel("af_heart")}</option>`; }
}

if (innerWidth < 600) input.placeholder = "Speak or typeâ€¦";
showEmpty();
loadVoices();
connect();
