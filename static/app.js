// Speech Companion front end: conversation UI, auto-send for dictation, gapless voice playback, live companion visual.
const $ = (s) => document.querySelector(s);
const chat = $("#chat"), input = $("#input"), statusText = $("#status-text");
let voice = localStorage.voice || "af_heart";  // chosen Kokoro voice id

// Wait this long after dictation stops before sending. A paste arrives all at once, so it can be
// short; keystroke-typed dictation arrives in bursts and needs a little longer to be sure it ended.
const PASTE_QUIET_MS = 250;
const TYPED_QUIET_MS = 600;
const BURST_CHARS = 15, BURST_WINDOW_MS = 100;  // keystroke-typed dictation detection

const COPY = {
  practice: {
    title: "Let's <em>talk</em>.",
    blurb: "Say anything at all, or practise a real situation below.",
    chips: ["Tell me about your weekend", "Describe your dream job", "What did you eat today?"],
  },
  think: {
    title: "Think it <em>through</em>.",
    blurb: "Talk through an idea out loud. I'll reflect it back and ask the question that sharpens it.",
    chips: ["I'm deciding whether to switch careers", "I have an idea for a small business", "Help me plan my week"],
  },
  mentor: {
    title: "Your <em>mentor</em>.",
    blurb: "Bring a goal, a problem or an idea. I remember what matters and keep you improving.",
    chips: ["Help me plan my week", "I'm stuck on something", "Review my progress"],
  },
};

let history = [];          // [{role, content}] sent to the server
let mode = "practice";
let scenario = null;       // role-play id in practice mode, or null for free talk
let turn = 0;              // id of the current reply; older replies are ignored
let current = null;        // {turn, el, body, text, clips: [base64], done, btn, recap}
let ws;

// Server-provided options (scenarios, slider ranges); filled by loadOptions().
let options = { scenarios: [], begin: "", speed: { default: 1.15, min: 0.8, max: 1.5 },
                pause: { default: 0.12, min: 0.04, max: 0.4 } };

// Voice and correction settings, remembered in this browser.
const settings = Object.assign({ speed: null, pause: null, correction: "gentle" },
                               JSON.parse(localStorage.settings || "{}"));
const saveSettings = () => { localStorage.settings = JSON.stringify(settings); };
const CORRECTION_HELP = {
  off: "No corrections, just conversation.",
  gentle: "At most one kind correction per reply.",
  coach: "Up to three corrections, each with a short reason.",
};

// ---------- state & status ----------
function setState(state, text) {
  document.body.dataset.state = state;
  statusText.textContent = text;
  presence?.setState(state);
}
function idleStatus() {
  if (mic.recording) return setState("listening", "Listening");
  if (mic.busy) return setState("thinking", "Transcribing");
  if (ws?.readyState !== WebSocket.OPEN) return setState("error", "Reconnecting to the companion…");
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

// ---------- built-in speech-to-text: record the mic, the server transcribes it word for word ----------
// Audio is sent at the mic's own rate; the server resamples it properly. Nothing rewrites the words.
// To keep the wait after release short, speech is transcribed while you talk: at each real pause
// (silence, never mid-word) the part so far goes to the server, so on release only the last bit is left.
const PREROLL_S = 0.5;          // audio kept from just before the press, so the first word is never cut
const MIN_S = 0.3, MAX_S = 180; // shorter is ignored as an accidental tap; longer stops on its own
const HOLD_MS = 350;            // held longer than this = push-to-talk (release sends); a tap toggles
const MIC_IDLE_MS = 5 * 60 * 1000;  // release the mic after this long unused
const PAUSE_S = 0.7;            // silence this long ends a part...
const MIN_VOICED_S = 0.5;       // ...once the part holds at least this much speech
const mic = {
  enabled: false, ctx: null, stream: null, analyser: null, ring: [], busy: false, idleTimer: null, cancelled: false,
  seg: null,      // the part being recorded: {chunks, voiced, silent, peak} (voiced/silent in samples)
  parts: [],      // promises of the text of parts already sent, in order
  samples: 0, floor: Infinity,  // total recorded; quietest block heard (the room's noise level)
  get recording() { return this.seg !== null; },
  async open() {
    if (this.stream) return;
    // Raw signal: browser noise suppression and echo cancellation can smear words the model would hear.
    const stream = await navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
    try {
      const ctx = new AudioContext();
      await ctx.audioWorklet.addModule("/static/recorder-worklet.js");
      const src = ctx.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(ctx, "recorder");
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512; analyser.smoothingTimeConstant = 0.6;
      src.connect(analyser); src.connect(node);
      node.port.onmessage = (e) => this.onBlock(e.data);
      Object.assign(this, { ctx, stream, analyser, ring: [] });
    } catch (e) { stream.getTracks().forEach((t) => t.stop()); throw e; }
  },
  onBlock(block) {
    if (this.recording) {
      const rate = this.ctx.sampleRate, seg = this.seg;
      let sum = 0;
      for (let i = 0; i < block.length; i++) sum += block[i] * block[i];
      const rms = Math.sqrt(sum / block.length);
      this.floor = Math.max(Math.min(this.floor, rms), 5e-4);
      seg.peak = Math.max(seg.peak, rms);
      // Silent = near the room's noise level and far below this part's speech. Unsure counts as speech,
      // so a soft word is never treated as a pause; at worst a part just runs on until release.
      const silent = rms < Math.max(this.floor * 3, 0.004) && rms < seg.peak * 0.15;
      seg.chunks.push(block); this.samples += block.length;
      if (silent) seg.silent += block.length; else { seg.voiced += block.length; seg.silent = 0; }
      if (seg.voiced >= MIN_VOICED_S * rate && seg.silent >= PAUSE_S * rate) splitAtPause();
      if (this.samples > MAX_S * rate) stopRecording();
    } else {
      this.ring.push(block);
      let n = this.ring.reduce((s, b) => s + b.length, 0);
      while (n - this.ring[0].length >= PREROLL_S * this.ctx.sampleRate) n -= this.ring.shift().length;
    }
  },
  close() {
    if (this.recording || this.busy || !this.stream) return;
    this.stream.getTracks().forEach((t) => t.stop());
    this.ctx.close();
    Object.assign(this, { ctx: null, stream: null, analyser: null, ring: [] });
  },
};

function micError(e) {
  if (e?.name === "NotAllowedError") return "Microphone blocked. Allow it from the icon in the address bar.";
  if (e?.name === "NotFoundError") return "No microphone found. Plug one in and try again.";
  return "Couldn't open the microphone: " + (e?.message || e);
}

async function startRecording() {
  mic.cancelled = false;
  try { await mic.open(); } catch (e) { setState("error", micError(e)); return; }
  if (mic.ctx.state === "suspended") await mic.ctx.resume();
  if (mic.recording || mic.cancelled) return;
  if (player.playing || (current && !current.done)) stopReply();  // talking over the companion interrupts it
  clearTimeout(mic.idleTimer);
  mic.parts = []; mic.floor = Infinity;
  mic.seg = { chunks: mic.ring, voiced: 0, silent: 0, peak: 0 };
  mic.samples = mic.ring.reduce((s, b) => s + b.length, 0); mic.ring = [];
  document.body.classList.add("recording");
  idleStatus();
}

// Send audio blocks to the server; resolves to the words heard (unedited).
async function transcribeChunks(chunks, rate) {
  const pcm = new Float32Array(chunks.reduce((s, c) => s + c.length, 0));
  let at = 0;
  for (const c of chunks) { pcm.set(c, at); at += c.length; }
  const res = await fetch(`/api/transcribe?rate=${rate}`, {
    method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: pcm.buffer });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `server said ${res.status}`);
  return (data.text || "").trim();
}

// A pause: send the part so far, cut in the middle of the silence, and keep recording into a new part.
function splitAtPause() {
  const seg = mic.seg, rate = mic.ctx.sampleRate;
  let keep = seg.silent / 2;  // the second half of the silence leads into the next part
  const next = [];
  while (keep > 0 && seg.chunks.length) { const c = seg.chunks.pop(); next.unshift(c); keep -= c.length; }
  const part = transcribeChunks(seg.chunks, rate);
  part.catch(() => {});  // reported when the recording ends
  mic.parts.push(part);
  mic.seg = { chunks: next, voiced: 0, silent: 0, peak: 0 };
}

// Throw the recording away without sending anything (parts already sent are ignored).
function cancelRecording() {
  mic.cancelled = true;  // also stops a recording that is still starting up
  if (!mic.recording) return;
  mic.seg = null; mic.parts = [];
  document.body.classList.remove("recording");
  mic.idleTimer = setTimeout(() => mic.close(), MIC_IDLE_MS);
  idleStatus();
}

async function stopRecording() {
  if (!mic.recording) return;
  const seg = mic.seg, rate = mic.ctx.sampleRate, parts = mic.parts;
  mic.seg = null; mic.parts = [];
  document.body.classList.remove("recording");
  mic.idleTimer = setTimeout(() => mic.close(), MIC_IDLE_MS);
  if (mic.samples < MIN_S * rate) return idleStatus();
  // The last part, unless it's only the silence after the final pause.
  if (seg.voiced > 0 || !parts.length) parts.push(transcribeChunks(seg.chunks, rate));
  mic.busy = true; document.body.classList.add("transcribing"); idleStatus();
  let text = "", error = null;
  try { text = (await Promise.all(parts)).filter(Boolean).join(" "); } catch (e) { error = e; }
  mic.busy = false; document.body.classList.remove("transcribing");
  if (error) return setState("error", "Couldn't transcribe: " + error.message);
  if (!text) return setState("ready", "Didn't catch that. Try again");
  send(`${input.value.trim()} ${text}`);  // keeps anything already typed in the box
}

// Press: start (or, if already recording, stop). Release: stop only if it was held (push-to-talk).
let micPressedAt = 0;
function micDown() {
  if (!mic.enabled || mic.busy) return;
  if (mic.recording) { micPressedAt = 0; stopRecording(); return; }
  micPressedAt = performance.now();
  startRecording();
}
function micUp() {
  if (mic.recording && micPressedAt && performance.now() - micPressedAt > HOLD_MS) stopRecording();
  micPressedAt = 0;
}

// Live voice data for the companion visual: loudness (rms) and frequency bins.
// While recording it shows the user's voice; otherwise the companion's.
const wave = new Uint8Array(512), freq = new Uint8Array(256);
function getAudio() {
  const analyser = mic.recording ? mic.analyser : player.playing ? player.analyser : null;
  if (!analyser) return null;
  analyser.getByteTimeDomainData(wave);
  analyser.getByteFrequencyData(freq);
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
const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
// Highlight quoted phrases (the suggested corrections) in gold.
// In a recap, the "Label:" at the start of each line becomes a small gold heading.
const RECAP_LABELS = /^(What went well|Mistakes to watch|Useful phrases|Next time|Main idea|Assumptions questioned|Open questions|Next step|Key advice|Your commitments|Watch out for):\s*/gm;
function renderRich(el, text, recap = false) {
  // Highlight quotes first, while the text has no markup of its own to confuse the pattern.
  let html = escapeHtml(text).replace(/(["“])([^"”\n]{2,}?)(["”])/g, '<span class="q">$1$2$3</span>');
  if (recap) html = html.replace(/\n{2,}/g, "\n").replace(RECAP_LABELS, '<span class="lbl">$1</span>');
  el.innerHTML = html;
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

function addAssistant(label = "Companion") {
  $(".empty")?.remove();
  document.body.classList.add("has-chat");
  const el = document.createElement("article");
  el.className = "msg assistant pending";
  el.innerHTML = `
    <div class="msg-head">
      <span class="msg-label">${label}</span>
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
  const roles = mode === "practice" && options.scenarios.length ? `
      <p class="chips-label">Or practise a real situation</p>
      <div class="roles">${options.scenarios.map((s) => `
        <button class="role" data-scenario="${s.id}">
          <span class="role-name">${escapeHtml(s.name)}</span>
          <span class="role-desc">${escapeHtml(s.desc || "")}</span>
        </button>`).join("")}</div>` : "";
  chat.innerHTML = `
    <div class="empty">
      <h2>${c.title}</h2>
      <p>${c.blurb}</p>
      <div class="chips">${c.chips.map((t) => `<button class="chip">${t}</button>`).join("")}</div>
      ${roles}
      ${mode === "mentor" ? `
      <div class="checkin">
        <div class="checkin-head"><span>Open commitments</span>
          <button class="btn-gold" id="checkin">Check in</button></div>
        <ul class="commit-list" id="checkin-list"><li class="none">Loading…</li></ul>
      </div>` : ""}
    </div>`;
  chat.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => send(b.textContent)));
  chat.querySelectorAll(".role").forEach((b) => b.addEventListener("click", () => startScenario(b.dataset.scenario)));
  if (mode === "mentor") {
    $("#checkin").addEventListener("click", checkIn);
    loadCheckinList();
  }
}

async function loadCheckinList() {
  const list = $("#checkin-list");
  if (!list) return;
  let items = [];
  try { items = await api("/commitments?status=open"); } catch { /* show the empty line */ }
  if (!$("#checkin-list")) return;  // the user already moved on
  list.innerHTML = items.length
    ? items.slice(0, 3).map((c) => `<li><span>${escapeHtml(c.text)}${c.due ? ` <span class="due">· due ${escapeHtml(c.due)}</span>` : ""}</span></li>`).join("")
    : `<li class="none">No open commitments yet. Tell your mentor what you're working on.</li>`;
}

const HIDDEN = () => [options.begin, options.check_in];  // app-made turns, not the user's own words
const userTurns = () => history.filter((m) => m.role === "user" && !HIDDEN().includes(m.content)).length;
function updateRecapButton() { $("#recap").disabled = userTurns() === 0; }

function showScenario() {
  const s = options.scenarios.find((x) => x.id === scenario);
  $("#scenario-pill").hidden = !s;
  $("#scenario-name").textContent = s ? s.name : "";
}

// Keep whatever the assistant already said when a reply is cut short.
function finishCurrent() {
  if (current && !current.done && !current.recap && current.text.trim()) {
    history.push({ role: "assistant", content: current.text });
  }
  if (current) { current.done = true; current.el.classList.remove("pending"); }
}

// Start a reply from the companion: "chat" continues the conversation, "recap" summarizes it.
function request(kind) {
  if (ws?.readyState !== WebSocket.OPEN) { setState("error", "Not connected to the companion yet."); return false; }
  finishCurrent();
  turn++;
  player.ensure();
  player.reset(turn);
  const recap = kind === "recap";
  const { el, body, btn } = addAssistant(recap ? "Session recap" : "Companion");
  if (recap) el.classList.add("recap");
  current = { turn, el, body, text: "", clips: [], done: false, btn, recap };
  btn.onclick = ((clips) => () => { replay(clips); input.focus(); })(current.clips);
  ws.send(JSON.stringify({
    type: kind, turn, mode, history, voice,
    speed: settings.speed ?? options.speed.default, pause: settings.pause ?? options.pause.default,
    correction: settings.correction, scenario: mode === "practice" ? scenario : null,
  }));
  idleStatus();
  return true;
}

function send(text) {
  text = text.trim();
  if (!text) return;
  if (ws?.readyState !== WebSocket.OPEN) return setState("error", "Not connected to the companion yet.");
  addUser(text);
  history.push({ role: "user", content: text });
  request("chat");
  updateRecapButton();
  input.value = "";
  autosize();
  input.focus();
}

// Begin a role-play: the companion speaks first, in character.
function startScenario(id) {
  if (ws?.readyState !== WebSocket.OPEN) return setState("error", "Not connected to the companion yet.");
  scenario = id;
  history = [{ role: "user", content: options.begin }];  // hidden "please begin" turn
  showScenario();
  request("chat");
  input.focus();
}

// Mentor: the mentor speaks first and follows up on open commitments.
function checkIn() {
  if (ws?.readyState !== WebSocket.OPEN) return setState("error", "Not connected to the companion yet.");
  history = [{ role: "user", content: options.check_in }];  // hidden "check in" turn
  request("chat");
  input.focus();
}

// Tell the server this mentor conversation is over, so it can learn from it in the background.
function endMentorSession() {
  ws?.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "end_session" }));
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
      renderRich(current.body, current.text, current.recap);
      scrollDown();
    } else if (msg.type === "audio") {
      current.clips.push(msg.wav);
      current.btn.hidden = false;
      player.add(msg.turn, msg.seq, msg.wav);
    } else if (msg.type === "done") {
      if (!current.recap) history.push({ role: "assistant", content: current.text });  // recaps stay out of the conversation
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
function placeThumb() {
  const b = document.querySelector(`.modes button[data-mode="${mode}"]`), thumb = $(".modes-thumb");
  thumb.style.setProperty("--thumb-x", b.offsetLeft + "px");
  thumb.style.setProperty("--thumb-w", b.offsetWidth + "px");
}
addEventListener("resize", placeThumb);
document.fonts?.ready.then(placeThumb);

document.querySelectorAll(".modes button").forEach((b) => b.addEventListener("click", () => {
  if (mode === "mentor" && b.dataset.mode !== "mentor") { endMentorSession(); openMemory(false); }
  mode = b.dataset.mode;
  placeThumb();
  document.body.dataset.mode = mode;
  document.querySelectorAll(".modes button").forEach((x) => x.setAttribute("aria-checked", x === b));
  if (mode !== "practice") { scenario = null; showScenario(); }  // role-play belongs to practice mode
  if (!history.length) showEmpty();
  input.focus();
}));

$("#recap").addEventListener("click", () => {
  if (userTurns() > 0) request("recap");
  input.focus();
});

// ---------- settings panel ----------
const panel = $("#settings"), settingsBtn = $("#settings-btn");
function openPanel(open) {
  panel.hidden = !open;
  settingsBtn.setAttribute("aria-expanded", open);
  if (!open) input.focus();
}
settingsBtn.addEventListener("click", (e) => { e.stopPropagation(); openVoiceMenu(false, false); openPanel(panel.hidden); });
document.addEventListener("click", (e) => { if (!panel.hidden && !panel.contains(e.target)) openPanel(false); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) openPanel(false); });

function bindSlider(id, key, format) {
  const el = $("#" + id), out = $("#" + id + "-out"), range = options[key];
  el.min = range.min; el.max = range.max;
  el.value = settings[key] ?? range.default;
  const paint = () => {
    out.textContent = format(+el.value);
    el.style.setProperty("--fill", ((el.value - range.min) / (range.max - range.min)) * 100 + "%");
  };
  el.oninput = () => { settings[key] = +el.value; saveSettings(); paint(); };
  paint();
}

function paintCorrection() {
  document.querySelectorAll("#correction button").forEach((b) =>
    b.setAttribute("aria-checked", b.dataset.v === settings.correction));
  $("#correction-help").textContent = CORRECTION_HELP[settings.correction];
}
document.querySelectorAll("#correction button").forEach((b) => b.addEventListener("click", () => {
  settings.correction = b.dataset.v; saveSettings(); paintCorrection();
}));

function stopReply() {
  ws?.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "stop" }));
  finishCurrent();
  stopSpeaking();
}
$("#stop").addEventListener("click", () => { stopReply(); input.focus(); });

// Mic: hold the button or Right Ctrl to talk and release to send, or tap once to start and again to send.
const micBtn = $("#mic");
micBtn.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  e.preventDefault();  // keep the text box focused
  micBtn.setPointerCapture(e.pointerId);
  micDown();
});
micBtn.addEventListener("pointerup", micUp);
micBtn.addEventListener("pointercancel", micUp);
micBtn.addEventListener("click", (e) => { if (e.detail === 0) { micDown(); micPressedAt = 0; } });  // keyboard
// Right Ctrl alone does nothing in the browser or Windows, so it's free to be the speak key.
// Left Ctrl is untouched. If another key is pressed while it's held (Ctrl+C, Ctrl+V…), it was a
// shortcut, not speech: the recording is thrown away and the shortcut works as usual.
let speakKeyHeld = false;
document.addEventListener("keydown", (e) => {
  if (!mic.enabled) return;
  if (e.code === "ControlRight") {
    if (!e.repeat) { speakKeyHeld = true; micDown(); }
  } else if (speakKeyHeld) {
    speakKeyHeld = false; micPressedAt = 0;
    cancelRecording();
  }
});
document.addEventListener("keyup", (e) => {
  if (e.code === "ControlRight" && speakKeyHeld) { speakKeyHeld = false; micUp(); }
});
addEventListener("blur", micUp);  // a hold can't be released while the window is in the background

$("#new").addEventListener("click", () => {
  ws?.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "stop" }));
  if (mode === "mentor") endMentorSession();
  current = null; history = []; scenario = null;
  stopSpeaking();
  showScenario();
  updateRecapButton();
  showEmpty();
  input.focus();
});

$("#start-btn").addEventListener("click", () => {
  player.ensure();
  $("#start").classList.add("hide");
  setTimeout(() => splashPresence.stop(), 800);  // no need to animate it once hidden
  input.focus();
});

// Keep the text box focused so dictation apps (like OpenWhispr) can still type into it.
window.addEventListener("focus", () => input.focus());
// ---------- voice menu ----------
// Kokoro ids look like "af_heart": a/b = American/British, f/m = female/male, then the name.
const voiceMenu = $("#voice-menu"), voiceBtn = $("#voice-btn");
const voiceName = (v) => v.slice(3).replace(/^\w/, (c) => c.toUpperCase());
const voiceTag = (v) => ({ a: "US", b: "UK" }[v[0]] || "");
const GROUPS = [["af", "American · Female"], ["am", "American · Male"], ["bf", "British · Female"], ["bm", "British · Male"]];
let sampleAudio = null;

function showVoice() {
  $("#voice-name").textContent = voiceName(voice);
  $("#voice-tag").textContent = voiceTag(voice);
  voiceMenu.querySelectorAll(".voice-opt").forEach((o) => o.setAttribute("aria-selected", o.dataset.voice === voice));
}

function buildVoiceMenu(voices) {
  voiceMenu.innerHTML = GROUPS.map(([prefix, label]) => {
    const list = voices.filter((v) => v.startsWith(prefix));
    if (!list.length) return "";
    return `<div class="voice-group" role="presentation">${label}</div>` + list.map((v) => `
      <div class="voice-opt" role="option" id="opt-${v}" data-voice="${v}" tabindex="-1" aria-selected="false">
        <svg class="ico check" aria-hidden="true"><use href="#i-check"/></svg>
        <span class="opt-name">${voiceName(v)}</span>
        <span class="sample" role="button" aria-label="Hear ${voiceName(v)}" title="Hear a sample">
          <svg class="ico" aria-hidden="true"><use href="#i-triangle"/></svg>
        </span>
      </div>`).join("");
  }).join("");
  showVoice();
}

function playSample(v, el) {
  sampleAudio?.pause();
  voiceMenu.querySelectorAll(".sample.playing").forEach((s) => s.classList.remove("playing"));
  sampleAudio = new Audio(`/api/sample/${v}`);
  el?.classList.add("playing");
  sampleAudio.onended = sampleAudio.onerror = () => el?.classList.remove("playing");
  sampleAudio.play().catch(() => el?.classList.remove("playing"));
}

function chooseVoice(v) {
  voice = v; localStorage.voice = v;
  showVoice();
  openVoiceMenu(false);
}

const options_ = () => [...voiceMenu.querySelectorAll(".voice-opt")];
function focusOption(el) {
  options_().forEach((o) => o.classList.toggle("active", o === el));
  el?.focus();
  el?.scrollIntoView({ block: "nearest" });
}

function openVoiceMenu(open, refocus = true) {
  if (open === !voiceMenu.hidden) return;
  voiceMenu.hidden = !open;
  voiceBtn.setAttribute("aria-expanded", open);
  if (open) {
    openPanel(false);
    focusOption(voiceMenu.querySelector('[aria-selected="true"]') || options_()[0]);
  } else {
    sampleAudio?.pause();
    if (refocus) input.focus();
  }
}

voiceBtn.addEventListener("click", (e) => { e.stopPropagation(); openVoiceMenu(voiceMenu.hidden); });
voiceMenu.addEventListener("click", (e) => {
  e.stopPropagation();
  const opt = e.target.closest(".voice-opt");
  if (!opt) return;
  if (e.target.closest(".sample")) playSample(opt.dataset.voice, e.target.closest(".sample"));
  else chooseVoice(opt.dataset.voice);
});
voiceMenu.addEventListener("mouseover", (e) => {
  const opt = e.target.closest(".voice-opt");
  if (opt) options_().forEach((o) => o.classList.toggle("active", o === opt));
});
voiceMenu.addEventListener("keydown", (e) => {
  const opts = options_(), i = opts.indexOf(document.activeElement);
  if (e.key === "ArrowDown") { e.preventDefault(); focusOption(opts[Math.min(i + 1, opts.length - 1)]); }
  else if (e.key === "ArrowUp") { e.preventDefault(); focusOption(opts[Math.max(i - 1, 0)]); }
  else if (e.key === "Home") { e.preventDefault(); focusOption(opts[0]); }
  else if (e.key === "End") { e.preventDefault(); focusOption(opts[opts.length - 1]); }
  else if (e.key === "Enter" && i >= 0) { e.preventDefault(); chooseVoice(opts[i].dataset.voice); }
  else if (e.key === " " && i >= 0) { e.preventDefault(); playSample(opts[i].dataset.voice, opts[i].querySelector(".sample")); }
  else if (e.key === "Escape" || e.key === "Tab") { e.preventDefault(); openVoiceMenu(false, false); voiceBtn.focus(); }
});
document.addEventListener("click", () => openVoiceMenu(false, false));

async function loadVoices() {
  let voices = ["af_heart"], def = "af_heart";
  try { ({ voices, default: def } = await (await fetch("/api/voices")).json()); } catch { /* keep default */ }
  if (!voices.includes(voice)) voice = def;
  buildVoiceMenu(voices);
}

async function loadOptions() {
  try { options = await (await fetch("/api/options")).json(); } catch { /* keep built-in defaults */ }
  if (!CORRECTION_HELP[settings.correction]) settings.correction = "gentle";
  bindSlider("speed", "speed", (v) => v.toFixed(2) + "×");
  bindSlider("pause", "pause", (v) => v.toFixed(2) + " s");
  paintCorrection();
  mic.enabled = !!options.stt && !!navigator.mediaDevices?.getUserMedia;
  document.body.classList.toggle("has-mic", mic.enabled);
  if (mic.enabled) {
    input.placeholder = innerWidth < 600 ? "Speak or type…" : "Hold Right Ctrl to speak, or type…";
    $("#hint").innerHTML = "Hold <kbd>Right Ctrl</kbd> or the mic to speak, and release to send · typed words send with <kbd>Enter</kbd>";
  }
  if (!history.length) showEmpty();  // re-render so the role-play buttons appear
}

addEventListener("beforeunload", () => { if (mode === "mentor") endMentorSession(); });

if (innerWidth < 600) input.placeholder = "Speak or type…";
placeThumb();
showEmpty();
loadVoices();
loadOptions();
connect();

// ---------- mentor memory panel ----------
const memory = $("#memory"), memoryBtn = $("#memory-btn"), memoryBody = $("#memory-body");
let memoryTab = "profile";
const PROFILE_FIELDS = [
  ["name", "Name", 1], ["about", "Background", 4], ["goals", "Goals", 3],
  ["focus", "Current focus", 2], ["style", "How to talk to me", 2],
];
const PROFILE_WORD_CAP = 400;
const STATUS_LABEL = { noticed: "Noticed", improving: "Improving", resolved: "Resolved" };
const countWords = (t) => (t.trim().match(/\S+/g) || []).length;

async function api(path, method = "GET", body) {
  const res = await fetch("/api/mentor" + path, {
    method, headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) throw new Error(`${res.status}`);
  return res.json();
}

function openMemory(open) {
  if (open === !memory.hidden) return;
  memory.hidden = !open;
  memoryBtn.setAttribute("aria-expanded", open);
  if (open) { openPanel(false); openVoiceMenu(false, false); renderMemory(); }
  else input.focus();
}
memoryBtn.addEventListener("click", (e) => { e.stopPropagation(); openMemory(memory.hidden); });
$("#memory-close").addEventListener("click", () => openMemory(false));
memory.addEventListener("click", (e) => e.stopPropagation());
document.addEventListener("click", () => openMemory(false));
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !memory.hidden) openMemory(false); });

document.querySelectorAll("#memory-tabs button").forEach((b) => b.addEventListener("click", () => {
  memoryTab = b.dataset.tab;
  renderMemory();
}));

async function renderMemory() {
  document.querySelectorAll("#memory-tabs button").forEach((b) =>
    b.setAttribute("aria-selected", b.dataset.tab === memoryTab));
  const tab = memoryTab;
  try {
    await { profile: renderProfile, growth: renderGrowth, commitments: renderCommitments, notes: renderNotes }[tab]();
  } catch {
    if (tab === memoryTab) memoryBody.innerHTML = `<p class="mem-empty">Couldn't load your memory. Is the server running?</p>`;
  }
}

async function renderProfile() {
  const profile = await api("/profile");
  memoryBody.innerHTML = `
    <p class="mem-help">Your mentor reads this before every reply. Keep it short and true.</p>
    ${PROFILE_FIELDS.map(([key, label, rows]) => `
      <label class="mem-field"><span>${label}</span>
        <textarea data-key="${key}" rows="${rows}">${escapeHtml(profile[key] || "")}</textarea></label>`).join("")}
    <div class="mem-save"><span class="word-count" id="word-count"></span>
      <button class="btn-gold" id="profile-save">Save</button></div>`;
  const areas = [...memoryBody.querySelectorAll("textarea")];
  const paint = () => {
    const n = areas.reduce((sum, a) => sum + countWords(a.value), 0);
    const el = $("#word-count");
    el.textContent = `${n} / ${PROFILE_WORD_CAP} words`;
    el.classList.toggle("over", n > PROFILE_WORD_CAP);
  };
  areas.forEach((a) => a.addEventListener("input", paint));
  paint();
  $("#profile-save").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    try {
      await api("/profile", "PUT", Object.fromEntries(areas.map((a) => [a.dataset.key, a.value])));
      btn.textContent = "Saved";
      setTimeout(() => { btn.textContent = "Save"; btn.disabled = false; }, 1200);
    } catch { btn.textContent = "Try again"; btn.disabled = false; }
  });
}

async function renderGrowth() {
  const items = await api("/growth");
  if (!items.length) {
    memoryBody.innerHTML = `<p class="mem-empty">Nothing noticed yet.<br>After a few conversations, the patterns your mentor sees will show up here.</p>`;
    return;
  }
  memoryBody.innerHTML = ["noticed", "improving", "resolved"].map((status) => {
    const group = items.filter((g) => g.status === status);
    if (!group.length) return "";
    return `<p class="mem-group">${STATUS_LABEL[status]}</p>` + group.map((g) => `
      <div class="mem-item" data-id="${g.id}">
        <div class="mem-item-title">${escapeHtml(g.title)}</div>
        ${g.detail ? `<div class="mem-item-text">${escapeHtml(g.detail)}</div>` : ""}
        <div class="mem-meta">${escapeHtml(g.area)} · seen ${g.evidence_count}×</div>
        <div class="mem-actions">
          <select class="mem-select" aria-label="Status">${Object.entries(STATUS_LABEL).map(([v, l]) =>
            `<option value="${v}"${v === g.status ? " selected" : ""}>${l}</option>`).join("")}</select>
          <button class="mem-btn" data-act="edit">Edit</button>
          <button class="mem-btn danger" data-act="delete">Delete</button>
        </div>
      </div>`).join("");
  }).join("");
  memoryBody.querySelectorAll(".mem-item").forEach((el) => {
    const id = el.dataset.id;
    el.querySelector("select").addEventListener("change", async (e) => {
      await api(`/growth/${id}`, "PATCH", { status: e.target.value });
      renderMemory();
    });
    el.querySelector('[data-act="delete"]').addEventListener("click", async () => {
      await api(`/growth/${id}`, "DELETE");
      renderMemory();
    });
    el.querySelector('[data-act="edit"]').addEventListener("click", () => editGrowth(el, items.find((g) => String(g.id) === id)));
  });
}

// Fix a pattern's wording by hand (the model sometimes words them badly).
function editGrowth(el, g) {
  el.innerHTML = `
    <label class="mem-field"><span>Title</span><textarea rows="1" data-f="title" maxlength="300">${escapeHtml(g.title)}</textarea></label>
    <label class="mem-field"><span>Detail</span><textarea rows="3" data-f="detail" maxlength="300">${escapeHtml(g.detail || "")}</textarea></label>
    <div class="mem-actions"><button class="btn-gold" data-act="save">Save</button>
      <button class="mem-btn" data-act="cancel">Cancel</button></div>`;
  el.querySelector('[data-act="cancel"]').addEventListener("click", renderMemory);
  el.querySelector('[data-act="save"]').addEventListener("click", async () => {
    const title = el.querySelector('[data-f="title"]').value.trim();
    if (!title) return el.querySelector('[data-f="title"]').focus();
    await api(`/growth/${g.id}`, "PATCH", { title, detail: el.querySelector('[data-f="detail"]').value.trim() });
    renderMemory();
  });
  el.querySelector("textarea").focus();
}

async function renderCommitments() {
  const items = await api("/commitments");
  memoryBody.innerHTML = `
    <div class="mem-add">
      <input class="mem-input" id="commit-text" placeholder="Something you'll do…" maxlength="300">
      <button class="btn-gold" id="commit-add">Add</button>
    </div>
    ${items.length ? items.map((c) => `
      <div class="mem-item" data-id="${c.id}">
        <div class="mem-item-title">${escapeHtml(c.text)}</div>
        <div class="mem-meta">${c.status === "open" ? "Open" : c.status === "done" ? "Done" : "Dropped"}${c.due ? ` · due ${escapeHtml(c.due)}` : ""}</div>
        <div class="mem-actions">
          ${c.status === "open" ? `<button class="mem-btn" data-act="done">Done</button>
          <button class="mem-btn" data-act="dropped">Drop</button>` : `<button class="mem-btn" data-act="open">Reopen</button>`}
          <button class="mem-btn danger" data-act="delete">Delete</button>
        </div>
      </div>`).join("") : `<p class="mem-empty">No commitments yet.<br>When you tell your mentor you'll do something, it lands here.</p>`}`;
  const add = async () => {
    const text = $("#commit-text").value.trim();
    if (!text) return;
    await api("/commitments", "POST", { text });
    renderMemory();
  };
  $("#commit-add").addEventListener("click", add);
  $("#commit-text").addEventListener("keydown", (e) => { if (e.key === "Enter") add(); });
  memoryBody.querySelectorAll(".mem-item").forEach((el) => {
    el.querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", async () => {
      const act = b.dataset.act, id = el.dataset.id;
      await (act === "delete" ? api(`/commitments/${id}`, "DELETE") : api(`/commitments/${id}`, "PATCH", { status: act }));
      renderMemory();
    }));
  });
}

async function renderNotes(query = "") {
  if (!$("#notes-q")) {
    memoryBody.innerHTML = `
      <div class="mem-add"><input class="mem-input" id="notes-q" type="search" placeholder="Search what your mentor remembers…"></div>
      <div id="notes-list"></div>`;
    let timer;
    $("#notes-q").addEventListener("input", (e) => {
      clearTimeout(timer);
      timer = setTimeout(() => renderNotes(e.target.value), 250);
    });
  }
  const notes = await api("/notes?limit=100" + (query.trim() ? "&q=" + encodeURIComponent(query) : ""));
  const kind = { fact: "About you", session: "Session", period: "Month" };
  $("#notes-list").innerHTML = notes.length ? notes.map((n) => `
    <div class="mem-item" data-id="${n.id}">
      <div class="mem-item-text">${escapeHtml(n.text)}</div>
      <div class="mem-actions"><span class="mem-meta">${kind[n.kind] || n.kind} · ${escapeHtml(n.created_at.slice(0, 10))}</span>
        <button class="mem-btn danger" data-act="delete" style="margin-left:auto">Delete</button></div>
    </div>`).join("")
    : `<p class="mem-empty">${query.trim() ? "Nothing matches that." : "No notes yet.<br>Your mentor saves what it learns after each conversation."}</p>`;
  $("#notes-list").querySelectorAll(".mem-item").forEach((el) => {
    el.querySelector('[data-act="delete"]').addEventListener("click", async () => {
      await api(`/notes/${el.dataset.id}`, "DELETE");
      el.remove();
    });
  });
}
