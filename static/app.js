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
// In a recap, the "Label:" at the start of each line becomes a small gold heading.
const RECAP_LABELS = /^(What went well|Mistakes to watch|Useful phrases|Next time|Main idea|Assumptions questioned|Open questions|Next step):\s*/gm;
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
    </div>`;
  chat.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => send(b.textContent)));
  chat.querySelectorAll(".role").forEach((b) => b.addEventListener("click", () => startScenario(b.dataset.scenario)));
}

const userTurns = () => history.filter((m) => m.role === "user" && m.content !== options.begin).length;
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
document.querySelectorAll(".modes button").forEach((b) => b.addEventListener("click", () => {
  mode = b.dataset.mode;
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

$("#stop").addEventListener("click", () => {
  ws?.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "stop" }));
  finishCurrent();
  stopSpeaking();
  input.focus();
});

$("#new").addEventListener("click", () => {
  ws?.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "stop" }));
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

// Keep the text box focused so OpenWhispr always types into it.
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
  if (!history.length) showEmpty();  // re-render so the role-play buttons appear
}

if (innerWidth < 600) input.placeholder = "Speak or type…";
showEmpty();
loadVoices();
loadOptions();
connect();
