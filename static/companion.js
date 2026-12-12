// The companion's "presence": a rotating particle core with HUD rings that reacts to state and voice.
// Usage: const v = new CompanionVisual(canvas, { getAudio }); v.setState("thinking");
// getAudio() returns { rms: 0..1, freq: Uint8Array } or null.
(() => {
  const TAU = Math.PI * 2;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Evenly spread points on a unit sphere.
  function fibonacciSphere(n) {
    const pts = [], golden = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < n; i++) {
      const y = 1 - (i / (n - 1)) * 2, r = Math.sqrt(1 - y * y), a = golden * i;
      pts.push({ x: Math.cos(a) * r, y, z: Math.sin(a) * r, seed: Math.random() * TAU });
    }
    return pts;
  }

  // A soft glowing dot, pre-rendered once and stamped many times per frame.
  function glowSprite(rgb) {
    const s = 64, c = document.createElement("canvas");
    c.width = c.height = s;
    const g = c.getContext("2d"), grd = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
    grd.addColorStop(0, `rgba(255,255,255,1)`);
    grd.addColorStop(0.18, `rgba(${rgb},0.95)`);
    grd.addColorStop(0.45, `rgba(${rgb},0.25)`);
    grd.addColorStop(1, `rgba(${rgb},0)`);
    g.fillStyle = grd;
    g.fillRect(0, 0, s, s);
    return c;
  }

  const lerp = (a, b, t) => a + (b - a) * t;

  class CompanionVisual {
    constructor(canvas, { getAudio = () => null, particles = 420 } = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.getAudio = getAudio;
      this.points = fibonacciSphere(particles);
      this.gold = glowSprite("240,200,120");
      this.ember = glowSprite("240,120,95");
      this.state = "idle";
      this.mix = { think: 0, speak: 0, error: 0 };  // eased 0..1 weights per state
      this.level = 0;
      this.spec = new Float32Array(72);
      this.rot = 0; this.ring = 0; this.scan = 0; this.t = 0;
      this.last = performance.now();
      this.running = true;
      new ResizeObserver(() => this.resize()).observe(canvas);
      this.resize();
      requestAnimationFrame(this.frame);
    }

    setState(state) { this.state = state; }
    stop() { this.running = false; }

    resize() {
      const r = this.canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
      this.w = r.width; this.h = r.height; this.dpr = dpr;
      this.canvas.width = Math.max(1, Math.round(r.width * dpr));
      this.canvas.height = Math.max(1, Math.round(r.height * dpr));
    }

    frame = (now) => {
      if (!this.running) return;
      const dt = Math.min(0.05, (now - this.last) / 1000) * (reducedMotion ? 0.25 : 1);
      this.last = now;
      this.t += dt;
      this.update(dt);
      this.draw();
      requestAnimationFrame(this.frame);
    };

    update(dt) {
      const k = 1 - Math.pow(0.002, dt);  // frame-rate independent easing
      this.mix.think = lerp(this.mix.think, this.state === "thinking" ? 1 : 0, k);
      this.mix.speak = lerp(this.mix.speak, this.state === "speaking" || this.state === "listening" ? 1 : 0, k);
      this.mix.error = lerp(this.mix.error, this.state === "error" ? 1 : 0, k);

      const audio = this.getAudio();
      const target = audio ? Math.min(1, audio.rms * 4.5) : 0;
      this.level += (target - this.level) * (target > this.level ? 0.5 : 0.12);

      // Circular spectrum: mirror the low/mid bins so it is symmetric left-right.
      const half = this.spec.length / 2;
      for (let i = 0; i < this.spec.length; i++) {
        const bin = i < half ? i : this.spec.length - 1 - i;
        const v = audio ? audio.freq[3 + bin * 2] / 255 : 0;
        this.spec[i] += (v - this.spec[i]) * (v > this.spec[i] ? 0.55 : 0.15);
      }

      const { think, speak } = this.mix;
      this.rot += dt * (0.22 + think * 1.4 + speak * 0.35);
      this.ring += dt * (0.12 + think * 0.9);
      this.scan += dt * (1.2 + think * 2.8);
    }

    draw() {
      const { ctx, w, h, dpr, t } = this;
      const { think, speak, error } = this.mix;
      const cx = w / 2, cy = h / 2, R = Math.min(w, h) * 0.24;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (R < 4) return;

      const hot = error > 0.5 ? "240,120,95" : "240,200,120";

      // --- inner aura
      const aura = ctx.createRadialGradient(cx, cy, 0, cx, cy, R * 1.6);
      const glow = 0.16 + this.level * 0.35 + think * 0.12;
      aura.addColorStop(0, `rgba(${hot},${glow})`);
      aura.addColorStop(0.5, `rgba(${hot},${glow * 0.35})`);
      aura.addColorStop(1, `rgba(${hot},0)`);
      ctx.fillStyle = aura;
      ctx.fillRect(0, 0, w, h);

      // --- particle core
      ctx.globalCompositeOperation = "lighter";
      const sprite = error > 0.5 ? this.ember : this.gold;
      const cosY = Math.cos(this.rot), sinY = Math.sin(this.rot);
      const tilt = 0.38 + Math.sin(t * 0.3) * 0.08, cosX = Math.cos(tilt), sinX = Math.sin(tilt);
      const breathe = 1 + Math.sin(t * 1.3) * 0.025 * (1 - speak);
      for (const p of this.points) {
        // displacement: voice ripples + thinking swirl
        const n = Math.sin(p.x * 4 + t * 5.1 + p.seed) * Math.sin(p.y * 4 + t * 4.3) * Math.sin(p.z * 4 + t * 3.7);
        const d = breathe + speak * this.level * 0.3 * n + think * 0.07 * Math.sin(p.y * 6 + t * 5 + p.seed);
        let x = p.x * d, y = p.y * d, z = p.z * d;
        [x, z] = [x * cosY - z * sinY, x * sinY + z * cosY];
        [y, z] = [y * cosX - z * sinX, y * sinX + z * cosX];
        const depth = (z + 1.3) / 2.6;                // 0 back .. 1 front
        const persp = 2.6 / (2.6 - z);
        const size = R * (0.05 + depth * 0.09) * (1 + this.level * 0.4);
        ctx.globalAlpha = (0.12 + depth * 0.88) * (0.85 + this.level * 0.15);
        ctx.drawImage(sprite, cx + x * R * persp - size / 2, cy + y * R * persp - size / 2, size, size);
      }
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = "source-over";

      // --- voice spectrum ring
      if (speak > 0.02) {
        const n = this.spec.length;
        ctx.lineCap = "round";
        ctx.lineWidth = Math.max(1.1, R * 0.014);
        for (let i = 0; i < n; i++) {
          const a = (i / n) * TAU - Math.PI / 2;
          const len = R * (0.03 + this.spec[i] * 0.38) * speak;
          const r0 = R * 1.24;
          ctx.strokeStyle = `rgba(${hot},${(0.2 + this.spec[i] * 0.7) * speak})`;
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0);
          ctx.lineTo(cx + Math.cos(a) * (r0 + len), cy + Math.sin(a) * (r0 + len));
          ctx.stroke();
        }
      }

      // --- HUD: guide ring with two rotating arcs
      const r1 = R * 1.42;
      ctx.lineWidth = 1;
      ctx.strokeStyle = `rgba(${hot},0.14)`;
      ctx.beginPath(); ctx.arc(cx, cy, r1, 0, TAU); ctx.stroke();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = `rgba(${hot},0.75)`;
      ctx.beginPath(); ctx.arc(cx, cy, r1, this.ring, this.ring + 0.75); ctx.stroke();
      ctx.strokeStyle = `rgba(${hot},0.45)`;
      ctx.beginPath(); ctx.arc(cx, cy, r1, this.ring + Math.PI, this.ring + Math.PI + 0.28); ctx.stroke();

      // --- HUD: tick ring, counter-rotating
      const r2 = R * 1.62, ticks = 96;
      for (let i = 0; i < ticks; i++) {
        const a = (i / ticks) * TAU - this.ring * 0.5;
        const major = i % 8 === 0, len = major ? R * 0.09 : R * 0.04;
        ctx.strokeStyle = `rgba(${hot},${major ? 0.5 : 0.18})`;
        ctx.lineWidth = major ? 1.4 : 1;
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(a) * r2, cy + Math.sin(a) * r2);
        ctx.lineTo(cx + Math.cos(a) * (r2 + len), cy + Math.sin(a) * (r2 + len));
        ctx.stroke();
      }

      // --- thinking: scanning beam with a fading tail + orbiting satellites
      if (think > 0.02) {
        const steps = 24, span = 1.4;
        ctx.lineWidth = 2.2;
        for (let i = 0; i < steps; i++) {
          const a0 = this.scan - (i / steps) * span, a1 = a0 - span / steps;
          ctx.strokeStyle = `rgba(255,236,190,${(1 - i / steps) * 0.9 * think})`;
          ctx.beginPath(); ctx.arc(cx, cy, r1, a1, a0); ctx.stroke();
        }
      }
      const sats = 3;
      for (let i = 0; i < sats; i++) {
        const a = -this.scan * 0.6 + (i / sats) * TAU, rr = R * 1.28;
        const s = R * 0.16 * (0.4 + think * 0.6);
        ctx.globalAlpha = 0.25 + think * 0.75;
        ctx.globalCompositeOperation = "lighter";
        ctx.drawImage(sprite, cx + Math.cos(a) * rr - s / 2, cy + Math.sin(a) * rr - s / 2, s, s);
      }
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = "source-over";
    }
  }

  window.CompanionVisual = CompanionVisual;
})();
