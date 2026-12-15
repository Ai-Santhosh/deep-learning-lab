// Every sound is made on the spot, so nothing has to be downloaded. One switch turns all of it off.
const KEY = 'dl-sound'; let ctx, out, noise, on = true; try { on = localStorage.getItem(KEY) !== 'off'; } catch { /* private mode */ }
const last = {}, GAP = { tick: 0.035, pearl: 0.04, valve: 0.07, whoosh: 0.12, tap: 0.03, note: 0.05 }, SCALE = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24];
// Browsers only allow sound after the first touch or key press.
const start = () => { if (ctx || !on) { ctx?.resume(); return; } const C = window.AudioContext || window.webkitAudioContext; if (!C) return; ctx = new C(); out = ctx.createGain(); out.gain.value = 0.5; const c = ctx.createDynamicsCompressor(); out.connect(c).connect(ctx.destination); noise = ctx.createBuffer(1, ctx.sampleRate * 0.5, ctx.sampleRate); const d = noise.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1; };
if (typeof addEventListener === 'function') for (const k of ['pointerdown', 'keydown']) addEventListener(k, start, { capture: true });
function tone(f, len, vol, { type = 'sine', to = f, wait = 0 } = {}) { const t = ctx.currentTime + wait, o = ctx.createOscillator(), g = ctx.createGain(); o.type = type; o.frequency.setValueAtTime(f, t); if (to !== f) o.frequency.exponentialRampToValueAtTime(to, t + len); g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(vol, t + 0.004); g.gain.exponentialRampToValueAtTime(0.0001, t + len); o.connect(g).connect(out); o.start(t); o.stop(t + len + 0.02); }
function air(f, to, len, vol, q = 1.2) { const t = ctx.currentTime, s = ctx.createBufferSource(), b = ctx.createBiquadFilter(), g = ctx.createGain(); s.buffer = noise; b.type = 'bandpass'; b.Q.value = q; b.frequency.setValueAtTime(f, t); b.frequency.exponentialRampToValueAtTime(to, t + len); g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(vol, t + len * 0.3); g.gain.exponentialRampToValueAtTime(0.0001, t + len); s.connect(b).connect(g).connect(out); s.start(t); s.stop(t + len); }
const step = v => 2 ** (SCALE[Math.max(0, Math.min(SCALE.length - 1, Math.round(v * (SCALE.length - 1))))] / 12);
const MAKE = {
  tap: () => { tone(720, 0.05, 0.1, { to: 420 }); }, // a button
  pearl: (v, p) => { const f = 1150 * (0.8 + p * 0.6); tone(f, 0.14, 0.09 * v); tone(f * 2.76, 0.07, 0.04 * v); }, // glassy knock
  tick: (v, p) => tone(392 * step(p), 0.07, 0.05 * v, { type: 'triangle' }), // one number arriving
  note: (v, p) => { tone(262 * step(p), 0.35, 0.09 * v); tone(524 * step(p), 0.22, 0.03 * v); }, // a word or a stage
  valve: (v, p) => { tone(150 + 90 * p, 0.12, 0.14 * v, { to: 80 }); air(900, 300, 0.1, 0.05 * v); }, // a gate moving
  whoosh: v => air(300, 1500, 0.38, 0.1 * v), // a signal travelling
  good: () => [0, 0.09, 0.18].forEach((w, i) => tone([523, 659, 784][i], 0.3, 0.09, { wait: w })),
  bad: () => { tone(220, 0.25, 0.09, { to: 165 }); },
};
// v is loudness from 0 to 1, p is pitch from 0 to 1.
export function snd(kind, v = 1, p = 0.5) { if (!on || !ctx || ctx.state !== 'running' || document.hidden) return; const t = ctx.currentTime; if (t - (last[kind] ?? -1) < (GAP[kind] ?? 0.1)) return; last[kind] = t; MAKE[kind](Math.max(0.05, Math.min(1, v)), Math.max(0, Math.min(1, p))); }
export const sound = { get on() { return on; }, toggle() { on = !on; try { localStorage.setItem(KEY, on ? 'on' : 'off'); } catch { /* private mode */ } if (on) { start(); setTimeout(() => snd('good'), 60); } return on; } };
