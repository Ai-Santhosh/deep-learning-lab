// Four fair tests of a plain ANN. It learns a pattern in one place, then meets the same pattern in other places.
// The comparison network learns from exactly the same examples.
import { Net, rng, gauss } from './net.js';
const soft = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
const init = (n, k, r) => Float64Array.from({ length: n }, () => gauss(r) * Math.sqrt(k));
class Adam { constructor(ps) { this.ps = ps; this.m = ps.map(p => new Float64Array(p.length)); this.v = ps.map(p => new Float64Array(p.length)); this.t = 0; } zero() { return this.ps.map(p => new Float64Array(p.length)); }
  step(G, lr) { const t = ++this.t, a = 1 - 0.9 ** t, b = 1 - 0.999 ** t; this.ps.forEach((p, k) => { const g = G[k], m = this.m[k], v = this.v[k]; for (let i = 0; i < p.length; i++) { m[i] += 0.1 * (g[i] - m[i]); v[i] += 0.001 * (g[i] * g[i] - v[i]); p[i] -= (lr * m[i]) / a / (Math.sqrt(v[i] / b) + 1e-8); } }); } }
// A one-layer CNN: the same small filters look at every place, and only the strongest match of each one counts.
export class Conv {
  constructor({ rows, cols, fr, fc }, filters, outs, seed) { Object.assign(this, { rows, cols, fr, fc, F: filters, outs, K: fr * fc }); const r = rng(seed); this.W = init(filters * this.K, 2 / this.K, r); this.b = new Float64Array(filters); this.V = init(outs * filters, 1 / filters, r); this.c = new Float64Array(outs); this.opt = new Adam([this.W, this.b, this.V, this.c]); this.at = []; for (let i = 0; i <= rows - fr; i++) for (let j = 0; j <= cols - fc; j++) this.at.push(i * cols + j); }
  get params() { return this.opt.ps.reduce((s, p) => s + p.length, 0); }
  run(x) { const { F, K, fr, fc, cols, W, b } = this, h = new Float64Array(F), w = new Int32Array(F).fill(-1); for (let f = 0; f < F; f++) for (const o of this.at) { let s = b[f]; for (let i = 0; i < fr; i++) for (let j = 0; j < fc; j++) s += W[f * K + i * fc + j] * x[o + i * cols + j]; if (s > h[f]) { h[f] = s; w[f] = o; } } const z = Array.from(this.c); for (let k = 0; k < this.outs; k++) for (let f = 0; f < F; f++) z[k] += this.V[k * F + f] * h[f]; return { p: soft(z), h, w }; }
  grads(batch) { const G = this.opt.zero(), { F, K, fr, fc, cols } = this; for (const { x, y } of batch) { const { p, h, w } = this.run(x), d = p.map((v, k) => (v - (k === y)) / batch.length); for (let k = 0; k < this.outs; k++) { G[3][k] += d[k]; for (let f = 0; f < F; f++) G[2][k * F + f] += d[k] * h[f]; } for (let f = 0; f < F; f++) { if (w[f] < 0) continue; let e = 0; for (let k = 0; k < this.outs; k++) e += d[k] * this.V[k * F + f]; G[1][f] += e; for (let i = 0; i < fr; i++) for (let j = 0; j < fc; j++) G[0][f * K + i * fc + j] += e * x[w[f] + i * cols + j]; } } return G; }
  train(batch, lr) { this.opt.step(this.grads(batch), lr); }
  predict(x) { return this.run(x).p; }
}
// A small RNN: it reads one step at a time and carries a memory forward.
export class Rnn {
  constructor(ins, H, outs, seed) { Object.assign(this, { I: ins, H, outs }); const r = rng(seed); this.U = init(H * ins, 1 / ins, r); this.W = init(H * H, 0.1 / H, r); for (let i = 0; i < H; i++) this.W[i * H + i] += 0.9; this.b = new Float64Array(H); this.V = init(outs * H, 1 / H, r); this.c = new Float64Array(outs); this.opt = new Adam([this.U, this.W, this.b, this.V, this.c]); }
  get params() { return this.opt.ps.reduce((s, p) => s + p.length, 0); }
  run(x) { const { I, H, U, W, b } = this, hs = [new Float64Array(H)]; for (let t = 0; t * I < x.length; t++) { const h = new Float64Array(H), q = hs[t]; for (let i = 0; i < H; i++) { let s = b[i]; for (let j = 0; j < I; j++) { const v = x[t * I + j]; if (v) s += U[i * I + j] * v; } for (let j = 0; j < H; j++) s += W[i * H + j] * q[j]; h[i] = Math.tanh(s); } hs.push(h); } const z = Array.from(this.c), h = hs.at(-1); for (let k = 0; k < this.outs; k++) for (let i = 0; i < H; i++) z[k] += this.V[k * H + i] * h[i]; return { p: soft(z), hs }; }
  grads(batch) { const G = this.opt.zero(), { I, H } = this; for (const { x, y } of batch) { const { p, hs } = this.run(x); let e = new Float64Array(H); for (let k = 0; k < this.outs; k++) { const d = (p[k] - (k === y)) / batch.length; G[4][k] += d; for (let i = 0; i < H; i++) { G[3][k * H + i] += d * hs.at(-1)[i]; e[i] += d * this.V[k * H + i]; } } for (let t = hs.length - 2; t >= 0; t--) { const n = new Float64Array(H); for (let i = 0; i < H; i++) { const d = e[i] * (1 - hs[t + 1][i] ** 2); G[2][i] += d; for (let j = 0; j < I; j++) G[0][i * I + j] += d * x[t * I + j]; for (let j = 0; j < H; j++) { G[1][i * H + j] += d * hs[t][j]; n[j] += d * this.W[i * H + j]; } } e = n; } } return G; }
  train(batch, lr) { const G = this.grads(batch); let n = 0; for (const g of G) for (const v of g) n += v * v; n = Math.sqrt(n); if (n > 1) for (const g of G) for (let i = 0; i < g.length; i++) g[i] /= n; this.opt.step(G, lr); }
  predict(x) { return this.run(x).p; }
}
class Plain { constructor(n, hidden, outs, seed) { this.net = new Net([n, hidden, outs], 'relu', seed, { out: 'softmax', loss: 'cce' }); } get params() { return this.net.params; } train(b, lr) { this.net.train(b, 'adam', lr); } predict(x) { return Array.from(this.net.forward(x).A.at(-1)); } }

export const ROWS = 11, COLS = 21;
const inside = { 0: (x, y, s) => Math.abs(Math.hypot(x, y) - s) < 0.62, 1: (x, y, s) => Math.abs(Math.max(Math.abs(x), Math.abs(y)) - s) < 0.5, 2: (x, y, s) => { const t = (y + s) / (2 * s); return t >= -0.1 && t <= 1.1 && (Math.abs(Math.abs(x) - t * s) < 0.55 || Math.abs(y - s) < 0.5); } };
const image = (kind, at, r) => { const s = r ? 3 + (r() < 0.5) : 4, dy = r ? Math.round(r() * 2 - 1) * (s < 4) : 0, x = new Float64Array(ROWS * COLS); for (let i = 0; i < ROWS; i++) for (let j = 0; j < COLS; j++) x[i * COLS + j] = +inside[kind](j - 10 - at, i - 5 - dy, s) + (r ? gauss(r) * 0.12 : 0); return x; };
export const VOCAB = ['really', 'not', 'good', 'bad', 'the', 'lunch', 'we', 'had', 'today', 'my', 'trip', 'this', 'year', 'our', 'room', 'there', 'that', 'show', 'last', 'night'], FILL = [['the', 'lunch', 'we', 'had', 'today'], ['my', 'trip', 'there', 'this', 'year'], ['our', 'room', 'there', 'last', 'night'], ['that', 'show', 'we', 'had', 'today']];
export const words = (kind, at, f = FILL[0]) => [...f.slice(0, at), ...[['really', 'good'], ['not', 'bad'], ['really', 'bad'], ['not', 'good']][kind], ...f.slice(at)];
const text = (kind, at, r) => { const x = new Float64Array(7 * VOCAB.length), f = r ? Array.from({ length: 5 }, () => VOCAB[4 + ((r() * (VOCAB.length - 4)) | 0)]) : FILL[0]; words(kind, at, f).forEach((w, i) => (x[i * VOCAB.length + VOCAB.indexOf(w)] = 1)); return x; };
export const TICKS = 64, BEEP = 28;
// A short beep whose pitch climbs or drops.
export const chirp = (kind, t, ph = 0) => { const u = t / BEEP, a = kind ? 0.2 : 0.06, b = kind ? 0.06 : 0.2; return Math.sin(Math.PI * u) ** 0.6 * Math.sin(ph + 2 * Math.PI * BEEP * (a * u + ((b - a) * u * u) / 2)); };
const audio = (kind, at, r) => { const x = new Float64Array(TICKS), ph = r ? (r() - 0.5) * 1.2 : 0, g = r ? 0.8 + r() * 0.4 : 1; for (let i = 0; i < TICKS; i++) { const t = i - at; x[i] = (t >= 0 && t < BEEP ? g * chirp(kind, t, ph) : 0) + (r ? gauss(r) * 0.08 : 0); } return x; };
export const LONG = 24, SEES = 8;
const series = (kind, at, r) => { const x = new Float64Array(LONG); for (let i = 0; i < LONG; i++) x[i] = r ? gauss(r) * 0.12 : Math.sin(i * 2.4) * 0.09; x[LONG - 1 - at] += kind ? -1 : 1; return x; };
const between = (a, b) => r => a + Math.floor(r() * (b - a + 1));
// at: every place to test. home: the places seen in training (for time series, the places the ANN's window covers).
export const TESTS = {
  image: { make: image, kinds: 3, label: k => k, min: -6, max: 6, home: [-1, 1], train: between(-1, 1), ann: s => new Plain(ROWS * COLS, 24, 3, s), other: s => new Conv({ rows: ROWS, cols: COLS, fr: 5, fc: 5 }, 12, 3, s), steps: 250, lr: [0.004, 0.015] },
  text: { make: text, kinds: 4, label: k => +(k > 1), min: 0, max: 5, home: [0, 0], train: () => 0, ann: s => new Plain(7 * VOCAB.length, 16, 2, s), other: s => new Conv({ rows: 7, cols: VOCAB.length, fr: 2, fc: VOCAB.length }, 10, 2, s), steps: 250, lr: [0.01, 0.015] },
  audio: { make: audio, kinds: 2, label: k => k, min: 0, max: 36, home: [2, 6], train: between(2, 6), ann: s => new Plain(TICKS, 24, 2, s), other: s => new Conv({ rows: 1, cols: TICKS, fr: 1, fc: 14 }, 12, 2, s), steps: 300, lr: [0.008, 0.015] },
  time: { make: series, kinds: 2, label: k => k, min: 0, max: 20, home: [0, SEES - 1], train: between(0, 20), view: x => x.slice(-SEES), ann: s => new Plain(SEES, 12, 2, s), other: s => new Rnn(1, 8, 2, s), steps: 350, lr: [0.01, 0.01] },
};
const best = p => p.indexOf(Math.max(...p));
export class Trial {
  constructor(id, seed = 1) { const t = TESTS[id]; Object.assign(this, { id, t, step: 0, rand: rng(seed * 77 + 5), ann: t.ann(seed), other: t.other(seed + 50) }); }
  get done() { return this.step >= this.t.steps; }
  learn(n = 1) { const { t, rand } = this; for (; n-- && !this.done; this.step++) { const b = Array.from({ length: 24 }, () => { const k = (rand() * t.kinds) | 0; return { x: t.make(k, t.train(rand), rand), y: t.label(k) }; }); this.ann.train(t.view ? b.map(e => ({ x: t.view(e.x), y: e.y })) : b, t.lr[0]); this.other.train(b, t.lr[1]); } }
  ask(kind, at, r) { const { t } = this, x = t.make(kind, at, r); return { x, y: t.label(kind), ann: this.ann.predict(t.view ? t.view(x) : x), other: this.other.predict(x) }; }
  // Share of right answers at every place, on fresh examples.
  score(n = 40) { const { t } = this, r = rng(4242); return Array.from({ length: t.max - t.min + 1 }, (_, i) => { let a = 0, b = 0; for (let j = 0; j < n; j++) { const q = this.ask(j % t.kinds, t.min + i, r); a += best(q.ann) === q.y; b += best(q.other) === q.y; } return { at: t.min + i, ann: a / n, other: b / n }; }); }
}
