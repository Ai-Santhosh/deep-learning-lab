// The real networks behind the CNN, RNN, LSTM, GRU and Transformer pages, and the data they learn from.
import { rng, gauss } from './net.js';
import { T, param, matmul, add, mul, tanh, sigmoid, relu, flip, scale, transpose, rows, stack, beside, flat, softmax, layernorm, conv, pool, xent, backward, quiet, Adam, unpack } from './tape.js';
export { quiet } from './tape.js';
class Model {
  get params() { return this.ps.reduce((s, p) => s + p.d.length, 0); }
  load(d) { unpack(this.ps, d); return this; }
  // One training step on a batch. loss(example) builds the recorded loss of one example.
  train(batch, lr) { this.opt ??= new Adam(this.ps); let s = 0; for (const e of batch) { const l = this.loss(e); backward(l); s += l.d[0] / batch.length; } this.opt.step(lr, 1 / batch.length); return s; }
}

// ---- Handwritten digits, drawn with wobbly strokes so there is an endless supply of new ones.
export const SIZE = 16;
const A = (cx, cy, rx, ry, a, b, n = 14) => Array.from({ length: n + 1 }, (_, i) => { const t = ((a + ((b - a) * i) / n) * Math.PI) / 180; return [cx + rx * Math.cos(t), cy + ry * Math.sin(t)]; });
const STROKES = [
  [[A(0.5, 0.5, 0.25, 0.36, 0, 360, 22)]], [[[[0.36, 0.28], [0.52, 0.14], [0.52, 0.86]]], [[[0.5, 0.14], [0.5, 0.86]]]], [[[...A(0.5, 0.34, 0.22, 0.2, 190, 380), [0.28, 0.85], [0.74, 0.85]]]], [[[...A(0.46, 0.32, 0.22, 0.18, 200, 450), ...A(0.46, 0.67, 0.25, 0.19, 270, 515)]]],
  [[[[0.58, 0.14], [0.26, 0.6], [0.78, 0.6]], [[0.6, 0.36], [0.6, 0.88]]], [[[0.3, 0.16], [0.28, 0.5], [0.7, 0.5]], [[0.68, 0.16], [0.68, 0.88]]]], [[[[0.7, 0.15], [0.34, 0.15], [0.31, 0.46], ...A(0.47, 0.64, 0.24, 0.21, 235, 500)]]], [[[[0.62, 0.13], [0.4, 0.34], ...A(0.5, 0.65, 0.22, 0.2, 180, 540, 20)]]],
  [[[[0.27, 0.16], [0.74, 0.16], [0.44, 0.87]]]], [[A(0.5, 0.32, 0.18, 0.17, 0, 360, 18), A(0.5, 0.68, 0.22, 0.19, 0, 360, 18)]], [[A(0.48, 0.34, 0.2, 0.19, 0, 360, 18), [[0.68, 0.34], [0.66, 0.6], [0.56, 0.87]]]],
];
// Paint strokes (points from 0 to 1) onto the pixel grid.
export function paint(strokes, width = 0.055) { const x = new Float32Array(SIZE * SIZE), w = width * SIZE; for (let i = 0; i < SIZE; i++) for (let j = 0; j < SIZE; j++) { let m = 99; for (const s of strokes) for (let k = 0; k < Math.max(1, s.length - 1); k++) { const a = s[k], b = s[k + 1] ?? a, ax = a[0] * SIZE, ay = a[1] * SIZE, dx = b[0] * SIZE - ax, dy = b[1] * SIZE - ay, px = j + 0.5 - ax, py = i + 0.5 - ay, t = Math.max(0, Math.min(1, (px * dx + py * dy) / (dx * dx + dy * dy || 1))); m = Math.min(m, Math.hypot(px - t * dx, py - t * dy)); } x[i * SIZE + j] = Math.max(0, Math.min(1, w + 0.5 - m)); } return x; }
export function digit(y, r) { const all = STROKES[y], s = all[r ? (r() * all.length) | 0 : 0]; if (!r) return paint(s); const a = gauss(r) * 0.14, kx = 0.85 + r() * 0.35, ky = 0.8 + r() * 0.35, sh = gauss(r) * 0.12, tx = gauss(r) * 0.045, ty = gauss(r) * 0.045, w1 = r() * 6, w2 = r() * 6, w = r() * 0.04; return paint(s.map(l => l.map(([x, y]) => { x -= 0.5; y -= 0.5; x += w * Math.sin(7 * y + w1); y += w * Math.sin(7 * x + w2); x = x * kx + sh * y; y *= ky; return [0.5 + tx + x * Math.cos(a) - y * Math.sin(a), 0.5 + ty + x * Math.sin(a) + y * Math.cos(a)]; })), 0.04 + r() * 0.04); }
export class Cnn extends Model {
  constructor(seed = 1, F1 = 6, F2 = 12) { super(); const r = rng(seed); Object.assign(this, { F1, F2, W1: param(F1, 9, 0.35, r), b1: param(F1, 1), W2: param(F2, 9 * F1, 0.17, r), b2: param(F2, 1), V: param(F2 * 16, 10, 0.07, r), c: param(1, 10) }); this.ps = [this.W1, this.b1, this.W2, this.b2, this.V, this.c]; }
  run(img) { const x = new T(1, SIZE * SIZE, Float32Array.from(img)), z1 = conv(x, this.W1, this.b1, 16, 3), a1 = relu(z1), p1 = pool(a1, 16), z2 = conv(p1, this.W2, this.b2, 8, 3), a2 = relu(z2), p2 = pool(a2, 8), f = flat(p2), z = add(matmul(f, this.V), this.c); return { x, z1, a1, p1, z2, a2, p2, f, z, p: softmax(z) }; }
  loss({ x, y }) { return xent(this.run(x).z, [y]); }
  static batch(r, n) { return Array.from({ length: n }, () => { const y = (r() * 10) | 0; return { x: digit(y, r), y }; }); }
}

// ---- Sentences where an early word decides a much later one.
export const WHO = { king: 'he', queen: 'she', twins: 'they' }, LAND = { france: 'french', spain: 'spanish', japan: 'japanese', india: 'hindi' };
export const FILL = ['after a long winter', 'and many quiet summers', 'near an old bridge', 'with a small garden', 'far from the sea', 'beside a red boat'].map(s => s.split(' '));
export const WORDS = [...new Set(['the', ...Object.keys(WHO), 'grew', 'up', 'in', ...Object.keys(LAND), ...FILL.flat(), 'and', 'now', ...Object.values(WHO), 'can', 'speak', ...Object.values(LAND), '.'])], ID = Object.fromEntries(WORDS.map((w, i) => [w, i]));
export const sentence = (who, land, fills) => ['the', who, 'grew', 'up', 'in', land, ...fills.flatMap(f => FILL[f]), 'and', 'now', WHO[who], 'can', 'speak', LAND[land], '.'];
const any = (r, list) => list[(r() * list.length) | 0];
export const order = (r, n) => { const o = []; while (o.length < n) { const f = (r() * FILL.length) | 0; if (f !== o.at(-1)) o.push(f); } return o; };
export function example(r, max = 5, n = Math.floor(r() * (max + 1))) { const who = any(r, Object.keys(WHO)), land = any(r, Object.keys(LAND)), s = sentence(who, land, order(r, n)), ids = s.map(w => ID[w]); return { ids: ids.slice(0, -1), ys: ids.slice(1), ws: ids.slice(1).map((_, i) => (i === ids.length - 3 || i === ids.length - 6 ? 4 : 0.5)), n }; }
class Reader extends Model { loss({ ids, ys, ws }) { return xent(this.run(ids).z, ys, ws); } predict(ids, o) { return quiet(() => softmax(this.run(ids, o).z)); } }
// Recurrent networks read one word at a time. hold lets a page force a gate open or shut to see what breaks.
export class Recur extends Reader {
  constructor(kind, seed = 1, H = 24, E = 12) {
    super(); const r = rng(seed), V = WORDS.length; Object.assign(this, { kind, H, E, emb: param(V, E, 0.4, r), V: param(H, V, 0.15, r), c: param(1, V) }); this.ps = [this.emb, this.V, this.c]; this.parts = { rnn: ['h'], lstm: ['f', 'i', 'n', 'o'], gru: ['r', 'u', 'n'] }[kind];
    for (const p of this.parts) { const U = param(E, H, 0.25, r), W = param(H, H, 0.12, r), b = param(1, H); if (p === 'h') for (let i = 0; i < H; i++) W.d[i * H + i] += 0.7; if (p === 'f') b.d.fill(1.5); if (p === 'u') b.d.fill(-2.5); this[p] = { U, W, b }; this.ps.push(U, W, b); }
  }
  part(p, x, h) { const { U, W, b } = this[p]; return add(add(matmul(x, U), matmul(h, W)), b); }
  step(x, h, C, hold = {}) {
    const set = (k, g) => (hold[k] === undefined ? g : new T(1, this.H, new Float32Array(this.H).fill(hold[k])));
    if (this.kind === 'rnn') { if (hold.cut) h = new T(1, this.H); return { h: tanh(this.part('h', x, h)), C }; }
    if (this.kind === 'lstm') { const f = set('f', sigmoid(this.part('f', x, h))), i = set('i', sigmoid(this.part('i', x, h))), n = tanh(this.part('n', x, h)), o = set('o', sigmoid(this.part('o', x, h))), keep = mul(f, C), put = mul(i, n); C = add(keep, put); const t = tanh(C); return { h: mul(o, t), C, f, i, n, o, keep, put, t }; }
    const r = set('r', sigmoid(this.part('r', x, h))), u = set('u', sigmoid(this.part('u', x, h))), was = mul(r, h), n = tanh(this.part('n', x, was)), keep = mul(flip(u), h), put = mul(u, n); return { h: add(keep, put), C, r, u, n, was, keep, put };
  }
  run(ids, hold) { let h = new T(1, this.H), C = new T(1, this.H); const steps = [], X = rows(this.emb, ids); for (let t = 0; t < ids.length; t++) { const x = rows(X, [t]), was = { h, C }, s = this.step(x, h, C, hold); h = s.h; C = s.C; steps.push({ ...s, x, was }); } return { steps, z: add(matmul(stack(steps.map(s => s.h)), this.V), this.c) }; }
  // How much the final answer still depends on the memory at every earlier word.
  reach(ids, y) { const q = this.run(ids), w = ids.map((_, i) => +(i === ids.length - 1)), ys = ids.map(() => y), l = xent(q.z, ys, w); backward(l); const out = q.steps.map(s => Math.hypot(...((this.kind === 'lstm' ? s.C : s.h).g ?? [0]))); for (const p of this.ps) p.g?.fill(0); return out; }
}
export const D = 32, HEADS = 2, DEPTH = 2;
export const place = (t, d = D) => Float32Array.from({ length: d }, (_, i) => { const k = t / 200 ** ((2 * (i >> 1)) / d); return 0.6 * (i % 2 ? Math.cos(k) : Math.sin(k)); });
// A small GPT-style Transformer: every word looks back at every earlier word at once.
export class Former extends Reader {
  constructor(seed = 1) { super(); const r = rng(seed), V = WORDS.length, k = D / HEADS, s = 1 / Math.sqrt(D); this.emb = param(V, D, 0.35, r); this.layers = Array.from({ length: DEPTH }, () => ({ heads: Array.from({ length: HEADS }, () => ({ Q: param(D, k, s, r), K: param(D, k, s, r), V: param(D, k, s, r) })), O: param(D, D, s * 0.7, r), F: param(D, 2 * D, s, r), fb: param(1, 2 * D), G: param(2 * D, D, s * 0.5, r), gb: param(1, D), n1: [param(1, D), param(1, D)], n2: [param(1, D), param(1, D)] })); for (const l of this.layers) { l.n1[0].d.fill(1); l.n2[0].d.fill(1); } this.n = [param(1, D), param(1, D)]; this.n[0].d.fill(1); this.U = param(D, V, 0.1, r); this.c = param(1, V); this.ps = [this.emb, this.U, this.c, ...this.n, ...this.layers.flatMap(l => [...l.heads.flatMap(h => [h.Q, h.K, h.V]), l.O, l.F, l.fb, l.G, l.gb, ...l.n1, ...l.n2])]; }
  run(ids, { positions = true, off = [], block = -1 } = {}) {
    const e = rows(this.emb, ids), P = new T(ids.length, D); if (positions) ids.forEach((_, t) => P.d.set(place(t), t * D)); let x = add(e, P); const first = x, layers = [];
    this.layers.forEach((l, n) => { const a = layernorm(x, ...l.n1), heads = l.heads.map((h, i) => { const q = matmul(a, h.Q), k = matmul(a, h.K), v = matmul(a, h.V), score = scale(matmul(q, transpose(k)), 1 / Math.sqrt(D / HEADS)), w = softmax(score, true, block), out = matmul(w, v); return { q, k, v, score, w, out: off.includes(n * HEADS + i) ? new T(out.r, out.c) : out }; }), mixed = matmul(beside(heads.map(h => h.out)), l.O), mid = add(x, mixed), norm2 = layernorm(mid, ...l.n2), wide = add(matmul(norm2, l.F), l.fb), hidden = relu(wide), f = add(matmul(hidden, l.G), l.gb), out = add(mid, f); layers.push({ in: x, norm: a, heads, mixed, mid, norm2, wide, hidden, f, out }); x = out; });
    const last = layernorm(x, ...this.n); return { e, P, first, layers, last, z: add(matmul(last, this.U), this.c) };
  }
}
export const NEW = { cnn: s => new Cnn(s), rnn: s => new Recur('rnn', s), lstm: s => new Recur('lstm', s), gru: s => new Recur('gru', s), former: s => new Former(s) };
const top = (d, a, n) => { let b = 0; for (let i = 1; i < n; i++) if (d[a + i] > d[a + b]) b = i; return b; };
// Share of right answers on fresh examples. For sentences: the language, and the he/she/they word.
export function score(m, r, n = 100, fills) { let ok = 0, who = 0; for (let i = 0; i < n; i++) { if (m instanceof Cnn) { const y = i % 10; ok += top(quiet(() => m.run(digit(y, r))).z.d, 0, 10) === y; continue; } const e = example(r, 5, fills), z = m.predict(e.ids), t = e.ids.length - 2; ok += top(z.d, t * z.c, z.c) === e.ys[t]; who += top(z.d, (t - 3) * z.c, z.c) === e.ys[t - 3]; } return { acc: ok / n, who: who / n }; }
// Training while you watch. Work happens in small slices so the page stays smooth.
export const PLAN = { cnn: [500, 0.006], rnn: [2500, 0.006], lstm: [1200, 0.006], gru: [3000, 0.006], former: [350, 0.004] };
export class Trainer {
  constructor(id, seed = 1) { const [n, lr] = PLAN[id]; Object.assign(this, { id, n, lr, step: 0, hist: [], acc: 0, model: NEW[id](seed), r: rng(seed + 900) }); this.check(); }
  check() { this.acc = score(this.model, rng(7), this.id === 'cnn' ? 100 : 48).acc; }
  get done() { return this.step >= this.n; }
  work(ms) { const end = performance.now() + ms; while (!this.done && performance.now() < end) { const i = ++this.step, l = this.model.train(this.id === 'cnn' ? Cnn.batch(this.r, 16) : Array.from({ length: 16 }, () => example(this.r)), this.lr * Math.min(1, i / 50) * (i > this.n * 0.7 ? 0.3 : 1)); this.ema = this.ema === undefined ? l : this.ema * 0.9 + l * 0.1; if (i % Math.ceil(this.n / 80) === 0 || i === 1) this.hist.push(this.ema); if (i % Math.ceil(this.n / 20) === 0) { this.check(); return; } } }
}
