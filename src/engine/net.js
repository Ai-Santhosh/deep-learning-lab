// A small, real multilayer perceptron: forward, backprop, five optimizers, dropout, batch norm and L1/L2.
export const ACT = {
  tanh:    { f: z => Math.tanh(z),            d: (z, a) => 1 - a * a },
  relu:    { f: z => (z > 0 ? z : 0),         d: z => (z > 0 ? 1 : 0) },
  leaky:   { f: z => (z > 0 ? z : 0.1 * z),   d: z => (z > 0 ? 1 : 0.1) },
  sigmoid: { f: z => 1 / (1 + Math.exp(-z)),  d: (z, a) => a * (1 - a) },
  linear:  { f: z => z,                       d: () => 1 },
  step:    { f: z => (z >= 0 ? 1 : 0),        d: () => 0 },
};
const clip = q => Math.min(1 - 1e-9, Math.max(1e-9, q));
// Per-output loss and its slope with respect to the prediction a, for a target t.
export const LOSS = {
  bce:   { f: (a, t) => -(t * Math.log(clip(a)) + (1 - t) * Math.log(clip(1 - a))), d: (a, t) => (clip(a) - t) / (clip(a) * clip(1 - a)) },
  cce:   { f: (a, t) => -t * Math.log(clip(a)), d: (a, t) => -t / clip(a) },
  mse:   { f: (a, t) => (a - t) ** 2, d: (a, t) => 2 * (a - t) },
  mae:   { f: (a, t) => Math.abs(a - t), d: (a, t) => Math.sign(a - t) },
  huber: { f: (a, t) => { const e = Math.abs(a - t); return e < 1 ? 0.5 * e * e : e - 0.5; }, d: (a, t) => Math.max(-1, Math.min(1, a - t)) },
  hinge: { f: (a, t) => Math.max(0, 1 - a * t), d: (a, t) => (a * t < 1 ? -t : 0) },
};
export function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
export const gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
const KEYS = ['W', 'b', 'g', 'q'], EPS = 1e-5; // weights, biases, batch-norm scale, batch-norm shift

export class Net {
  constructor(sizes, act = 'tanh', seed = 7, { out = 'sigmoid', number = false, loss = 'bce', bn = false, drop = 0, reg = 'none', lambda = 0 } = {}) {
    Object.assign(this, { sizes, act, out, number, loss, bn, drop, reg, lambda }); for (const k of [...KEYS, 'mu', 'va']) this[k] = [null];
    const r = rng(seed); this.rand = rng(seed + 41);
    for (let l = 1; l < sizes.length; l++) {
      const n = sizes[l], hid = l < sizes.length - 1, s = Math.sqrt((['relu', 'leaky'].includes(hid ? act : out) ? 2 : 1) / sizes[l - 1]);
      this.W[l] = Float64Array.from({ length: n * sizes[l - 1] }, () => gauss(r) * s);
      this.b[l] = new Float64Array(n).fill((hid ? act : out) === 'relu' ? 0.1 : 0);
      this.g[l] = new Float64Array(hid ? n : 0).fill(1); this.q[l] = new Float64Array(hid ? n : 0);
      this.mu[l] = new Float64Array(hid ? n : 0); this.va[l] = new Float64Array(hid ? n : 0).fill(1);
    }
    this.resetOptimizer();
  }
  get params() { let n = 0; for (let l = 1; l < this.sizes.length; l++) n += this.W[l].length + this.b[l].length; return n; }
  resetOptimizer() { const z = () => Object.fromEntries(KEYS.map(k => [k, this[k].map(p => p && new Float64Array(p.length))])); this.t = 0; this.m = z(); this.v = z(); }
  target(y) { const n = this.sizes.at(-1); return n === 1 ? [y] : Array.from({ length: n }, (_, i) => +(i === y)); }
  // Random set of hidden neurons to switch off for one example.
  mask() { const L = this.sizes.length; return this.sizes.map((n, l) => (l && l < L - 1 ? Array.from({ length: n }, () => +(this.rand() >= this.drop)) : null)); }
  activate(l, n) {
    const f = l < this.sizes.length - 1 ? this.act : this.out; if (f !== 'softmax') return n.map(ACT[f].f);
    const m = Math.max(...n), e = n.map(z => Math.exp(z - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s);
  }
  sum(l, A) { const n = this.sizes[l], k = this.sizes[l - 1], z = new Float64Array(n), W = this.W[l]; for (let j = 0; j < n; j++) { let s = this.b[l][j]; for (let i = 0; i < k; i++) s += W[j * k + i] * A[i]; z[j] = s; } return z; }
  norm(l) { return this.bn && l < this.sizes.length - 1; }
  // One example, the way the finished network runs: batch norm uses its running averages.
  forward(x, mask) {
    const A = [Float64Array.from(x)], Z = [null], N = [null], keep = 1 - this.drop;
    for (let l = 1; l < this.sizes.length; l++) {
      Z[l] = this.sum(l, A[l - 1]); N[l] = this.norm(l) ? Z[l].map((z, j) => this.g[l][j] * (z - this.mu[l][j]) / Math.sqrt(this.va[l][j] + EPS) + this.q[l][j]) : Z[l];
      A[l] = this.activate(l, N[l]); if (mask?.[l]) A[l] = A[l].map((a, j) => (a * mask[l][j]) / keep);
    }
    return { A, Z, N, mask };
  }
  // Error at the output's sum. Softmax is only ever paired with categorical cross-entropy.
  outDelta(A, t, N) {
    if ((this.out === 'sigmoid' && this.loss === 'bce') || (this.out === 'softmax' && this.loss === 'cce')) return A.map((a, i) => a - t[i]);
    return A.map((a, i) => LOSS[this.loss].d(a, t[i]) * ACT[this.out].d(N[i], a));
  }
  // Pull an error back through layer l's weights and activation. Returns dLoss/dN for layer l.
  pull(l, D, N, A, mask) {
    const n = this.sizes[l], m = this.sizes[l + 1], W = this.W[l + 1], out = new Float64Array(n), f = ACT[this.act], keep = 1 - this.drop;
    if (!f) { // Softmax ties a layer's neurons together, so each one's slope depends on all the others.
      const a = this.activate(l, N), s = a.map((_, i) => { if (mask?.[l] && !mask[l][i]) return 0; let t = 0; for (let j = 0; j < m; j++) t += W[j * n + i] * D[j]; return mask?.[l] ? t / keep : t; }), mean = s.reduce((t, v, i) => t + v * a[i], 0); return a.map((v, i) => v * (s[i] - mean));
    }
    for (let i = 0; i < n; i++) { if (mask?.[l] && !mask[l][i]) continue; let s = 0; for (let j = 0; j < m; j++) s += W[j * n + i] * D[j]; const k = mask?.[l] ? 1 / keep : 1; out[i] = s * k * f.d(N[i], f.f(N[i])); }
    return out;
  }
  backward({ A, N, mask }, y) {
    const L = this.sizes.length, D = new Array(L); D[L - 1] = this.outDelta(A[L - 1], this.target(y), N[L - 1]);
    for (let l = L - 2; l > 0; l--) { D[l] = this.pull(l, D[l + 1], N[l], A[l], mask); if (this.norm(l)) D[l] = D[l].map((d, j) => (d * this.g[l][j]) / Math.sqrt(this.va[l][j] + EPS)); }
    return D;
  }
  // The whole batch at once, the way training runs: batch norm uses the batch's own mean and spread.
  pass(batch, masks) {
    const M = batch.length, A = [batch.map(p => p.x)], Z = [null], N = [null], H = [null], keep = 1 - this.drop, stat = [null];
    for (let l = 1; l < this.sizes.length; l++) {
      Z[l] = A[l - 1].map(a => this.sum(l, a)); N[l] = Z[l];
      if (this.norm(l)) {
        const n = this.sizes[l], live = M > 1, mu = live ? new Float64Array(n) : this.mu[l], va = live ? new Float64Array(n) : this.va[l];
        if (live) { for (const z of Z[l]) for (let j = 0; j < n; j++) mu[j] += z[j] / M; for (const z of Z[l]) for (let j = 0; j < n; j++) va[j] += (z[j] - mu[j]) ** 2 / M; }
        stat[l] = { mu, va, live }; H[l] = Z[l].map(z => z.map((v, j) => (v - mu[j]) / Math.sqrt(va[j] + EPS))); N[l] = H[l].map(h => h.map((v, j) => this.g[l][j] * v + this.q[l][j]));
      }
      A[l] = N[l].map(n => this.activate(l, n)); if (masks && l < this.sizes.length - 1) A[l] = A[l].map((a, e) => a.map((v, j) => (v * masks[e][l][j]) / keep));
    }
    return { A, Z, N, H, stat, masks };
  }
  penalty() { if (this.reg === 'none') return 0; let s = 0; for (let l = 1; l < this.sizes.length; l++) for (const w of this.W[l]) s += this.reg === 'l1' ? Math.abs(w) : 0.5 * w * w; return s * this.lambda; }
  lossOf(A, y) { const t = this.target(y); let s = 0; for (let i = 0; i < t.length; i++) s += LOSS[this.loss].f(A[i], t[i]); return s; }
  gradients(batch, masks) {
    const M = batch.length, L = this.sizes.length, G = Object.fromEntries(KEYS.map(k => [k, this[k].map(p => p && new Float64Array(p.length))]));
    masks ??= this.drop ? batch.map(() => this.mask()) : null; const P = this.pass(batch, masks); let D = P.A[L - 1].map((a, e) => this.outDelta(a, this.target(batch[e].y), P.N[L - 1][e]));
    for (let l = L - 1; l > 0; l--) {
      if (l < L - 1) D = D.map((d, e) => this.pull(l, d, P.N[l][e], P.A[l][e], masks?.[e]));
      const n = this.sizes[l], k = this.sizes[l - 1];
      if (this.norm(l)) for (let j = 0; j < n; j++) {
        const { va, live } = P.stat[l], sd = Math.sqrt(va[j] + EPS); let s = 0, c = 0;
        for (let e = 0; e < M; e++) { G.g[l][j] += (D[e][j] * P.H[l][e][j]) / M; G.q[l][j] += D[e][j] / M; D[e][j] *= this.g[l][j]; s += D[e][j]; c += D[e][j] * P.H[l][e][j]; }
        for (let e = 0; e < M; e++) D[e][j] = (D[e][j] - (live ? s / M + (P.H[l][e][j] * c) / M : 0)) / sd;
      }
      for (let e = 0; e < M; e++) for (let j = 0; j < n; j++) { const d = D[e][j] / M, a = P.A[l - 1][e]; if (!d) continue; G.b[l][j] += d; for (let i = 0; i < k; i++) G.W[l][j * k + i] += d * a[i]; }
      if (this.reg !== 'none') for (let i = 0; i < G.W[l].length; i++) G.W[l][i] += this.lambda * (this.reg === 'l1' ? Math.sign(this.W[l][i]) : this.W[l][i]);
    }
    G.stat = P.stat; return G;
  }
  train(batch, opt, lr) {
    const G = this.gradients(batch); this.t++;
    for (let l = 1; l < this.sizes.length - 1; l++) if (G.stat[l]?.live) for (let j = 0; j < this.sizes[l]; j++) { this.mu[l][j] += 0.1 * (G.stat[l].mu[j] - this.mu[l][j]); this.va[l][j] += 0.1 * (G.stat[l].va[j] - this.va[l][j]); }
    for (const key of KEYS) for (let l = 1; l < this.sizes.length; l++) { const p = this[key][l]; for (let i = 0; i < p.length; i++) p[i] -= optStep(opt, lr, G[key][l][i], this.m[key][l], this.v[key][l], i, this.t); }
  }
  evaluate(data) {
    let loss = 0, ok = 0; const n = this.sizes.at(-1);
    for (const p of data) { const a = this.forward(p.x).A.at(-1); loss += this.lossOf(a, p.y); ok += n > 1 ? a.indexOf(Math.max(...a)) === p.y : this.number ? Math.abs(a[0] - p.y) < 0.2 : (a[0] > 0.5) === (p.y === 1); }
    return { loss: loss / data.length, acc: ok / data.length };
  }
}
// How far one parameter moves, given its gradient. m and v hold the optimizer's memory.
export function optStep(opt, lr, g, m, v, i, t) {
  const e = 1e-8;
  if (opt === 'sgd') return lr * g;
  if (opt === 'momentum') { m[i] = 0.9 * m[i] + g; return lr * m[i]; }
  if (opt === 'adagrad') { v[i] += g * g; return (lr * g) / (Math.sqrt(v[i]) + e); }
  if (opt === 'rmsprop') { v[i] = 0.9 * v[i] + 0.1 * g * g; return (lr * g) / (Math.sqrt(v[i]) + e); }
  m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g; return (lr * (m[i] / (1 - 0.9 ** t))) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + e);
}

export const hills = p => 0.85 * Math.sin(2.8 * p[0]) * Math.cos(2 * p[1]);
// Logic gates on two inputs. 0 is fed in as -0.6 and 1 as +0.6, with many slightly noisy copies of each row.
export const GATES = { and: (a, b) => a & b, or: (a, b) => a | b, xorgate: (a, b) => a ^ b }, gateInput = v => (v ? 0.6 : -0.6);
export function makeData(kind, n = 200, seed = 3, noise = 0) {
  const r = rng(seed), out = [];
  for (let k = 0; k < n; k++) {
    let y = k % 2, x;
    if (kind === 'line') x = [(y ? 0.45 : -0.45) + gauss(r) * 0.17, (y ? 0.4 : -0.4) + gauss(r) * 0.17];
    else if (GATES[kind]) { const a = (k >> 1) & 1, b = k & 1; y = GATES[kind](a, b); x = [gateInput(a) + gauss(r) * 0.08, gateInput(b) + gauss(r) * 0.08]; }
    else if (kind === 'xor') { const s = r() < 0.5 ? 1 : -1, t = y ? -s : s; x = [s * (0.12 + r() * 0.8), t * (0.12 + r() * 0.8)]; }
    else if (kind === 'moons') { const a = Math.PI * r(); x = y ? [Math.cos(a) * 0.6 - 0.25, Math.sin(a) * 0.75 - 0.2] : [0.3 - Math.cos(a) * 0.6, 0.25 - Math.sin(a) * 0.75]; x = x.map(v => v + gauss(r) * 0.06); }
    else if (kind === 'three') { y = k % 3; const a = (y / 3) * 2 * Math.PI + 0.5; x = [Math.cos(a) * 0.52 + gauss(r) * 0.15, Math.sin(a) * 0.52 + gauss(r) * 0.15]; }
    else if (kind === 'hills') { x = [r() * 1.9 - 0.95, r() * 1.9 - 0.95]; y = hills(x); }
    else { const a = 2 * Math.PI * r(), q = y ? r() * 0.38 : 0.66 + r() * 0.26; x = [Math.cos(a) * q, Math.sin(a) * q]; }
    if (noise) x = x.map(v => v + gauss(r) * noise);
    out.push({ x: x.map(v => Math.max(-0.98, Math.min(0.98, v))), y });
  }
  return out;
}
