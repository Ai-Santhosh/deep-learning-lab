// Turns training into something you can watch: each cycle is forward -> loss -> backward -> update.
import { Net, ACT, makeData, rng } from './net.js';
export const FEATURES = {
  x1: { label: 'x₁', f: p => p[0] }, x2: { label: 'x₂', f: p => p[1] },
  x1s: { label: 'x₁²', f: p => p[0] * p[0] }, x2s: { label: 'x₂²', f: p => p[1] * p[1] }, x12: { label: 'x₁x₂', f: p => p[0] * p[1] },
};
export const GRID = 30; // resolution of every "what has this neuron learned" picture
const DUR = { forward: 0.6, loss: 0.5, backward: 0.6, update: 0.4 };
const NOTES = {
  opt: {
    sgd: 'Plain SGD steps straight down the gradient. It is simple, but it crawls along flat areas.',
    momentum: 'Momentum remembers its direction, so it rolls through flat areas and small bumps.',
    adagrad: 'AdaGrad shrinks the step for weights that have already moved a lot. It can slow down too early.',
    rmsprop: 'RMSProp tracks only recent gradients, so its steps do not fade away the way AdaGrad steps do.',
    adam: 'Adam combines momentum with a step size for each weight. It is a good first choice.',
  },
  data: {
    and: 'AND says 1 only when both inputs are 1. One straight line can cut off that corner.',
    or: 'OR says 1 when at least one input is 1. One straight line can cut off the 0 corner.',
    xorgate: 'XOR says 1 when the inputs differ. Its 1s sit on opposite corners, so no straight line works.',
    line: 'One straight line separates these groups, so a single perceptron is enough.',
    xor: 'No single straight line can split XOR. A perceptron gets stuck here; a hidden layer solves it.',
    rings: 'One group surrounds the other, so the network has to bend its boundary into a loop.',
    moons: 'Two interlocking curves. More hidden neurons give a smoother boundary.',
    three: 'Three groups need three outputs. Softmax turns them into chances that add up to 1.',
    hills: 'Here the answer is a number, not a group. One output with no squashing can reach any value.',
  },
  batch: {
    1: 'One example per step (SGD). The updates are noisy, so the loss jumps around.',
    4: 'Four examples per step. Still noisy, but steadier than one.',
    64: 'Sixty-four examples per step. Smooth steps, and each one costs more work.',
    16: 'Sixteen examples per step (mini-batch). This balances smooth progress with speed.',
    200: 'Every example in every step (full batch). The loss is smooth, but each step costs the most work.',
  },
  loss: {
    bce: 'Binary cross-entropy punishes confident wrong answers very hard. It is the usual choice for yes or no.',
    cce: 'Categorical cross-entropy looks at the chance given to the right class and pushes it towards 1.',
    mse: 'Mean squared error squares every miss, so big misses count far more than small ones.',
    mae: 'Mean absolute error counts every miss in proportion, so a few odd points cannot dominate.',
    huber: 'Huber is squared for small misses and straight for big ones. It is smooth and calm about outliers.',
  },
  reg: {
    none: 'No penalty. The weights may grow as large as they like, and the boundary can wrap around noise.',
    l2: 'L2 pulls every weight towards zero, big ones most. The connections get thinner and the boundary smoother.',
    l1: 'L1 pulls every weight by the same amount, so weak connections fall to about zero and fade out.',
  },
};
// What the network predicts decides its output layer and which losses make sense.
export const TASK = {
  yesno: { outs: 1, out: 'sigmoid', loss: 'bce', data: 'rings' },
  classes: { outs: 3, out: 'softmax', loss: 'cce', data: 'three' },
  number: { outs: 1, out: 'linear', number: true, loss: 'mse', data: 'hills' },
};
export const taskOf = data => (data === 'three' ? 'classes' : data === 'hills' ? 'number' : 'yesno');
const START = { features: ['x1', 'x2'], hidden: [4, 3], act: 'tanh', opt: 'adam', lr: 0.03, batch: 16, data: 'rings', outAct: null, loss: null, noise: 0, count: 200, drop: 0, bn: false, reg: 'none', lambda: 0.01, only: null, seed: 7, speed: 0, epochs: Infinity };
export class Sim {
  static LR = { sgd: 0.3, momentum: 0.1, adagrad: 0.1, rmsprop: 0.01, adam: 0.03 };
  static RATES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3];
  static SPEEDS = [{ label: 'Slow', rate: 0.25 }, { label: 'Normal', rate: 1 }, { label: 'Fast', rate: 1, learn: 36 }, { label: 'Turbo', rate: 2, learn: 300 }];
  static OPTIONS = {
    outAct: { sigmoid: 'Sigmoid', softmax: 'Softmax', tanh: 'tanh', relu: 'ReLU', leaky: 'Leaky ReLU', linear: 'Linear' },
    act: { tanh: 'tanh', relu: 'ReLU', leaky: 'Leaky ReLU', sigmoid: 'Sigmoid', softmax: 'Softmax', linear: 'Linear' },
    opt: { sgd: 'SGD', momentum: 'Momentum', adagrad: 'AdaGrad', rmsprop: 'RMSProp', adam: 'Adam' },
    data: { line: 'Two groups', xor: 'XOR', rings: 'Rings', moons: 'Moons', three: 'Three groups', hills: 'Hills (a number)' },
    epochs: { 10: '10', 25: '25', 50: '50', 100: '100', 250: '250', Infinity: 'No limit' },
    batch: { 1: '1 (SGD)', 4: '4', 16: '16', 64: '64', 200: 'All (full batch)' },
    loss: { bce: 'Binary cross-entropy', cce: 'Categorical cross-entropy', mse: 'Squared error (MSE)', mae: 'Absolute error (MAE)', huber: 'Huber' },
    reg: { none: 'None', l1: 'L1', l2: 'L2' },
  };
  constructor() { this.subs = new Set(); this.load({}); }
  // Set up a whole experiment in one go. Anything not given goes back to its default.
  load(cfg, train = 0) {
    const c = { ...START, ...cfg }; const { hidden, ...rest } = c; Object.assign(this, rest); this.features = [...c.features]; const t = this.task; this.outAct = c.outAct ?? t.out; this.loss_ = c.loss ?? t.loss; if (!this.losses.includes(this.loss_)) this.loss_ = this.losses[0];
    this.sizes = [this.features.length, ...hidden, t.outs]; this.playing = this.stepping = this.hand = false; this.selected = null; this.probe = null; this.note = ''; this.event = null; this.lit = null; this.grown = null;
    this.loadData(); this.reset(false); if (train) { this.learn(train); this.startCycle(); } this.emit('param');
  }
  // Losses that fit the output activation: cross-entropy needs chances between 0 and 1.
  get losses() { return this.task.number ? ['mse', 'mae', 'huber'] : this.outAct === 'softmax' ? ['cce'] : this.outAct === 'sigmoid' ? ['bce', 'mse'] : ['mse', 'mae', 'huber']; }
  // Output activations to choose from, with the usual one first. Softmax needs several outputs to share between.
  get outActs() { const t = this.task; return [t.out, ...Object.keys(Sim.OPTIONS.outAct).filter(k => k !== t.out && (k !== 'softmax' || t.outs > 1))]; }
  get task() { return TASK[taskOf(this.data)]; }
  input(p) { return this.features.map(k => FEATURES[k].f(p)); }
  loadData() { const all = makeData(this.data, this.count + 100, 3, this.noise).map(d => ({ p: d.x, y: d.y, x: this.input(d.x) })); this.points = all.slice(0, this.count); this.test = all.slice(this.count); }
  toggleFeature(k) {
    const on = this.features.includes(k); if (on && this.features.length === 1) return;
    const keep = Object.keys(FEATURES).filter(f => (f === k ? !on : this.features.includes(f))); this.features = keep; this.loadData();
    this.setSizes([keep.length, ...this.sizes.slice(1)], on ? 'One input fewer. The network has to work this shape out for itself.' : `${FEATURES[k].label} is a ready-made curve. A good extra input can do the work of a whole hidden layer.`);
  }
  // Each neuron's response to every point of the input square, scaled to -1..1. Cached until a weight changes.
  get maps() {
    if (this.mapVer === this.version) return this._maps; this.mapVer = this.version; const G = GRID, L = this.sizes.length;
    const M = this.sizes.map(n => Array.from({ length: n }, () => new Float32Array(G * G)));
    for (let k = 0; k < G * G; k++) {
      const { A } = this.net.forward(this.input([((k % G) + 0.5) / G * 2 - 1, (((k / G) | 0) + 0.5) / G * 2 - 1]));
      for (let l = 0; l < L; l++) for (let i = 0; i < A[l].length; i++) { M[l][i][k] = this.scaled(l, A[l][i]); }
    }
    return (this._maps = M);
  }
  // Any activation as -1..1, for colour.
  scaled(l, a) { if (!l) return a; if (l === this.sizes.length - 1) return Math.max(-1, Math.min(1, this.task.number ? a : a * 2 - 1)); return this.act === 'sigmoid' || this.act === 'softmax' ? a * 2 - 1 : this.act === 'tanh' && !this.drop ? a : Math.tanh(a); }
  on(f) { this.subs.add(f); return () => this.subs.delete(f); }
  // Every change announces where in the network it happened, so the scene can point at it.
  tell(l, i, text) { this.event = { l, i, text }; }
  emit(k) { for (const f of this.subs) f(k); }
  reset(say = true) {
    this.net = new Net(this.sizes, this.act, this.seed, { out: this.outAct, number: !!this.task.number, loss: this.loss_, bn: this.bn, drop: this.drop, reg: this.reg, lambda: this.lambda }); this.rand = rng(this.seed + 99);
    this.step = this.epoch = 0; this.queue = []; this.goal = this.playing || this.epochs === Infinity ? this.epochs : 0; this.version = (this.version || 0) + 1; this.history = []; this.record();
    if (this.selected && (this.selected[0] >= this.sizes.length || this.selected[1] >= this.sizes[this.selected[0]])) this.selected = null;
    this.startCycle(); if (say) { this.seed++; this.tell(1, 0, 'New random weights. The network has forgotten everything.'); }
    this.emit('arch');
  }
  record() {
    const e = this.net.evaluate(this.points); this.loss = e.loss; this.acc = e.acc; this.testLoss = this.net.evaluate(this.test).loss;
    this.history.push({ step: this.step, loss: e.loss, test: this.testLoss, acc: e.acc });
    if (this.history.length > 400) this.history = this.history.filter((_, i, a) => i % 2 === 0 || i === a.length - 1);
  }
  startCycle() {
    const L = this.sizes.length; this.sample = this.probe ?? (this.batch === 1 && this.playing ? this.take(1)[0] : this.points[(this.rand() * this.points.length) | 0]);
    this.segs = [];
    for (let g = 0; g < L - 1; g++) this.segs.push({ k: 'forward', g });
    this.segs.push({ k: 'loss' });
    if (this.only !== 'forward') { for (let g = L - 2; g >= 0; g--) this.segs.push({ k: 'backward', g }); this.segs.push({ k: 'update' }); }
    this.mask = this.drop && (this.playing || this.stepping) ? this.net.mask() : null; this.si = 0; this.p = 0; this.refresh();
    const hold = Sim.SPEEDS[this.speed].rate > 1.5 && this.lit?.length === L;
    if (!this.playing && !this.stepping) this.lit = this.sizes.map(() => true); else if (!hold) this.dark();
  }
  // Feed the network a point chosen by hand. The nearest training example supplies the expected answer.
  setProbe(p) {
    if (!p) { this.probe = null; return; } const near = this.points.reduce((b, q) => { const d = Math.hypot(q.p[0] - p[0], q.p[1] - p[1]); return d < b.d ? { d, y: q.y } : b; }, { d: 9 }); this.mask = null;
    this.probe = this.sample = { p, x: this.input(p), y: near.y }; this.refresh(); this.lit = this.sizes.map(() => true);
  }
  dark() { this.lit = this.sizes.map((_, l) => l === 0); }
  refresh() { this.view = this.net.forward(this.sample.x, this.mask); this.view.D = this.net.backward(this.view, this.sample.y); }
  get seg() { return this.segs[this.si]; }
  layerName(l) { return l === 0 ? 'Input' : l === this.sizes.length - 1 ? 'Output' : this.sizes.length === 3 ? 'Hidden' : `Hidden ${l}`; }
  tick(dt) {
    if (!this.playing && !this.stepping) return;
    // Fast speeds keep learning in the background (learn = steps per second) while the stages go on playing.
    const fast = this.playing && Sim.SPEEDS[this.speed].learn; if (fast && (this.due = (this.due ?? 0) + Math.min(dt, 0.05)) > 1 / 12) { this.learn(Math.round(fast * this.due), true); this.due = 0; this.refresh(); }
    this.p += (Math.min(dt, 0.05) * Math.max(this.stepping ? 1 : 0, Sim.SPEEDS[this.speed].rate)) / DUR[this.seg.k];
    if (this.p < 1) return;
    if (this.seg.k === 'forward') this.lit[this.seg.g + 1] = true;
    this.si++; this.p = 0;
    if (this.si >= this.segs.length) this.startCycle();
    else if (this.seg.k === 'update' && !fast) this.learn(1);
    if (this.stepping) { this.stepping = false; this.emit('play'); }
  }
  // The next examples from a shuffled list. One epoch is one pass through the whole list, so its last batch can be smaller.
  take(n) {
    if (!this.queue.length) { const q = (this.queue = [...this.points]); for (let i = q.length - 1; i > 0; i--) { const j = (this.rand() * (i + 1)) | 0; [q[i], q[j]] = [q[j], q[i]]; } }
    return this.queue.splice(0, n);
  }
  learn(n, once) {
    const every = once ? n : Math.max(1, Math.round(n / 10)), N = this.points.length;
    for (let i = 1; i <= n; i++) {
      const b = this.batch === 1 && !once && i === 1 ? [this.sample] : this.take(this.batch);
      this.net.train(b, this.opt, this.lr); this.step++; this.epoch += b.length / N;
      if (this.playing && this.epoch > this.goal - 1e-9) { this.record(); this.finish(); break; }
      if (i % every === 0) this.record();
    }
    this.version++;
  }
  // Playing trains for the chosen number of epochs, then stops. Playing again adds the same number.
  aim() { if (this.epoch > this.goal - 1e-9) this.goal = Math.round(this.epoch) + this.epochs; }
  finish() { this.playing = false; this.si = 0; this.p = 0; this.version++; this.startCycle(); const n = Math.round(this.goal); this.tell('edge', 0, `${n} ${n === 1 ? 'epoch' : 'epochs'} done. ${this.acc >= 0.97 ? 'The network has learned this data.' : 'Press play to train for more, or change something.'}`); this.emit('play'); }
  // Weights start random. Biases start at 0, or at a small 0.1 in front of a ReLU.
  begin() { const zero = this.net.b.slice(1).every(b => b.every(v => !v)); this.tell('edge', 0, `Training starts with random weights and ${zero ? 'every bias at 0' : 'small starting biases'}, so the first answers are only guesses.`); }
  toggle() { if (!this.playing && !this.step) this.begin(); if (!this.playing) this.aim(); this.hand = false; this.playing = !this.playing; this.stepping = false; if (this.playing && !this.si && !this.p) this.startCycle(); this.emit('play'); }
  stepOnce() { this.hand = true; const fresh = !this.si && !this.p; this.playing = false; this.stepping = true; if (fresh) this.startCycle(); this.emit('play'); }
  setSpeed(i) { this.speed = +i; this.emit('param'); }
  set(key, v) {
    if (key === 'batch') v = +v; const was = this.task; let note = NOTES[key]?.[v], where = key === 'data' ? [0, 0] : key === 'act' ? [1, 0] : key === 'loss' || key === 'outAct' ? [this.sizes.length - 1, 0] : ['edge', 0];
    if (key === 'loss') { this.loss_ = this.net.loss = v; this.net.resetOptimizer(); this.measure(); this.history = []; this.record(); this.refresh(); } else this[key] = v;
    if (key === 'epochs') { this.epochs = +v; this.goal = this.epoch; if (this.playing) this.aim(); note = this.epochs === Infinity ? 'Training keeps going until you press pause.' : `One epoch shows the network every example once. With this batch size that is ${Math.ceil(this.points.length / this.batch)} ${this.batch >= this.points.length ? 'update' : 'updates'}.`; }
    if (key === 'opt') { this.lr = Sim.LR[v]; this.net.resetOptimizer(); }
    if (key === 'data' || key === 'noise' || key === 'count') { this.probe = null; this.loadData(); const t = this.task; if (t !== was) { this.outAct = t.out; this.loss_ = t.loss; this.sizes = [...this.sizes.slice(0, -1), t.outs]; this.lit = null; } this.reset(false); if (key === 'noise') { note = v ? 'The groups now overlap. Chasing every stray point is what overfitting means.' : 'Clean data again.'; where = [0, 0]; } }
    if (key === 'act') this.reset(false);
    if (key === 'outAct') { if (!this.losses.includes(this.loss_)) { this.loss_ = this.losses[0]; note = `The loss is now ${Sim.OPTIONS.loss[this.loss_].toLowerCase().replace('(mse)', '(MSE)')}${this.loss_ === 'mse' ? ', because cross-entropy needs chances from 0 to 1' : ''}.`; } this.reset(false); }
    if (key === 'reg' || key === 'lambda') { this.net.reg = this.reg; this.net.lambda = this.lambda; if (key === 'lambda') note = v >= 0.05 ? 'A strong penalty. The weights cannot grow, so the network may become too simple to fit the data.' : v <= 0.001 ? 'A weak penalty. It barely holds the weights back.' : 'The penalty now pulls on every weight at each update.'; }
    if (key === 'drop') { this.net.drop = v; where = [1, 0]; note = !v ? 'No dropout. Every neuron works on every example.' : v > 0.5 ? 'More than half of the hidden neurons are off each time. Too much dropout leaves too little to learn with.' : `Each hidden neuron now has a ${Math.round(v * 100)}% chance to sit out every example.`; this.startCycle(); }
    if (key === 'bn') { this.reset(false); where = [1, 0]; note = v ? (this.batch === 1 ? 'Batch norm needs more than one example per step to measure a mean. Pick a bigger batch.' : 'Each hidden sum is now re-centred and re-scaled using its batch before the activation.') : 'Batch norm is off. Each sum goes straight into the activation.'; }
    if (note) this.tell(...where, note); this.note = ''; this.emit('param');
  }
  measure() { const e = this.net.evaluate(this.points); this.loss = e.loss; this.acc = e.acc; this.testLoss = this.net.evaluate(this.test).loss; }
  setLr(v) {
    this.lr = v;
    this.note = v >= 0.5 ? 'A very large learning rate. The steps can overshoot and the loss may jump or blow up.' : v <= 0.003 ? 'A tiny learning rate. It is stable, but learning takes a very long time.' : 'The learning rate sets how far each update moves the weights.';
    this.tell('edge', 0, this.note); this.note = '';
    this.emit('param');
  }
  setSizes(s, note) {
    const o = this.sizes, L = s.length - 1, l = s.length > o.length ? L - 1 : s.length < o.length ? Math.max(1, L - 1) : Math.max(0, s.findIndex((n, k) => n !== o[k]));
    this.grown = s.length > o.length ? [l, -1] : s.length === o.length && s[l] > o[l] ? [l, s[l] - 1] : null; if (note) this.tell(l, this.grown?.[1] > 0 ? this.grown[1] : 0, note);
    this.sizes = s; this.note = ''; this.lit = null; this.reset(false);
  }
  select(l, i) { this.selected = l == null ? null : [l, i]; this.emit('select'); }
  setWeight(l, j, i, v) {
    if (i < 0) this.net.b[l][j] = v; else this.net.W[l][j * this.sizes[l - 1] + i] = v;
    this.version++; this.refresh(); this.measure();
    this.lit = this.sizes.map(() => true);
    this.note = 'You changed a weight by hand. Watch the boundary move. Training will pull it back if that raised the loss.';
  }
  // Activation in the range -1..1 for display, or 0 while the signal has not arrived yet.
  shown(l, i) {
    return this.lit[l] ? this.scaled(l, this.view.A[l][i]) : 0;
  }
  off(l, i) { return this.mask?.[l] ? !this.mask[l][i] : false; }
  phase() { return this.seg.k; }
  say() {
    const s = this.seg, y = this.sample.y, L = this.sizes.length - 1, A = this.view.A[L], t = this.task, off = this.mask?.[s.g + 1]?.filter(m => !m).length, act = Sim.OPTIONS.act[this.act];
    if (s.k === 'forward') return `${s.g + 1 === L ? 'The output' : L === 2 ? 'The hidden layer' : `Hidden layer ${s.g + 1}`} adds up its weighted inputs${this.bn && s.g + 1 < L ? ', normalizes the sums' : ''} and applies ${s.g + 1 === L ? (this.outAct === 'linear' ? 'nothing more, so any number is possible' : Sim.OPTIONS.outAct[this.outAct].replace('S', 's')) : act}.${off ? ` ${off} ${off === 1 ? 'neuron is' : 'neurons are'} switched off this time.` : ''}`;
    if (s.k === 'loss') return t.outs > 1 ? `The network gives group ${'ABC'[y]} a ${['softmax', 'sigmoid'].includes(this.outAct) ? 'chance' : 'score'} of ${A[y].toFixed(2)}. It should be 1.` : `The network said ${A[0].toFixed(2)}. The right answer is ${t.number ? y.toFixed(2) : y}.`;
    if (s.k === 'backward') return L === 1 ? t.outs > 1 ? 'Each output uses its own error. There is no hidden layer to send it back to.' : `The error is ${y} − ${A[0].toFixed(2)} = ${(y - A[0]).toFixed(2).replace('-', '−')}. It stays in this neuron: there is no hidden layer to send it back to, so this is not backpropagation.` : s.g ? `The error flows back into hidden layer ${s.g}.` : 'The error reaches the first weights.';
    return L === 1 && this.opt === 'sgd' ? 'Each weight changes by learning rate × error × its input. That is the whole learning rule.' : `${Sim.OPTIONS.opt[this.opt]} adjusts every weight to lower the loss.`;
  }
}
