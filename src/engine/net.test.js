import test from 'node:test'; import assert from 'node:assert/strict';
import { Net, makeData, rng } from './net.js';
import { Sim } from './sim.js';
const check = (n, d, tol = 1e-5, masks) => {
  const g = n.gradients(d, masks), h = 1e-6, total = () => { const { A } = n.pass(d, masks); return d.reduce((t, p, e) => t + n.lossOf(A.at(-1)[e], p.y), 0) / d.length + n.penalty(); };
  for (const k of ['W', 'b', 'g', 'q']) for (let l = 1; l < n.sizes.length; l++) for (let i = 0; i < n[k][l].length; i++) {
    const o = n[k][l][i]; n[k][l][i] = o + h; const a = total(); n[k][l][i] = o - h; const b = total(); n[k][l][i] = o; const want = (k === 'g' || k === 'q') && !n.bn ? 0 : (a - b) / (2 * h);
    assert.ok(Math.abs(want - g[k][l][i]) < tol, `${n.act} ${n.loss} ${k}${l}[${i}] ${want} ${g[k][l][i]}`);
  }
};
test('backprop matches numerical gradients', () => { for (const act of ['tanh', 'sigmoid', 'relu', 'leaky', 'linear']) check(new Net([2, 4, 3, 1], act, 5), makeData('moons', 12)); });
test('gradients hold for every output, loss, batch norm, dropout and penalty', () => {
  check(new Net([2, 4, 3], 'tanh', 5, { out: 'softmax', loss: 'cce' }), makeData('three', 12));
  for (const loss of ['mse', 'mae', 'huber']) check(new Net([2, 4, 1], 'tanh', 5, { out: 'linear', loss }), makeData('hills', 12));
  check(new Net([2, 4, 1], 'tanh', 5, { loss: 'mse' }), makeData('moons', 12));
  check(new Net([2, 4, 3, 1], 'tanh', 5, { bn: true }), makeData('moons', 12));
  for (const reg of ['l1', 'l2']) check(new Net([2, 4, 3, 1], 'tanh', 5, { reg, lambda: 0.05 }), makeData('moons', 12));
  const n = new Net([2, 6, 5, 1], 'tanh', 5, { drop: 0.4, bn: true }), d = makeData('moons', 12); check(n, d, 1e-5, d.map(() => n.mask()));
});
test('every activation, task and training aid can be learned with', () => {
  const run = (c, steps = 1200) => { const s = new Sim(); s.load(c); s.learn(steps); return s; };
  for (const act of ['tanh', 'relu', 'leaky']) { const s = run({ act, hidden: [6, 4] }); console.log(act, s.acc); assert.ok(s.acc > 0.95); }
  for (const c of [{ data: 'three' }, { data: 'hills', hidden: [8, 6] }, { bn: true }, { drop: 0.2, hidden: [8, 6] }, { loss: 'mse' }]) { const s = run(c); console.log(JSON.stringify(c), s.acc, s.loss); assert.ok(s.acc > 0.9, JSON.stringify(c)); }
});
test('penalties and dropout do what the lessons claim', () => {
  const run = c => { const s = new Sim(); s.load({ data: 'moons', noise: 0.18, count: 40, hidden: [6, 6], ...c }); s.learn(1500); const w = [].concat(...s.net.W.slice(1).map(a => [...a])); return { train: s.loss, test: s.testLoss, size: w.reduce((a, v) => a + Math.abs(v), 0) / w.length, zero: w.filter(v => Math.abs(v) < 0.05).length / w.length }; };
  const o = run({}), l2 = run({ reg: 'l2', lambda: 0.01 }), l1 = run({ reg: 'l1', lambda: 0.01 }), dr = run({ drop: 0.3 }); console.log({ o, l2, l1, dr });
  assert.ok(o.test > o.train * 2); assert.ok(l2.size < o.size && l2.test < o.test); assert.ok(l1.zero > o.zero && l1.zero > l2.zero); assert.ok(dr.test < o.test);
});
const fit = (sizes, data, opt, lr, act = 'tanh', steps = 1500) => {
  const n = new Net(sizes, act, 7), d = makeData(data), r = rng(1);
  for (let s = 0; s < steps; s++) n.train(Array.from({ length: 16 }, () => d[(r() * d.length) | 0]), opt, lr);
  return n.evaluate(d).acc;
};
test('every optimizer learns rings at its default rate', () => {
  for (const [o, lr] of Object.entries(Sim.LR)) { const a = fit([2, 4, 3, 1], 'rings', o, lr); console.log(o, a); assert.ok(a > 0.95, `${o} ${a}`); }
});
test('a perceptron separates a line but cannot learn XOR', () => {
  assert.ok(fit([2, 1], 'line', 'adam', 0.03) > 0.97); assert.ok(fit([2, 1], 'xor', 'adam', 0.03) < 0.8);
  assert.ok(fit([2, 4, 3, 1], 'xor', 'adam', 0.03) > 0.95);
});
test('sim walks forward, loss, backward, update and can scrub', () => {
  const s = new Sim(); s.speed = 2; const seen = new Set(); s.playing = true;
  for (let i = 0; i < 2000; i++) { s.tick(0.02); seen.add(s.seg.k); }
  assert.deepEqual([...seen].sort(), ['backward', 'forward', 'loss', 'update']);
  assert.ok(s.history.length > 20); s.toggleFeature('x12'); assert.equal(s.net.sizes[0], 3); assert.equal(s.maps[1].length, 4);
  s.set('data', 'three'); assert.equal(s.net.sizes.at(-1), 3); s.load({ hidden: [], only: 'forward' }); s.toggle(); const k = new Set(); for (let i = 0; i < 400; i++) { s.tick(0.02); k.add(s.seg.k); } assert.deepEqual([...k].sort(), ['forward', 'loss']); assert.equal(s.step, 0);
});
test('physics: pearls settle at home, bounce off each other and never blow up', async () => {
  const { Physics } = await import('../physics.js'), { Vector3 } = await import('three'); const V = (x, y, z = 0) => new Vector3(x, y, z), ball = (x, y) => ({ p: V(x, y + 3, 1), v: V(0, 0), push: V(0, 0), h: V(x, y), held: null, wait: 0, live: true, size: 1 });
  const layers = [2, 8, 8, 8, 1].map((n, l) => Array.from({ length: n }, (_, i) => ball(l * 2.25, i * -1.28))), wires = []; for (let l = 1; l < 5; l++) for (const a of layers[l - 1]) for (const b of layers[l]) wires.push({ a, b, m: V(0, 0), mv: V(0, 0), k: 1, share: 8 });
  const w = new Physics(), all = layers.flat(); w.set(all, wires); all[4].held = V(2.25, 5); for (let i = 0; i < 60; i++) w.tick(1 / 60); all[4].held = null; let fastest = 0; for (let i = 0; i < 360; i++) { w.tick(1 / 60); fastest = Math.max(fastest, ...all.map(o => o.v.length())); }
  assert.ok(fastest < 60, 'speed ' + fastest); for (const o of all) assert.ok(o.p.distanceTo(o.h) < 0.03, 'off by ' + o.p.distanceTo(o.h));
});
test('one neuron learns AND and OR but never all of XOR; a hidden layer does', () => {
  for (const g of ['and', 'or']) assert.equal(fit([2, 1], g, 'adam', 0.1), 1, g); const x = fit([2, 1], 'xorgate', 'adam', 0.1); console.log('xor', x); assert.ok(x <= 0.76, 'xor ' + x); assert.equal(fit([2, 4, 1], 'xorgate', 'adam', 0.03), 1);
});
test('a perceptron never backpropagates: its update is exactly learning rate x error x input', () => {
  const run = sizes => { const n = new Net(sizes, 'tanh', 5); let calls = 0; const pull = n.pull.bind(n); n.pull = (...a) => { calls++; return pull(...a); }; const x = [0.6, -0.6], y = 1, w = [...n.W[1]], b = n.b[1][0], e = y - n.forward(x).A.at(-1)[0]; n.train([{ x, y }], 'sgd', 0.5); return { n, calls, w, b, e, x }; };
  const { n, calls, w, b, e, x } = run([2, 1]); assert.equal(calls, 0); w.forEach((v, i) => assert.ok(Math.abs(n.W[1][i] - (v + 0.5 * e * x[i])) < 1e-12)); assert.ok(Math.abs(n.b[1][0] - (b + 0.5 * e)) < 1e-12);
  assert.ok(run([2, 3, 1]).calls > 0);
});
test('hidden and output activations are independent, with correct gradients and fitting losses', () => {
  for (const out of ['sigmoid', 'tanh', 'relu', 'leaky', 'linear']) for (const loss of ['mse', 'mae', 'huber']) { check(new Net([2, 4, 1], 'sigmoid', 5, { out, loss }), makeData('moons', 12)); check(new Net([2, 4, 3], 'tanh', 5, { out, loss }), makeData('three', 12)); }
  check(new Net([2, 4, 3], 'tanh', 5, { out: 'sigmoid', loss: 'bce' }), makeData('three', 12));
  const s = new Sim(), rows = []; for (const data of ['xor', 'three', 'hills']) { s.load({ data, hidden: [6, 4] }); for (const o of s.outActs) { s.load({ data, hidden: [6, 4] }); s.set('act', 'relu'); s.set('outAct', o); assert.equal(s.act, 'relu'); assert.equal(s.net.act, 'relu'); assert.equal(s.net.out, o); for (const l of s.losses) { s.set('loss', l); s.reset(false); s.learn(1500); assert.ok(Number.isFinite(s.loss)); rows.push(`${data} ${o} ${l} ${s.acc.toFixed(2)}`); } } } console.log(rows.join('\n'));
  s.load({ data: 'three' }); s.set('outAct', 'tanh'); assert.equal(s.loss_, 'mse'); s.set('outAct', 'softmax'); assert.equal(s.loss_, 'cce'); s.set('data', 'hills'); assert.equal(s.outAct, 'linear'); s.set('data', 'xor'); assert.equal(s.outAct, 'sigmoid'); assert.equal(s.loss_, 'bce');
});
test('the activation comparison shows what the explanations say', async () => {
  const { Cell } = await import('../compare.js'), run = (m, l, a, d, s) => { const c = new Cell(m, l, a, d, s); return c.learn(600); }, rows = []; const t0 = performance.now();
  for (const [m, l, acts] of [['hidden', 1, ['relu', 'leaky', 'tanh', 'sigmoid', 'softmax', 'linear']], ['hidden', 5, ['relu', 'leaky', 'tanh', 'sigmoid', 'softmax', 'linear']], ['out', 0, ['sigmoid', 'linear', 'tanh', 'leaky', 'relu']]]) for (const a of acts) rows.push([m, l, a, ...['line', 'xor', 'rings', 'moons', 'three', 'hills'].map(d => run(m, l, a, d).toFixed(2))].join(' ')); console.log(rows.join('\n'), '\nms', performance.now() - t0);
  check(new Net([2, 4, 3, 1], 'softmax', 5), makeData('moons', 12)); const n = new Net([2, 5, 4, 1], 'softmax', 5, { drop: 0.3 }), d = makeData('moons', 12); check(n, d, 1e-5, d.map(() => n.mask()));
});
test('an epoch uses every example exactly once', () => {
  for (const batch of [4, 16, 64, 200]) { const s = new Sim(); s.load({ data: 'xor' }); const seen = []; while (seen.length < 200) seen.push(...s.take(batch)); assert.equal(seen.length, 200); assert.equal(new Set(seen).size, 200); }
});
test('epochs: training stops at the chosen number, continues on play, and works for every batch size', () => {
  for (const batch of [1, 4, 16, 64, 200]) for (const speed of [1, 2, 3]) { const s = new Sim(); s.load({ data: 'xor', hidden: [4], epochs: speed === 1 ? (batch < 16 ? 0.1 : 1) : 10, speed }); s.set('batch', batch); const E = s.epochs, go = () => { s.toggle(); for (let i = 0; i < 60 * 400 && s.playing; i++) s.tick(1 / 60); };
    go(); assert.equal(s.playing, false, `${batch} ${speed}`); assert.ok(s.epoch >= E - 1e-6 && s.epoch < E + Math.max(batch / 200, 1e-6) + 1e-6, `${batch} ${speed} ${s.epoch}`); if (speed > 1) { go(); assert.ok(Math.abs(s.epoch - 2 * E) < 1); } }
  const s = new Sim(); s.load({}); s.toggle(); for (let i = 0; i < 600; i++) s.tick(1 / 60); assert.ok(s.playing); s.reset(); assert.equal(s.epoch, 0);
});
test('the loss and optimizer lessons say what really happens', async () => {
  const { Walker, RATE, LAND } = await import('../hill.js'), { centre } = await import('../learn.js'), { LOSS } = await import('./net.js');
  for (const l of Object.values(LAND)) { const [x, y] = [0.3, -0.4], h = 1e-5, g = l.g(x, y); assert.ok(Math.abs((l.f(x + h, y) - l.f(x - h, y)) / 2 / h - g[0]) < 1e-5 && Math.abs((l.f(x, y + h) - l.f(x, y - h)) / 2 / h - g[1]) < 1e-5); }
  const go = (o, l, k = 1) => { const w = new Walker(o, l, k); for (let i = 0; i < 400; i++) w.step(); return w; }, all = l => Object.fromEntries(Object.keys(RATE).map(o => [o, go(o, l).done]));
  const bowl = all('bowl'), dip = all('dip'); assert.ok(Object.values(bowl).every(v => v >= bowl.sgd && v > 0)); assert.ok(dip.momentum && dip.adam && !dip.sgd && !dip.adagrad && !dip.rmsprop);
  assert.equal(go('sgd', 'valley').done, 264); assert.equal(go('sgd', 'valley', 0.25).done, 0); assert.equal(go('sgd', 'valley', 4).done, 65); assert.ok(Math.abs(go('sgd', 'valley', 8).p[1]) > 5);
  const push = k => Math.abs(LOSS[k].d(0.01, 1) * 0.01 * 0.99); assert.equal(push('bce').toFixed(2), '0.99'); assert.equal(push('mse').toFixed(2), '0.02'); assert.deepEqual([0.9, 0.5, 0.01].map(p => LOSS.cce.f(p, 1).toFixed(2)), ['0.11', '0.69', '4.61']);
  const xs = [2, 3, 3.5, 4, 12]; assert.equal(centre('mae', xs), 3.5); assert.ok(centre('mse', xs) > centre('huber', xs)); for (const k of ['mse', 'mae', 'huber']) { const T = c => xs.reduce((s, x) => s + LOSS[k].f(c, x), 0), c = centre(k, xs); assert.ok(T(c) <= T(c + 0.01) + 1e-9 && T(c) <= T(c - 0.01) + 1e-9); }
});
test('on the hill every optimizer walks down and stays on the landscape', async () => { const { Walker, RATE } = await import('../hill.js'); for (const l of ['hill', 'bowl', 'valley', 'dip']) for (const o of Object.keys(RATE)) { const w = new Walker(o, l); for (let i = 0; i < 400; i++) { w.step(); assert.ok(Math.abs(w.p[0]) < 2.5 && Math.abs(w.p[1]) < 1.4, `${o} ${l} ${w.p}`); } if (l === 'hill') assert.ok(w.done, o); } });
test('limits: the ANN only knows the place it trained in, the other network knows every place', async () => {
  const { Trial, TESTS, Conv, Rnn } = await import('./limits.js'), avg = a => a.reduce((x, y) => x + y, 0) / a.length;
  const R = rng(5), b3 = [0, 1, 1].map(y => ({ y, x: Float64Array.from({ length: 12 }, () => R() - 0.3) })); for (const m of [new Conv({ rows: 3, cols: 4, fr: 2, fc: 2 }, 5, 2, 3), new Rnn(3, 4, 2, 3)]) { const L = () => avg(b3.map(e => -Math.log(m.predict(e.x)[e.y]))), G = m.grads(b3); m.opt.ps.forEach((p, k) => p.forEach((v, i) => { p[i] = v + 1e-5; const a = L(); p[i] = v - 1e-5; const c = L(); p[i] = v; assert.ok(Math.abs((a - c) / 2e-5 - G[k][i]) < 1e-5); })); }
  for (const id of Object.keys(TESTS)) { const T = new Trial(id); T.learn(1e9); const s = T.score(), [a, b] = TESTS[id].home, home = s.filter(q => q.at >= a && q.at <= b), away = s.filter(q => q.at < a || q.at > b); assert.ok(avg(home.map(q => q.ann)) > 0.97, id); assert.ok(avg(away.map(q => q.ann)) < 0.62, id); assert.ok(avg(away.map(q => q.other)) > 0.97, id);
    for (let k = 0; k < TESTS[id].kinds; k++) { const row = s.map(({ at }) => { const q = T.ask(k, at); return [q.ann, q.other].map(p => (p.indexOf(Math.max(...p)) === q.y ? '+' : '-')); }); console.log(id, k, 'ann', row.map(r => r[0]).join(''), 'other', row.map(r => r[1]).join('')); } }
});
