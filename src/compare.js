// Every activation on every kind of data, each cell a real network that trains while you watch.
import { Net, makeData, rng } from './engine/net.js';
import { Sim, TASK, taskOf } from './engine/sim.js';
import TYPICAL from './typical.json' with { type: 'json' };
import { WHY } from './why.js';
import { POS, NEG, CLASS } from './look.js';
import { seg, WHEN, FUNCTIONS, functions, LOSSES, OPTS } from './learn.js';
import { LIMITS } from './limits.js';
const N = 26, STEPS = 600, LR = 0.03; export const DATA = ['line', 'xor', 'rings', 'moons', 'three', 'hills'], HID = ['relu', 'leaky', 'tanh', 'sigmoid', 'softmax', 'linear'], OUT = ['sigmoid', 'softmax', 'linear', 'tanh', 'leaky', 'relu'];
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), P = rgb(POS), Q = rgb(NEG), K = CLASS.map(rgb), W = [250, 248, 247];
// Softmax needs several outputs to share between.
export const applies = (mode, act, data) => act !== 'softmax' || mode !== 'out' || taskOf(data) === 'classes';
export const plan = (mode, layers, act, data) => { const t = TASK[taskOf(data)], out = mode === 'out' ? act : t.out; return { hidden: mode === 'out' ? [6, 4] : Array(layers).fill(4), act: mode === 'out' ? 'tanh' : act, outAct: out, loss: out === t.out ? t.loss : out === 'sigmoid' && !t.number ? 'bce' : 'mse', outs: t.outs, number: !!t.number }; };
export class Cell {
  constructor(mode, layers, act, data, seed = TYPICAL[[mode, layers, act, data].join()] ?? 1) { const c = (this.plan = plan(mode, layers, act, data)); Object.assign(this, { act, data, step: 0, points: makeData(data), rand: rng(seed + 9), seed, net: new Net([2, ...c.hidden, c.outs], c.act, seed, { out: c.outAct, loss: c.loss, number: c.number }) }); }
  learn(n) { const { points: d, rand } = this; for (; n-- && this.step < STEPS; this.step++) this.net.train(Array.from({ length: 16 }, () => d[(rand() * d.length) | 0]), 'adam', LR); return (this.acc = this.net.evaluate(d).acc); }
  draw() {
    const x = this.cv.getContext('2d'), im = x.createImageData(N, N); for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) { const a = this.net.forward([((c + 0.5) / N) * 2 - 1, 1 - ((r + 0.5) / N) * 2]).A.at(-1); let q; if (a.length > 1) { q = K[a.indexOf(Math.max(...a))]; q = W.map((w, i) => w + (q[i] - w) * 0.62); } else { const v = Math.max(-1, Math.min(1, this.plan.number ? a[0] : a[0] * 2 - 1)), k = Math.abs(v) ** 0.8 * 0.75; q = W.map((w, i) => w + ((v > 0 ? P : Q)[i] - w) * k); } im.data.set([...q, 255], (r * N + c) * 4); } x.putImageData(im, 0, 0);
    const p = Math.round(this.acc * 100); this.tag.textContent = this.step ? `${p}%` : ''; this.tag.className = this.step < STEPS ? '' : p >= 95 ? 'good' : p < 76 ? 'bad' : 'ok';
  }
}
const saved = {};
export function compare(app, pick) {
  const box = document.createElement('dialog'); box.id = 'compare'; box.setAttribute('aria-labelledby', 'cmp-title'); document.body.append(box); let mode = 'hidden', layers = 5, cells = [], at = 0, raf, topic = 'act', view, was; const TOPIC = { act: { title: 'Activation functions', step: 1, cta: 'Try it on your network' }, loss: LOSSES, opt: OPTS, limit: LIMITS }, state = { loss: {}, opt: {}, limit: { remount: () => render() } };
  const shell = body => `<div class="cmp"><header>${seg('Lesson', { act: 'Activation', loss: 'Loss', opt: 'Optimizer', limit: 'Limits' }, topic, 'topic')}<button type="button" class="round" data-x aria-label="Close">✕</button></header><h2 id="cmp-title" tabindex="-1">${TOPIC[topic].title}</h2>${body}<button type="button" class="pill" data-try>${TOPIC[topic].cta}</button></div>`;
  const render = () => {
    view = null;
    if (topic !== 'act') { cells = []; const top = box.scrollTop; box.innerHTML = shell('<div class="lesson"></div>'); view = TOPIC[topic].mount(box.querySelector('.lesson'), wake, state[topic]); box.scrollTop = top; return; }
    const key = mode + (mode === 'out' ? '' : layers), acts = mode === 'out' ? OUT : HID, top = box.scrollTop; cells = saved[key] ??= acts.flatMap(a => DATA.filter(d => applies(mode, a, d)).map(d => new Cell(mode, mode === 'out' ? 0 : layers, a, d))); at = 0;
    box.innerHTML = shell(`${FUNCTIONS}${WHEN.act}<h3 id="which">Which activation, and why?</h3>
      <div class="pickers">${seg('Layer', { hidden: 'Hidden layers', out: 'Output layer' }, mode)}${mode === 'out' ? '' : seg('Depth', { 1: '1 layer', 5: '5 layers' }, layers)}</div>
      <p>Every picture is a real network learning that data with that activation. Each shows the typical result of 9 random starts. Click one to open it in 3D.${mode === 'out' ? ' A gold ring marks the usual choice.' : ''}</p>
      <div class="scroll"><table class="cells"><thead><tr><td></td>${DATA.map(d => `<th scope="col">${Sim.OPTIONS.data[d].replace(' (a number)', '')}</th>`).join('')}</tr></thead><tbody>${acts.map(a => `<tr><th scope="row">${Sim.OPTIONS.outAct[a]}</th>${DATA.map(d => `<td data-c="${a}|${d}"></td>`).join('')}</tr>`).join('')}</tbody></table></div>
      <section>${WHY[mode].map(([q, a]) => `<details name="why"><summary>${q}</summary><div>${a}</div></details>`).join('')}</section>`);
    view = { draw: functions(box), frame: () => work(11) };
    for (const c of cells) { const td = box.querySelector(`[data-c="${c.act}|${c.data}"]`), b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-label', `Open ${Sim.OPTIONS.outAct[c.act]} on ${Sim.OPTIONS.data[c.data]} in 3D`); c.cv = document.createElement('canvas'); c.cv.width = c.cv.height = N; c.tag = document.createElement('span'); b.append(c.cv, c.tag); if (mode === 'out' && TASK[taskOf(c.data)].out === c.act) b.className = 'usual'; b.onclick = () => { box.close(); pick(c, mode); }; td.append(b); c.acc ??= 0; c.draw(); }
    for (const td of box.querySelectorAll('[data-c]:empty')) { td.textContent = '–'; td.title = 'Softmax needs several outputs to share between.'; }
    box.scrollTop = top;
  };
  // Train a little of every network each frame, so the pictures take shape together.
  const work = ms => { const end = performance.now() + ms; let left = cells.filter(c => c.step < STEPS).length; while (left && performance.now() < end) { const c = cells[at++ % cells.length]; if (c.step >= STEPS) continue; c.learn(30); c.draw(); if (c.step >= STEPS) left--; } return left; };
  const loop = t => { const dt = (t - (was ?? t)) / 1000; was = t; raf = box.open && view?.frame(dt) ? requestAnimationFrame(loop) : 0; if (!raf) was = null; }, wake = () => { raf ||= requestAnimationFrame(loop); };
  const teach = t => { topic = t; render(); box.scrollTop = 0; wake(); }; addEventListener('resize', () => box.open && view?.draw());  box.addEventListener('input', ({ target: i }) => i.type === 'range' && i.style.setProperty('--p', `${((i.value - i.min) / (i.max - i.min)) * 100}%`), true);
  box.onclick = e => { const tp = e.target.closest('[data-topic]')?.dataset.topic; if (tp) { teach(tp); box.querySelector(`[data-topic=${tp}]`).focus(); return; } if (e.target.closest('[data-try]')) { box.close(); app.go(TOPIC[topic].step); return; } const v = e.target.closest('[data-set]')?.dataset.set; if (e.target === box || e.target.closest('[data-x]')) box.close(); else if (v) { if (v === 'hidden' || v === 'out') mode = v; else layers = +v; render(); box.querySelector(`[data-set="${v}"]`).focus(); wake(); } };
  return { box, work, run: s => { for (let i = 0; i < s * 60; i++) view.frame(1 / 60); }, open(m, t = 'act') { topic = t; mode = m ?? 'hidden'; layers = app.sim.sizes.length > 4 ? 5 : 1; if (app.sim.playing) app.sim.toggle(); box.showModal(); render(); box.scrollTop = 0; if (m) box.querySelector('#which')?.scrollIntoView(); box.querySelector('h2').focus({ preventScroll: true }); wake(); } };
}
