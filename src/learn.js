// The three lessons behind the ANN page: what each activation, loss and optimizer does, with something to move in each.
import { ACT, LOSS } from './engine/net.js';
import { Sim } from './engine/sim.js';
import { LAND, RATE, Walker } from './hill.js';
import { Slope, VX, VY } from './slope.js';
import { POS, NEG } from './look.js';
const INK = '#1b2436', SOFT = '#4f5a70', O = Sim.OPTIONS, n2 = v => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace('-', '−');
export const seg = (label, opts, cur, key = 'set') => `<div class="seg" role="group" aria-label="${label}">${Object.entries(opts).map(([v, t]) => `<button type="button" data-${key}="${v}" aria-pressed="${String(cur) === v}">${t}</button>`).join('')}</div>`;
export const slider = (id, label, min, max, step, v) => `<label class="slide"><span>${label}</span><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${v}" style="--p:${((v - min) / (max - min)) * 100}%"><output></output></label>`;
// The short answer for each lesson, always in view.
export const when = (head, rows) => `<h3>When to use what</h3><div class="scroll"><table class="facts when"><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</table></div>`;
export const WHEN = {
  act: when(['Layer', 'Your case', 'Use'], [['Hidden', 'Almost always, as a first choice', 'ReLU'], ['Hidden', 'Many neurons are stuck at 0', 'Leaky ReLU'], ['Hidden', 'A small network, or an RNN', 'tanh'], ['Output', 'Yes or no', 'Sigmoid'], ['Output', 'One of several groups', 'Softmax'], ['Output', 'Several answers can be true at once', 'Sigmoid on each output'], ['Output', 'Any number', 'Linear']]),
  loss: when(['The answer is', 'Loss', 'Output activation'], [['Yes or no', 'Binary cross-entropy', 'Sigmoid'], ['One of several groups', 'Categorical cross-entropy', 'Softmax'], ['Several can be true at once', 'Binary cross-entropy on each output', 'Sigmoid'], ['A number', 'Squared error (MSE)', 'Linear'], ['A number, with many wild values', 'Absolute error (MAE)', 'Linear'], ['A number, with a few wild values', 'Huber', 'Linear']]),
  opt: when(['Your case', 'Use', 'Why'], [['Not sure, or a first try', 'Adam', 'Works well with little tuning'], ['Image networks, with time to tune', 'Momentum', 'Often ends with the best result on new data'], ['Rare features, such as unusual words', 'AdaGrad', 'Gives rarely used weights bigger steps'], ['RNNs and slopes that keep changing', 'RMSProp', 'Follows recent slopes only'], ['A small, simple problem', 'SGD', 'Easy to understand, nothing extra to set']]),
};
export const fold = list => `<section>${list.map(([q, a]) => `<details name="why"><summary>${q}</summary><div>${a}</div></details>`).join('')}</section>`;
// A canvas sized to its box, with helpers from data units to pixels.
export function plane(cv, x0, x1, y0, y1, pad = 10) { const w = cv.clientWidth, h = cv.clientHeight, d = Math.min(devicePixelRatio, 2); cv.width = w * d; cv.height = h * d; const g = cv.getContext('2d'); g.scale(d, d); g.lineJoin = g.lineCap = 'round'; return { g, w, h, X: x => pad + ((x - x0) / (x1 - x0)) * (w - 2 * pad), Y: y => h - pad - ((y - y0) / (y1 - y0)) * (h - 2 * pad) }; }
function curve({ g, X, Y }, f, x0, x1, color, width = 2.5) { g.strokeStyle = color; g.lineWidth = width; g.beginPath(); for (let i = 0; i <= 160; i++) { const x = x0 + ((x1 - x0) * i) / 160; g.lineTo(X(x), Y(f(x))); } g.stroke(); }
function dot({ g, X, Y }, x, y, color, r = 6) { g.beginPath(); g.arc(X(x), Y(y), r, 0, 7); g.fillStyle = color; g.fill(); g.lineWidth = 2; g.strokeStyle = '#fff'; g.stroke(); }
const axes = ({ g, X, Y, w, h }, x, y) => { g.strokeStyle = '#1b243633'; g.lineWidth = 1; g.beginPath(); g.moveTo(0, Y(y)); g.lineTo(w, Y(y)); g.moveTo(X(x), 0); g.lineTo(X(x), h); g.stroke(); };

// One sum goes into every function at once. Softmax needs rivals, so two other neurons stay at 0.
const FN = { relu: [-1, 5], leaky: [-1, 5], tanh: [-1.2, 1.2], sigmoid: [-0.1, 1.1], softmax: [-0.1, 1.1], linear: [-5, 5] }, soft = z => Math.exp(z) / (Math.exp(z) + 2), SAY = { relu: 'Cuts negatives to 0', leaky: 'Shrinks negatives to a tenth', tanh: 'Squeezes to −1…1', sigmoid: 'Squeezes to 0…1', softmax: 'Shares a total of 1', linear: 'Changes nothing' };
export const FUNCTIONS = `<p>An activation function decides what a neuron passes on. Without one, a network can only draw straight lines. Move the sum and watch how each function reacts.</p>${slider('sum', 'Sum going in', -5, 5, 0.1, 1)}<div class="fns">${Object.keys(FN).map(k => `<figure data-f="${k}"><figcaption>${O.outAct[k]}</figcaption><canvas aria-hidden="true"></canvas><p></p><span>${SAY[k]}</span></figure>`).join('')}</div><p>The slope shows how much error can flow back through the neuron. A slope of 0 means it learns nothing.</p>`;
export function functions(box) {
  const inp = box.querySelector('#sum'), draw = () => { const z = +inp.value; inp.nextElementSibling.textContent = n2(z); for (const el of box.querySelectorAll('[data-f]')) { const k = el.dataset.f, [y0, y1] = FN[k], f = k === 'softmax' ? soft : ACT[k].f, v = f(z), d = k === 'softmax' ? v * (1 - v) : ACT[k].d(z, v), p = plane(el.children[1], -5, 5, y0, y1); axes(p, 0, 0); curve(p, f, -5, 5, INK); dot(p, z, v, z < 0 ? NEG : POS); const t = `Out <b>${n2(v)}</b>, slope <b>${n2(d)}</b>`; el.children[2].innerHTML = t; } };
  inp.oninput = draw; draw(); return draw;
}

const LC = { bce: '#c2361f', mse: INK, mae: '#2f6fdd', huber: '#a12bd6' };
// The one answer that makes the total loss over some numbers smallest.
export const centre = (loss, xs) => { if (loss === 'mse') return xs.reduce((a, b) => a + b) / xs.length; if (loss === 'mae') return [...xs].sort((a, b) => a - b)[xs.length >> 1]; let a = Math.min(...xs), b = Math.max(...xs); for (let i = 0; i < 60; i++) { const m = (a + b) / 2; xs.reduce((s, x) => s + LOSS.huber.d(m, x), 0) > 0 ? (b = m) : (a = m); } return (a + b) / 2; };
const LOSS_WHY = [
  ['Why cross-entropy and not squared error for yes or no?', '<p>Say the right answer is yes, but the network says 1%. It is very wrong, so it should learn a lot. After passing back through the sigmoid, cross-entropy pushes with 0.99. Squared error pushes with only 0.02, because the sigmoid is almost flat there.</p><p>So with squared error, the neurons that are most wrong can learn the slowest.</p>'],
  ['What is categorical cross-entropy?', '<p>It is the same idea for several groups. It looks only at the chance the network gave to the correct group. 90% costs 0.11, 50% costs 0.69 and 1% costs 4.61.</p>'],
  ['MSE, MAE or Huber?', '<p><b>MSE</b> squares each miss, so one big miss outweighs many small ones. <b>MAE</b> counts every miss in proportion, so wild values matter less, but its push never gets gentler near the answer. <b>Huber</b> is squared for small misses and straight for big ones, which gives you both benefits.</p>'],
  ['Is a lower loss the same as higher accuracy?', '<p>No. Accuracy only counts right and wrong. Loss also looks at how sure the network was. Going from 55% sure to 95% sure leaves accuracy the same, but the loss drops.</p>'],
];
export const LOSSES = {
  title: 'Loss functions', step: 2, cta: 'Try it on your network',
  mount(el, wake, st) {
    st.kind ??= 'yes';
    const yes = st.kind === 'yes', keys = yes ? ['bce', 'mse'] : ['mse', 'mae', 'huber'];
    el.innerHTML = `<p>The loss is one number that says how wrong the network is. Training means making it smaller.</p><div class="pickers">${seg('Answer type', { yes: 'Yes or no', num: 'A number' }, st.kind, 'kind')}</div>
      <p>${yes ? 'The right answer is yes. Move the prediction towards no and compare how strongly each loss reacts.' : 'Move the miss, which is the prediction minus the right answer.'}</p>${yes ? slider('pred', 'Prediction', 0.01, 0.99, 0.01, 0.1) : slider('pred', 'Miss', -3, 3, 0.1, 2)}
      <canvas class="plot" role="img" aria-label="Loss for every prediction"></canvas>
      <div class="scroll"><table class="facts"><tr><th>Loss function</th><th>Loss</th><th>Push on the ${yes ? 'neuron' : 'prediction'}</th></tr>${keys.map(k => `<tr><td><i style="background:${LC[k]}"></i>${O.loss[k]}</td><td></td><td></td></tr>`).join('')}</table></div>
      ${yes ? '' : `<h3>One wild value</h3><p>Here are five numbers. Each loss picks the one answer that gives it the smallest total. Move the wild value and see which answers get dragged along.</p>${slider('wild', 'Wild value', 4, 20, 0.5, 12)}<canvas class="line" role="img" aria-label="Five numbers on a line and the answer each loss picks"></canvas><div class="picks"></div>`}${WHEN.loss}${fold(LOSS_WHY)}`;
    const inp = el.querySelector('#pred'), draw = () => {
      const v = +inp.value, p = plane(el.querySelector('.plot'), yes ? 0 : -3, yes ? 1 : 3, 0, yes ? 4.7 : 9, 12), rows = el.querySelectorAll('.facts tr'); inp.nextElementSibling.textContent = yes ? `${Math.round(v * 100)}%` : n2(v); axes(p, 0, 0);
      const F = k => x => (yes ? LOSS[k].f(Math.max(0.0091, x), 1) : LOSS[k].f(x, 0)); for (const k of keys) curve(p, F(k), yes ? 0 : -3, yes ? 1 : 3, LC[k]); for (const k of keys) dot(p, v, F(k)(v), LC[k], 7);
      keys.forEach((k, i) => { const push = Math.abs(yes ? LOSS[k].d(v, 1) * v * (1 - v) : LOSS[k].d(v, 0)); rows[i + 1].children[1].textContent = n2(F(k)(v)); rows[i + 1].children[2].innerHTML = `<span class="push"><b style="width:${Math.min(100, (push / (yes ? 1 : 6)) * 100)}%;background:${LC[k]}"></b></span>${n2(push)}`; });
      const wild = el.querySelector('#wild'); if (!wild) return; const xs = [2, 3, 3.5, 4, +wild.value], q = plane(el.querySelector('.line'), 1, 21, 0, 1, 14), { g, X } = q, mid = q.h * 0.62; wild.nextElementSibling.textContent = n2(xs[4]); g.strokeStyle = '#1b243655'; g.lineWidth = 1; g.beginPath(); g.moveTo(X(1), mid); g.lineTo(X(21), mid); g.stroke();
      xs.forEach((x, i) => { g.beginPath(); g.arc(X(x), mid, 7, 0, 7); g.fillStyle = i === 4 ? '#b9770a' : '#8d97aa'; g.fill(); }); const picks = keys.map(k => [k, centre(k, xs)]); for (const [k, c] of picks) { g.strokeStyle = LC[k]; g.lineWidth = k === 'mae' ? 9 : 3; g.beginPath(); g.moveTo(X(c), 12); g.lineTo(X(c), mid + 20); g.stroke(); }
      el.querySelector('.picks').innerHTML = picks.map(([k, c]) => `<span><i style="background:${LC[k]}"></i>${k === 'huber' ? 'Huber' : k.toUpperCase()} picks <b>${n2(c)}</b></span>`).join('');
    };
    el.oninput = draw; el.onclick = e => { const k = e.target.closest('[data-kind]')?.dataset.kind; if (k) { st.kind = k; LOSSES.mount(el, wake, st); el.querySelector(`[data-kind=${k}]`).focus(); } }; draw(); st.draw = draw; return { frame: () => false, draw: () => st.draw() };
  },
};

const OC = { sgd: INK, momentum: '#f2553d', adagrad: '#b9770a', rmsprop: '#2f6fdd', adam: '#a12bd6' }, TIMES = [0.25, 0.5, 1, 2, 4, 8], MAX = 400;
const TELL = { hill: 'They start near the top of a hill. The first steps are slow, because it is almost flat there, and then they pick up speed on the way down.', bowl: 'An easy landscape. With the usual learning rate every optimizer gets there, and plain SGD is the quickest.', valley: 'Steep across, but almost flat along the floor. Plain SGD crawls, because its step is only as big as the slope.', dip: 'A small dip lies on the way. With the usual learning rate, Momentum and Adam roll through it and the other three get stuck.' };
const OPT_WHY = [
  ['What does an optimizer do?', '<p>Backpropagation finds the slope for every weight. The optimizer decides how far to move each weight, using that slope and sometimes its memory of earlier ones.</p>'],
  ['How is each one different?', '<table><tr><th>Optimizer</th><th>What it adds</th><th>Watch out for</th></tr><tr><td>SGD</td><td>Step = learning rate × slope</td><td>Slow on flat ground, stops in small dips</td></tr><tr><td>Momentum</td><td>Keeps rolling in the same direction</td><td>Can shoot past the minimum and swing back</td></tr><tr><td>AdaGrad</td><td>A separate step size for each weight</td><td>Steps only ever shrink, so it can stall</td></tr><tr><td>RMSProp</td><td>Like AdaGrad, but forgets old slopes</td><td>Keeps jittering near the minimum</td></tr><tr><td>Adam</td><td>Momentum and RMSProp together</td><td>Can overshoot a little</td></tr></table>'],
  ['Full batch, mini-batch or one example?', '<p><b>Full batch</b> uses all the data for one step. The direction is exact, but each step is slow. <b>One example</b> at a time is fast but wanders. <b>Mini-batch</b>, often 16 to 256 examples, is the usual balance.</p><p>The wandering is not all bad. It can shake the network out of a small dip.</p>'],
  ['What if the learning rate is wrong?', '<p>On the long valley, plain SGD needs 264 steps. With a quarter of the learning rate it does not arrive in 400 steps. With 4 times the rate it needs only 65. With 8 times it flies off and never comes back.</p><p>Too small is slow, and too big breaks training. Move the slider above to see it.</p>'],
];
let kept; // one 3D view, reused every time the lesson opens
export const OPTS = {
  title: 'Optimizers', step: 3, cta: 'Try it on your network',
  mount(el, wake, st) {
    st.land ??= 'hill'; st.noise ??= 'full'; st.rate ??= 2; st.pace ??= 18; let W, time = 0, on = true, last = 0, wait = 0;
    el.innerHTML = `<p>Think of the loss as a landscape. The height is the loss, and the optimizer rolls downhill to the lowest point. The arrow on each ball shows the gradient: it points downhill, and it is longer where the ground is steeper.</p><div class="pickers">${seg('Landscape', Object.fromEntries(Object.entries(LAND).map(([k, l]) => [k, l.name])), st.land, 'land')}${seg('Data per step', { full: 'Full batch', mini: 'Mini-batch', one: 'One example' }, st.noise, 'noise')}</div><p class="tell"></p>
      <canvas class="land" role="img" aria-label="3D loss landscape with one ball per optimizer rolling downhill"></canvas><div class="runner"><button type="button" class="pill" data-run></button><button type="button" class="link" data-again>Start again</button>${slider('rate', 'Learning rate', 0, 5, 1, st.rate)}${seg('Speed', { 6: 'Slow', 18: 'Normal', 60: 'Fast' }, st.pace, 'pace')}</div>
      <div class="scroll"><table class="facts"><tr><th>Optimizer</th><th>Learning rate</th><th>Loss</th><th>Lowest point</th></tr>${Object.keys(RATE).map(k => `<tr><td><i style="background:${OC[k]}"></i>${O.opt[k]}</td><td></td><td></td><td></td></tr>`).join('')}</table></div><p>Click the surface to drop the balls somewhere else, or drag to look around. The green ring marks the lowest point. Each optimizer has its own usual learning rate, and the slider scales all of them. Batch size is imitated here by adding random error to the slope.</p>${WHEN.opt}${fold(OPT_WHY)}`;
    const run = el.querySelector('[data-run]'), rate = el.querySelector('#rate'), slope = (kept ??= new Slope(el.querySelector('.land'), OC)); slope.onPick = p => { st.from = p; start(); }; el.querySelector('.land').replaceWith(slope.canvas);
    const facts = () => { W.forEach((w, i) => { const c = el.querySelectorAll('.facts tr')[i + 1].children, away = Math.abs(w.p[0]) > VX || Math.abs(w.p[1]) > VY; c[1].textContent = +w.lr.toPrecision(3); c[2].textContent = away ? 'Very high' : n2(w.loss - w.land.f(...w.land.end)); c[3].textContent = w.done ? `Reached in ${w.done} steps` : away ? 'Flew off' : w.t >= MAX ? `Not in ${MAX} steps` : `Step ${w.t}`; }); run.textContent = W[0].t >= MAX ? 'Roll again' : on ? 'Pause' : 'Roll'; };
    const start = () => { W = Object.keys(RATE).map(k => new Walker(k, st.land, TIMES[st.rate], st.noise, st.from)); time = last = 0; wait = 0.7; slope.start(W); rate.nextElementSibling.textContent = st.rate == 2 ? 'Usual' : `${{ 0.25: '¼', 0.5: '½' }[TIMES[st.rate]] ?? TIMES[st.rate]}×`; on = true; facts(); wake(); };
    const show = () => { el.querySelector('.tell').textContent = TELL[st.land]; slope.shape(LAND[st.land]); };
    rate.oninput = () => { st.rate = +rate.value; start(); };
    el.oninput = null; el.onclick = e => { const b = e.target.closest('button'); if (!b) return; const { land, noise, pace } = b.dataset; if (pace) st.pace = +pace; if (land) { st.land = land; st.from = null; show(); } if (noise) st.noise = noise; if (land || noise || pace) { for (const k of ['land', 'noise', 'pace']) for (const q of el.querySelectorAll(`[data-${k}]`)) q.setAttribute('aria-pressed', q.dataset[k] === String(st[k])); if (!pace) start(); } else if ('again' in b.dataset || ('run' in b.dataset && W[0].t >= MAX)) start(); else if ('run' in b.dataset) { on = !on; facts(); } };
    show(); start(); if (matchMedia('(prefers-reduced-motion: reduce)').matches) { on = false; wait = 0; slope.settle(); facts(); }
    return {
      draw: () => slope.render(),
      // The balls drop onto the surface first, then the optimizers start stepping.
      frame(dt) { dt = Math.min(0.04, Math.max(0.001, dt)); if (on) { if (wait > 0) wait -= dt; else if (time < MAX) { time = Math.min(MAX, time + dt * st.pace); while (last < time && W[0].t < MAX) { last++; W.forEach(w => w.step()); } facts(); } for (let i = 0; i < 2; i++) slope.tick(dt / 2, last ? 1 - (last - time) : 0); } slope.render(); return true; },
    };
  },
};
