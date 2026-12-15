// The numbers quoted in src/why.js. Run: node scripts/measure.mjs
import { Net, makeData, rng } from '../src/engine/net.js';
const med = a => a.sort((x, y) => x - y)[a.length >> 1], rms = w => Math.hypot(...w) / Math.sqrt(w.length);
console.log('Error signal, first layer / last layer, 5 hidden layers of 6, 40 starts');
for (const a of ['tanh', 'relu', 'leaky', 'sigmoid', 'softmax']) console.log(a, (100 * med(Array.from({ length: 40 }, (_, s) => { const g = new Net([2, 6, 6, 6, 6, 6, 1], a, s + 1).gradients(makeData('rings', 100)); return rms(g.W[1]) / rms(g.W[6]); }))).toFixed(3) + '%');
console.log('Neurons with a negative sum for every example, 40 networks of [8, 8], learning rate 0.3');
for (const a of ['relu', 'leaky']) { let dead = 0, all = 0; for (let s = 1; s <= 40; s++) { const n = new Net([2, 8, 8, 1], a, s), d = makeData('rings'), r = rng(s + 9); for (let i = 0; i < 600; i++) n.train(Array.from({ length: 16 }, () => d[(r() * 200) | 0]), 'adam', 0.3); for (const l of [1, 2]) for (let i = 0; i < 8; i++) { all++; dead += d.every(p => n.forward(p.x).N[l][i] <= 0); } } console.log(a, ((dead / all) * 100).toFixed(1) + '%', a === 'leaky' ? '(not stuck: the slope there is 0.1)' : '(stuck: the slope there is 0)'); }
// Picks the start whose result is the middle one of 9, so the comparison never shows a lucky or unlucky run. Writes src/typical.json.
import { writeFileSync } from 'node:fs';
import { Cell, DATA, HID, OUT, applies } from '../src/compare.js';
const pick = {}; for (const [mode, layers, acts] of [['hidden', 1, HID], ['hidden', 5, HID], ['out', 0, OUT]]) for (const a of acts) for (const d of DATA) if (applies(mode, a, d)) { const r = Array.from({ length: 9 }, (_, s) => [new Cell(mode, layers, a, d, s + 1).learn(600), s + 1]).sort((x, y) => x[0] - y[0])[4]; pick[[mode, layers, a, d].join()] = r[1]; }
writeFileSync(new URL('../src/typical.json', import.meta.url), JSON.stringify(pick));
