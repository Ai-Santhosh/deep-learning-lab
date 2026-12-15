// Four loss landscapes with two weights, and the optimizers walking down them. The steps are the network's own (optStep).
import { optStep, rng } from './engine/net.js';
const top = (x, y) => 1.5 * Math.exp(-((x + 1.2) ** 2 + (y - 0.1) ** 2) / 0.7), dip = (x, y) => 0.3 * Math.exp(-((x + 0.5) ** 2 + y * y) / 0.06);
export const LAND = {
  bowl: { name: 'Round bowl', view: [0.25, 1.05, 1], far: 1.08, from: [-1.7, 0.9], end: [1, -0.2], f: (x, y) => 0.5 * ((x - 1) ** 2 + (y + 0.2) ** 2), g: (x, y) => [x - 1, y + 0.2] },
  hill: { name: 'Hill', from: [-1.12, 0.2], end: [0.9, -0.3], f: (x, y) => 0.5 * (0.2 * (x - 0.9) ** 2 + 0.6 * (y + 0.3) ** 2) + top(x, y), g: (x, y) => [0.2 * (x - 0.9) - (top(x, y) * 2 * (x + 1.2)) / 0.7, 0.6 * (y + 0.3) - (top(x, y) * 2 * (y - 0.1)) / 0.7] },
  valley: { name: 'Long valley', view: [1, 0.8, 0.42], far: 1.28, from: [-1.7, 0.9], end: [1.2, 0], f: (x, y) => 0.5 * (0.12 * (x - 1.2) ** 2 + 4 * y * y), g: (x, y) => [0.12 * (x - 1.2), 4 * y] },
  dip: { name: 'Small dip', from: [-1.8, 0.35], end: [1.2, 0], f: (x, y) => 0.5 * (0.3 * (x - 1.2) ** 2 + 1.2 * y * y) - dip(x, y), g: (x, y) => [0.3 * (x - 1.2) + (dip(x, y) * 2 * (x + 0.5)) / 0.06, 1.2 * y + (dip(x, y) * 2 * y) / 0.06] },
};
export const RATE = { sgd: 0.1, momentum: 0.05, adagrad: 0.3, rmsprop: 0.03, adam: 0.1 }, NOISE = { full: 0, mini: 0.25, one: 1 };
export class Walker {
  constructor(opt, land, times = 1, noise = 'full', from) { Object.assign(this, { opt, land: LAND[land], lr: RATE[opt] * times, sigma: NOISE[noise], r: rng(7), m: [0, 0], v: [0, 0], t: 0, done: 0 }); this.p = [...(from ?? this.land.from)]; this.path = [[...this.p]]; }
  get loss() { return this.land.f(...this.p); }
  // The minimum counts as reached once it has stayed close to it for 10 steps.
  step() {
    const g = this.land.g(...this.p).map(v => v + this.sigma * (this.r() + this.r() + this.r() - 1.5) * 2), { p } = this; this.t++; for (const i of [0, 1]) p[i] = Math.max(-9, Math.min(9, p[i] - optStep(this.opt, this.lr, g[i], this.m, this.v, i, this.t))); this.path.push([...p]);
    const near = Math.hypot(p[0] - this.land.end[0], p[1] - this.land.end[1]) < 0.12; this.run = near ? (this.run ?? 0) + 1 : 0; if (!this.done && this.run === 10) this.done = this.t - 9;
  }
}
