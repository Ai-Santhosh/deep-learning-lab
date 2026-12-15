// Playback shared by every deep page: a list of named stages that play, pause, step and speed up.
export const RATES = [0.4, 1, 2.6, 9];
export class Flow {
  constructor(world) { Object.assign(this, { world, t: 0, playing: false, speed: 1, stages: [], stop: null, from: 0, until: null }); }
  // A step can play only part of the flow: from and until mark that part.
  get end() { return this.until ?? this.stages.length; }
  get at() { return Math.min(this.end - 1, Math.floor(this.t)); }
  get part() { return Math.min(1, this.t - this.at); }
  get phase() { return this.t >= this.end ? 'Done' : this.stages[this.at]?.name ?? ''; }
  toggle() { if (!this.playing && this.t >= this.end) { this.t = this.from; this.rewound?.(); } if (!this.playing && Number.isInteger(this.t)) this.enter?.(this.at); this.playing = !this.playing; this.stop = null; }
  stepOnce() { if (this.t >= this.end) { this.t = this.from; this.rewound?.(); } if (Number.isInteger(this.t)) this.enter?.(this.at); this.stop = Math.floor(this.t) + 1; this.playing = true; }
  restart() { this.t = this.from; this.playing = false; this.rewound?.(); this.apply?.(); }
  advance(dt) { if (!this.playing) return; let left = dt * RATES[this.speed]; while (left > 1e-6 && this.playing) { const k = this.at, time = this.stages[k].time, room = (k + 1 - this.t) * time, use = Math.min(room, left); this.t += use / time; left -= use; if (this.t >= k + 1 - 1e-6) { this.t = k + 1; if (this.t >= this.end) { this.playing = false; this.finished?.(); } else if (this.stop !== null && this.t >= this.stop) { this.playing = false; this.stop = null; } else this.enter?.(this.t); } } }
}
Object.assign(Flow.prototype, { reset() { this.restart(); }, setSpeed(i) { this.speed = +i; } });
