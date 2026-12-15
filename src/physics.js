// Real motion for the network. Each pearl is a ball of mass on a spring, every wire is an elastic string,
// and wires pass the tug of one pearl on to its neighbours.
// FEEL is the one dial for how lively everything is: 1 is very bouncy, 0 is still.
import { snd } from './sound.js';
export const FEEL = 0.45;
const H = 1 / 120, SPRING = 55, DRAG = 13 - 8.8 * FEEL, PULL = 26 * FEEL, RADIUS = 0.52, BOUNCE = 0.55 * FEEL;
export class Physics {
  constructor() { this.balls = []; this.wires = []; this.acc = 0; }
  // ball: { p, v, push, h (home), held (point or null), wait (seconds before it drops in), live, size }
  // wire: { a, b (balls), m, mv (middle of the string and its speed), k (0..1 thickness) }
  set(balls, wires) { this.balls = balls; this.wires = wires; for (const w of wires) this.rest(w); }
  rest(w) { w.m.copy(w.a.p).add(w.b.p).multiplyScalar(0.5); w.mv.set(0, 0, 0); }
  tick(dt) { this.acc = Math.min(this.acc + dt, 0.06); while (this.acc >= H) { this.acc -= H; this.step(); } }
  step() {
    const on = this.on ?? (this.on = []); on.length = 0;
    for (const o of this.balls) { if (!o.live) continue; if (o.wait > 0) { o.wait -= H; continue; } on.push(o); o.push.set(0, 0, 0); }
    for (const w of this.wires) {
      const { a, b, m, mv, k } = w; if (!a.live || !b.live || a.wait > 0 || b.wait > 0) { this.rest(w); continue; }
      // A stretched wire pulls its two pearls towards each other's movement.
      const c = (PULL * (0.15 + k)) / w.share, x = (b.p.x - b.h.x - a.p.x + a.h.x) * c, y = (b.p.y - b.h.y - a.p.y + a.h.y) * c, z = (b.p.z - b.h.z - a.p.z + a.h.z) * c;
      a.push.x += x; a.push.y += y; a.push.z += z; b.push.x -= x; b.push.y -= y; b.push.z -= z;
      // The middle of the string lags behind, sags a little and swings. Thick wires are tighter.
      const K = 150 + k * 260, D = 5 + k * 3; mv.x += ((a.p.x + b.p.x) / 2 - m.x) * K * H - mv.x * D * H; mv.y += ((a.p.y + b.p.y) / 2 - 0.02 - k * 0.05 - m.y) * K * H - mv.y * D * H; mv.z += ((a.p.z + b.p.z) / 2 - m.z) * K * H - mv.z * D * H; m.addScaledVector(mv, H);
    }
    for (const o of on) {
      if (o.held) { o.v.copy(o.held).sub(o.p).multiplyScalar(22).clampLength(0, 26); } // keeps its speed when let go, so it can be thrown
      else { o.v.x += (o.push.x - (o.p.x - o.h.x) * SPRING - o.v.x * DRAG) * H; o.v.y += (o.push.y - (o.p.y - o.h.y) * SPRING - o.v.y * DRAG) * H; o.v.z += (o.push.z - (o.p.z - o.h.z) * SPRING - o.v.z * DRAG) * H; }
      o.p.addScaledVector(o.v, H);
    }
    for (let i = 0; i < on.length; i++) for (let j = i + 1; j < on.length; j++) this.hit(on[i], on[j]);
  }
  hit(a, b) {
    const R = RADIUS * (a.size + b.size), x = b.p.x - a.p.x, y = b.p.y - a.p.y; if (Math.abs(x) > R || Math.abs(y) > R) return; const z = b.p.z - a.p.z, d = Math.hypot(x, y, z); if (d >= R || d < 1e-5) return;
    const ma = a.held ? 0 : 1, mb = b.held ? 0 : 1, s = ma + mb; if (!s) return; const nx = x / d, ny = y / d, nz = z / d, push = (R - d) / s;
    a.p.x -= nx * push * ma; a.p.y -= ny * push * ma; a.p.z -= nz * push * ma; b.p.x += nx * push * mb; b.p.y += ny * push * mb; b.p.z += nz * push * mb;
    const v = (b.v.x - a.v.x) * nx + (b.v.y - a.v.y) * ny + (b.v.z - a.v.z) * nz; if (v >= 0) return; if (v < -0.5) snd('pearl', Math.min(1, -v / 5), Math.max(0, Math.min(1, 1.6 - a.size - b.size))); const j = (-(1 + BOUNCE) * v) / s;
    a.v.x -= nx * j * ma; a.v.y -= ny * j * ma; a.v.z -= nz * j * ma; b.v.x += nx * j * mb; b.v.y += ny * j * mb; b.v.z += nz * j * mb;
  }
}
