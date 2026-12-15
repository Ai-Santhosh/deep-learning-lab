// The loss landscape as a solid piece of porcelain, with one ball per optimizer rolling down it.
// Where a ball goes is decided by its optimizer. Gravity, bouncing, rolling and bumping decide how it gets there.
import { snd } from './sound.js';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { V, table, disposeTree, gold } from './look.js';
export const VX = 2.6, VY = 1.5, R = 0.1;
const NX = 150, NY = 88, TALL = 1.7, BASE = -0.22, G = 9, TW = 1300, TH = 750;
export class Slope {
  constructor(canvas, colors) {
    Object.assign(this, { canvas, colors, balls: [] }); Object.assign(this, table(canvas, BASE));
    this.ctl = new OrbitControls(this.cam, canvas); Object.assign(this.ctl, { enableZoom: false, enablePan: false, enableDamping: true, minPolarAngle: 0.15, maxPolarAngle: 1.42 }); this.ctl.target.set(0, 0.35, 0); canvas.style.touchAction = 'pan-y';
    this.paper = document.createElement('canvas'); this.paper.width = TW; this.paper.height = TH; this.ink = this.paper.getContext('2d'); this.ink.lineCap = 'round'; this.tex = new THREE.CanvasTexture(this.paper); this.tex.colorSpace = THREE.SRGBColorSpace; this.tex.anisotropy = 8;
    let down; canvas.addEventListener('pointerdown', e => (down = [e.clientX, e.clientY])); canvas.addEventListener('pointerup', e => { if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 6) return; const b = canvas.getBoundingClientRect(), ray = new THREE.Raycaster(); ray.setFromCamera(new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, 1 - ((e.clientY - b.top) / b.height) * 2), this.cam); const hit = ray.intersectObject(this.ground)[0]; if (hit) this.onPick([hit.point.x, -hit.point.z]); });
  }
  // Height of the surface above (x, y), the same scale everywhere so steeper always looks steeper.
  height(x, y) { return (this.land.f(x, y) - this.low) * this.k; }
  shape(land) {
    this.land = land; this.look = V(...(land.view ?? [0.28, 0.72, 1])).normalize(); this.seen = false; this.w = 0; let lo = 1e9, hi = -1e9; for (let i = 0; i <= NX; i++) for (let j = 0; j <= NY; j++) { const v = land.f((i / NX) * 2 * VX - VX, (j / NY) * 2 * VY - VY); lo = Math.min(lo, v); hi = Math.max(hi, v); } this.low = lo; this.k = TALL / (hi - lo);
    if (this.block) { this.scene.remove(this.block); this.block.traverse(o => o.geometry?.dispose()); } const g = new THREE.PlaneGeometry(2 * VX, 2 * VY, NX, NY).rotateX(-Math.PI / 2), p = g.attributes.position; for (let i = 0; i < p.count; i++) p.setY(i, this.height(p.getX(i), -p.getZ(i))); g.computeVertexNormals();
    this.skin ??= new THREE.MeshPhysicalMaterial({ map: this.tex, roughness: 0.34, clearcoat: 0.7, clearcoatRoughness: 0.18, side: THREE.DoubleSide }); this.side ??= new THREE.MeshPhysicalMaterial({ color: '#e9edf5', roughness: 0.4, clearcoat: 0.5, side: THREE.DoubleSide }); const ground = (this.ground = new THREE.Mesh(g, this.skin)); ground.receiveShadow = ground.castShadow = true;
    const rim = [...Array.from({ length: NX }, (_, i) => [(i / NX) * 2 * VX - VX, -VY]), ...Array.from({ length: NY }, (_, j) => [VX, (j / NY) * 2 * VY - VY]), ...Array.from({ length: NX }, (_, i) => [VX - (i / NX) * 2 * VX, VY]), ...Array.from({ length: NY }, (_, j) => [-VX, VY - (j / NY) * 2 * VY])], q = []; rim.forEach(([x, y], i) => { const [u, v] = rim[(i + 1) % rim.length], a = [x, this.height(x, y), -y], b = [u, this.height(u, v), -v], c = [x, BASE, -y], d = [u, BASE, -v]; q.push(...a, ...c, ...b, ...b, ...c, ...d); }); const w = new THREE.BufferGeometry(); w.setAttribute('position', new THREE.Float32BufferAttribute(q, 3)); w.computeVertexNormals(); const wall = new THREE.Mesh(w, this.side); wall.castShadow = true;
    this.block = new THREE.Group(); this.block.add(ground, wall); this.scene.add(this.block);
    // Level lines, like a map: every line joins points with the same loss.
    const im = this.ink.createImageData(TW, TH); let left; const up = new Int8Array(TW).fill(-1); for (let r = 0; r < TH; r++) for (let c = 0; c < TW; c++) { const k = Math.sqrt(Math.max(0, (land.f((c / TW) * 2 * VX - VX, VY - (r / TH) * 2 * VY) - lo) / (hi - lo))), b = Math.floor(k * 15), edge = (c && b !== left) || (r && b !== up[c]), e = edge ? 0.87 : 1; left = b; up[c] = b; im.data.set([(160 + 92 * k) * e, (186 + 46 * k) * e, (238 - 10 * k) * e, 255], (r * TW + c) * 4); }
    this.map = document.createElement('canvas'); this.map.width = TW; this.map.height = TH; const m = this.map.getContext('2d'); m.putImageData(im, 0, 0); const [ex, ey] = land.end; m.strokeStyle = '#1c7c4c'; m.lineWidth = 6; m.beginPath(); m.arc(...this.at(ex, ey), 34, 0, 7); m.stroke();
  }
  at(x, y) { return [((x + VX) / (2 * VX)) * TW, ((VY - y) / (2 * VY)) * TH]; }
  start(walkers) {
    this.ink.drawImage(this.map, 0, 0); this.tex.needsUpdate = true; for (const b of this.balls) { this.scene.remove(b.mesh, b.arrow); disposeTree(b.mesh); disposeTree(b.arrow); }
    this.balls = walkers.map((w, i) => {
      const mat = new THREE.MeshPhysicalMaterial({ color: this.colors[w.opt], roughness: 0.16, clearcoat: 1, clearcoatRoughness: 0.04 }), mesh = new THREE.Mesh(new THREE.SphereGeometry(R, 40, 28), mat); mesh.castShadow = true; mesh.add(new THREE.Mesh(new THREE.TorusGeometry(R, R * 0.07, 10, 56), gold()));
      const arrow = new THREE.Group(), am = new THREE.MeshStandardMaterial({ color: this.colors[w.opt], roughness: 0.4 }), rod = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 1, 12).translate(0, 0.5, 0), am), tip = new THREE.Mesh(new THREE.ConeGeometry(0.042, 0.11, 20), am); arrow.add(rod, tip); arrow.rod = rod; arrow.tip = tip; this.scene.add(mesh, arrow);
      const a = (i / walkers.length) * 6.283, off = [Math.cos(a) * R * 1.75, Math.sin(a) * R * 1.75], [x, y] = [w.p[0] + off[0], w.p[1] + off[1]]; return { w, mesh, arrow, off, x, y, z: this.height(x, y) + R + 0.35 + i * 0.07, vz: 0, n: 0, gone: false };
    });
  }
  // f is how far time has moved from each optimizer's last step towards its next one.
  tick(dt, f) {
    const { balls } = this; let drew = false;
    for (let i = 0; i < balls.length; i++) for (let j = i + 1; j < balls.length; j++) { const a = balls[i], b = balls[j]; let dx = a.x - b.x, dy = a.y - b.y, d = Math.hypot(dx, dy); if (d < 2 * R && Math.abs(a.z - b.z) < 2 * R && !a.gone && !b.gone) { if (d < 1e-4) { dx = 1; dy = i - j; d = Math.hypot(dx, dy); } const k = ((2 * R - d) / d) * 0.25; a.off[0] += dx * k; a.off[1] += dy * k; b.off[0] -= dx * k; b.off[1] -= dy * k; } }
    for (const b of balls) {
      const { w, off } = b, P = w.path, n = Math.max(0, P.length - 2), p = P[n], q = P[P.length - 1], k = P.length > 1 ? f : 0, inside = (x, y) => Math.abs(x) < VX && Math.abs(y) < VY;
      for (let o = 0; o < 2; o++) off[o] *= 1 - Math.min(1, dt * 1.2); const tx = p[0] + (q[0] - p[0]) * k + off[0], ty = p[1] + (q[1] - p[1]) * k + off[1], ox = b.x, oy = b.y; if (!b.gone) { b.x = tx; b.y = ty; } else { b.x += b.vx * dt; b.y += b.vy * dt; }
      const vx = (b.x - ox) / dt, vy = (b.y - oy) / dt; if (!b.gone && !inside(b.x, b.y)) { b.gone = true; const s = Math.min(1, 4 / Math.hypot(vx, vy)); b.vx = vx * s; b.vy = vy * s; b.x = Math.max(-VX - 0.05, Math.min(VX + 0.05, b.x)); b.y = Math.max(-VY - 0.05, Math.min(VY + 0.05, b.y)); } if (b.gone && inside(tx, ty) && inside(...q)) { b.gone = false; b.x = tx; b.y = ty; b.z = this.height(tx, ty) + R + 0.5; b.vz = 0; }
      // Gravity pulls the ball down; the surface pushes it back along its slope and returns a little of the impact.
      const up = this.normal(b.x, b.y); b.vz -= G * dt; b.z += b.vz * dt; const ground = b.gone ? -99 : this.height(b.x, b.y) + R / up.y; if (b.z <= ground) { const rise = (ground - (b.ground ?? ground)) / dt; if (b.vz - rise < -0.9) snd('pearl', Math.min(1, (rise - b.vz) / 5), 0.3); b.vz = b.vz - rise < -0.9 ? Math.min(2.2, -0.38 * (b.vz - rise)) : Math.max(-3, Math.min(0, rise)); b.z = ground; } b.ground = b.gone ? undefined : ground;
      const { mesh, arrow } = b, go = Math.hypot(b.x - ox, b.y - oy); mesh.position.set(b.x, b.z, -b.y); mesh.visible = b.z > -3; if (go > 1e-6) mesh.quaternion.premultiply(new THREE.Quaternion().setFromAxisAngle(V(-(b.y - oy), 0, -(b.x - ox)).normalize(), Math.min(1.2, go / R)));
      const [gx, gy] = w.land.g(b.x, b.y), s = Math.hypot(gx, gy); arrow.visible = !b.gone && s > 0.04; if (arrow.visible) { const dir = V(-gx, -s * s * this.k, gy).normalize(), len = Math.min(0.62, 0.16 + s * 0.22); arrow.position.copy(mesh.position).addScaledVector(dir, R * 0.9); arrow.quaternion.setFromUnitVectors(V(0, 1, 0), dir); arrow.rod.scale.y = len - 0.1; arrow.tip.position.y = len - 0.06; }
      // Leave a painted trail of the optimizer's real path on the surface.
      for (; b.n < P.length - 2 || (b.n < P.length - 1 && f >= 1); b.n++) { const c = this.ink; c.strokeStyle = this.colors[w.opt]; c.lineWidth = 5; c.beginPath(); c.moveTo(...this.at(...P[b.n])); c.lineTo(...this.at(...P[b.n + 1])); c.stroke(); drew = true; }
    }
    if (drew) this.tex.needsUpdate = true;
  }
  normal(x, y) { const [a, b] = this.land.g(x, y); return V(-a * this.k, 1, b * this.k).normalize(); }
  settle() { for (let i = 0; i < 120; i++) this.tick(1 / 60, 0); }
  resize() { if (!this.look) return; const w = this.canvas.clientWidth, h = this.canvas.clientHeight; if (!w || (w === this.w && h === this.h)) return; this.w = w; this.h = h; this.r.setSize(w, h, false); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); const t = Math.tan((this.cam.fov * Math.PI) / 360), d = Math.max(3.35 / (t * this.cam.aspect), 2.05 / t) * (this.land.far ?? 1); if (!this.seen) this.cam.position.copy(this.ctl.target).addScaledVector(this.look, d); else this.cam.position.sub(this.ctl.target).setLength(d).add(this.ctl.target); this.seen = true; }
  render() { this.resize(); this.ctl.update(); this.r.render(this.scene, this.cam); }
}
