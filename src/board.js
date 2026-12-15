// The input of a network as a tray of pearls you can push around. Every pearl hangs on a spring and tugs its neighbours.
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { V, table, disposeTree, gold, bead, tint } from './look.js';
import { ROWS, COLS, TICKS, BEEP, LONG, SEES } from './engine/limits.js';
const H = 1 / 120, SPRING = 150, DRAG = 8, TUG = 34, WIDE = 6.4, DEEP = 3; // DEEP: the sound wave is repeated in depth so it reads as a ribbon
const LAY = {
  image: { nx: COLS, nz: ROWS, r: 0.135, gap: 0.3, look: [0, 1.15, 1], lift: 0.34, home: [5, 15] },
  audio: { nx: TICKS, nz: DEEP, r: 0.054, gap: 0.1, look: [0.06, 0.4, 1], mid: 0.78, lift: 0.66, home: [2, 6 + BEEP] },
  time: { nx: LONG, nz: 1, r: 0.11, gap: 0.265, look: [0.06, 0.42, 1], mid: 0.75, lift: 0.58, home: [LONG - SEES, LONG - 1], posts: true },
  text: { nx: 7, nz: 1, r: 0.42, gap: 0.92, look: [0, 1.7, 1], home: [0, 1] },
};
export class Board {
  constructor(canvas) {
    this.canvas = canvas; Object.assign(this, table(canvas, -0.12)); canvas.style.touchAction = 'pan-y'; let from = null;
    const at = e => { const b = canvas.getBoundingClientRect(), ray = new THREE.Raycaster(), p = V(); ray.setFromCamera(new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, 1 - ((e.clientY - b.top) / b.height) * 2), this.cam); return ray.ray.intersectPlane(new THREE.Plane(V(0, 1, 0), 0), p) ? p.x / this.lay.gap : 0; };
    canvas.addEventListener('pointerdown', e => { from = at(e); this.onGrab(); canvas.setPointerCapture(e.pointerId); canvas.style.cursor = 'grabbing'; }); canvas.addEventListener('pointermove', e => from !== null && this.onDrag(at(e) - from)); const stop = () => { from = null; canvas.style.cursor = 'grab'; }; canvas.addEventListener('pointerup', stop); canvas.addEventListener('pointercancel', stop);
  }
  // Put out a fresh tray for one kind of data.
  lay_(id) {
    if (this.set) { this.scene.remove(this.set); disposeTree(this.set); } const L = (this.lay = LAY[id]), g = (this.set = new THREE.Group()), w = L.nx * L.gap + 0.3, d = Math.max(0.9, L.nz * L.gap + 0.3); this.id = id; this.w = 0; this.scene.add(g); this.tiles = null; this.words = '';
    const tray = new THREE.Mesh(new RoundedBoxGeometry(w, 0.12, d, 5, 0.05), new THREE.MeshPhysicalMaterial({ color: '#e6ebf5', roughness: 0.34, clearcoat: 0.7, clearcoatRoughness: 0.2 })); tray.position.y = -0.06; tray.receiveShadow = tray.castShadow = true; g.add(tray);
    const [a, b] = L.home, x0 = this.x(a) - L.gap / 2, x1 = this.x(b) + L.gap / 2, z = d / 2 - 0.05, mat = gold(); for (const [x, zz, lx, lz] of [[(x0 + x1) / 2, -z, x1 - x0, 0.035], [(x0 + x1) / 2, z, x1 - x0, 0.035], [x0, 0, 0.035, 2 * z], [x1, 0, 0.035, 2 * z]]) { const m = new THREE.Mesh(new THREE.BoxGeometry(lx + (lz > 1e-9 && lx > 0.035 ? 0.035 : 0), 0.05, lz), mat); m.position.set(x, 0.02, zz); m.castShadow = true; g.add(m); }
    if (id === 'text') return; const n = (this.n = L.nx * L.nz); this.y = new Float32Array(n); this.v = new Float32Array(n); this.goal = new Float32Array(n); this.hue = new Float32Array(n); this.late = new Float32Array(n);
    this.pearls = new THREE.InstancedMesh(new THREE.SphereGeometry(L.r, 24, 18), bead('#fff'), n); this.pearls.castShadow = this.pearls.receiveShadow = true; this.pearls.frustumCulled = false; g.add(this.pearls);
    if (L.posts) { this.posts = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.014, 0.014, 1, 10).translate(0, 0.5, 0), gold(), n); this.posts.castShadow = true; this.posts.frustumCulled = false; g.add(this.posts); } else this.posts = null;
    for (let i = 0; i < n; i++) { this.y[i] = 1.6 + (i % L.nx) * 0.02; this.late[i] = ((i % L.nx) / L.nx) * 0.35; }
  }
  x(i) { return (i - (this.lay.nx - 1) / 2) * this.lay.gap; }
  // Values of one example, one per input. Sets where each pearl wants to be.
  show(x) { const { lay: L } = this; for (let i = 0; i < this.n; i++) { const v = x[L.nz === DEEP ? i % L.nx : i]; this.goal[i] = L.mid ? L.mid + v * L.lift : L.r + v * L.lift; this.hue[i] = Math.abs(v) < 0.12 ? 0 : v; } }
  say(list, at, good) {
    const L = this.lay; if (!this.tiles) this.tiles = list.map((_, i) => { const c = document.createElement('canvas'); c.width = 256; c.height = 152; const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8; const m = new THREE.Mesh(new RoundedBoxGeometry(0.86, 0.2, 0.52, 5, 0.07), new THREE.MeshPhysicalMaterial({ color: '#fff', roughness: 0.22, clearcoat: 1, clearcoatRoughness: 0.06 })), f = new THREE.Mesh(new THREE.PlaneGeometry(0.84, 0.5).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: tex, transparent: true, toneMapped: false })); f.position.y = 0.102; m.add(f); m.castShadow = true; this.set.add(m); return { m, c, tex, x: this.x(i), vx: 0, y: 1.5 + i * 0.08, vy: 0 }; });
    // Tiles 0 and 1 are the two words that matter. The rest fill the free slots in order.
    const rest = list.filter((_, i) => i < at || i > at + 1), all = [list[at], list[at + 1], ...rest]; let free = 0; this.tiles.forEach((t, i) => { const slot = i < 2 ? at + i : (free === at && (free += 2), free++); if (t.slot !== undefined && t.slot !== slot) t.vy = i < 2 ? 2.4 : 1.2; t.slot = slot; t.m.material.color.set(i < 2 ? (good ? '#cfdcfb' : '#fbd3ca') : '#ffffff'); if (t.word === all[i]) return; t.word = all[i]; const g = t.c.getContext('2d'); g.clearRect(0, 0, 256, 152); g.fillStyle = '#1b2436'; g.font = `${i < 2 ? 600 : 500} 68px "Instrument Sans", sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(t.word, 128, 80); t.tex.needsUpdate = true; });
  }
  // A sound passing by gives the pearls under it a push.
  pluck(i) { const { nx, nz } = this.lay; for (let z = 0; z < nz; z++) if (i >= 0 && i < nx) this.v[z * nx + i] += 1.5; }
  settle() { for (let i = 0; i < 400; i++) this.step(); this.place(); }
  step() {
    if (this.tiles) { for (const t of this.tiles) { t.vx += ((this.x(t.slot) - t.x) * 130 - t.vx * 15) * H; t.x += t.vx * H; t.vy -= 11 * H; t.y += t.vy * H; if (t.y < 0.1) { t.y = 0.1; t.vy = t.vy < -0.7 ? t.vy * -0.3 : 0; } } return; } if (!this.y) return;
    const { nx, nz } = this.lay, { y, v, goal, late } = this;
    for (let i = 0; i < this.n; i++) { if (late[i] > 0) { late[i] -= H; continue; } const c = i % nx, d = y[i] - goal[i]; let pull = 0; if (c) pull += y[i - 1] - goal[i - 1] - d; if (c < nx - 1) pull += y[i + 1] - goal[i + 1] - d; if (i >= nx) pull += y[i - nx] - goal[i - nx] - d; if (i < nx * (nz - 1)) pull += y[i + nx] - goal[i + nx] - d; v[i] += (-d * SPRING + Math.max(-1, Math.min(1, pull)) * TUG - v[i] * DRAG) * H; }
    for (let i = 0; i < this.n; i++) { if (late[i] > 0) continue; y[i] += v[i] * H; const r = this.lay.r; if (y[i] < r) { y[i] = r; v[i] *= -0.35; } }
  }
  place() {
    if (this.tiles) { for (const t of this.tiles) { t.m.position.set(t.x, t.y, 0); t.m.rotation.z = Math.max(-0.35, Math.min(0.35, -t.vx * 0.05)); } return; } if (!this.y) return; const { nx, nz, gap, mid, r } = this.lay, m = (this.m4 ??= new THREE.Matrix4()), c = (this.col ??= new THREE.Color());
    for (let i = 0; i < this.n; i++) { const x = this.x(i % nx), z = (((i / nx) | 0) - (nz - 1) / 2) * gap; this.pearls.setMatrixAt(i, m.makeTranslation(x, this.y[i], z)); const k = this.hue[i]; this.pearls.setColorAt(i, k ? tint(c, k) : c.set('#f1efef')); if (this.posts) this.posts.setMatrixAt(i, m.makeScale(1, Math.max(0.02, this.y[i] - r * 0.5), 1).setPosition(x, 0, z)); } this.pearls.instanceMatrix.needsUpdate = this.pearls.instanceColor.needsUpdate = true; if (this.posts) this.posts.instanceMatrix.needsUpdate = true;
  }
  tick(dt) { this.acc = Math.min((this.acc ?? 0) + dt, 0.05); while (this.acc >= H) { this.acc -= H; this.step(); } this.place(); }
  render() { const w = this.canvas.clientWidth, h = this.canvas.clientHeight; if (!w) return; if (w !== this.w || h !== this.h) { this.w = w; this.h = h; this.r.setSize(w, h, false); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); const t = Math.tan((this.cam.fov * Math.PI) / 360), d = Math.max((WIDE / 2 + 0.2) / (t * this.cam.aspect), (this.id === 'image' ? 1.5 : 0.85) / t) + (this.id === 'image' ? 1 : 0.4), aim = V(0, this.lay.mid ? 0.6 : 0.05, 0); this.cam.position.copy(aim).addScaledVector(V(...this.lay.look).normalize(), d); this.cam.lookAt(aim); } this.r.render(this.scene, this.cam); }
}
