// What you find when a pearl opens: weighted inputs -> sum -> activation curve -> output, all with live values.
import * as THREE from 'three';
import { tube, tubeGeo, damp, disposeTree, V, POS, NEG, BACK, INK, bead, flatMat, paintWire, tint } from './look.js';
import { ACT } from './engine/net.js';
import { Sim, FEATURES } from './engine/sim.js';
const Z = V(0, 0, 1), S = 0.72; // S: size of the curve disc
const SUM = V(-0.12, 0), CURVE = V(0.82, 0), OUT = V(1.5, 0);
export const num = v => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace('-', '−');
export class Inside {
  constructor(stage, o) {
    this.stage = stage; this.o = o; const { sim } = stage, { l, i } = o, n = (this.n = l ? sim.sizes[l - 1] + 1 : 0);
    this.group = new THREE.Group(); this.group.position.copy(o.p); stage.scene.add(this.group); this.hits = [];
    this.last = l === sim.sizes.length - 1; this.kind = this.last ? sim.outAct : sim.act;
    const add = m => (this.group.add(m), m), orb = () => add(new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), bead()));
    this.beads = Array.from({ length: n }, (_, q) => { const m = orb(), h = add(new THREE.Mesh(new THREE.SphereGeometry(0.2, 8, 8))); h.visible = false; h.userData = { q: q === n - 1 ? -1 : q };
      m.position.set(-1.12 + Math.cos(((q + 0.5) / n - 0.5) * Math.PI) * -0.12, ((n - 1) / 2 - q) * Math.min(0.46, 1.95 / n), 0); h.position.copy(m.position); this.hits.push(h); return { m, h, r: 0.05, link: this.link() }; });
    this.sum = orb(); this.sum.r = 0.1; if (l) { this.mid = this.link(); this.curve(add); this.out = orb(); this.exit = this.link(); }
    const box = (this.dom = document.createElement('div')); box.className = 'inner'; stage.labels.append(box); const lb = c => { const e = document.createElement('span'); e.className = c; box.append(e); return e; };
    this.lb = this.beads.map(() => lb('')); this.ls = lb('big'); this.lo = l ? lb('big') : null;
    this.name = Array.from({ length: Math.max(0, n - 1) }, (_, q) => (l === 1 ? FEATURES[sim.features[q]].label : `Neuron ${q + 1}`));
  }
  link() { const t = tube({ swell: 1.4, width: 0.07 }), m = new THREE.Mesh(tubeGeo(new THREE.LineCurve3(V(), V(0, 0, 1)), 48, 12), t.mat); this.group.add(m); return { m, u: t.u, mat: t.mat }; }
  join(k, a, b, w, r) { const d = b.clone().sub(a), L = Math.max(0.001, d.length()); k.m.position.copy(a); k.m.quaternion.setFromUnitVectors(Z, d.divideScalar(L)); k.m.scale.set(1, 1, L); k.u.uR.value = r; paintWire(k.mat, w); k.mat.opacity = 1; }
  // Activation as drawn on the disc, -1..1.
  fn(z) { const k = this.kind === 'softmax' ? 'sigmoid' : this.kind, a = ACT[k].f(z); return k === 'sigmoid' ? a * 2 - 1 : k === 'tanh' ? a : a / 4; }
  curve(add) {
    const g = add(new THREE.Group()); g.position.copy(CURVE); g.scale.setScalar(S); const pts = Array.from({ length: 81 }, (_, k) => { const z = -4 + k * 0.1; return V(z * 0.11, this.fn(z) * 0.28); });
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.56, 0.03, 96), new THREE.MeshPhysicalMaterial({ color: '#fff', transparent: true, opacity: 0.5, roughness: 0.1, clearcoat: 1, depthWrite: false })); disc.rotation.x = Math.PI / 2; disc.position.z = -0.05;
    this.dot = new THREE.Mesh(new THREE.SphereGeometry(0.045, 32, 24), bead());
    g.add(disc, new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 160, 0.013, 10), flatMat(INK)), new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.004, 0.004), flatMat(INK, 0.3)), new THREE.Mesh(new THREE.BoxGeometry(0.004, 0.64, 0.004), flatMat(INK, 0.3)), this.dot);
  }
  color(m, v, back = 0) { tint(m.color, Math.min(1, Math.abs(v) * 2 + 0.1) * Math.sign(v || 1), back); m.emissive.copy(m.color); m.emissiveIntensity = 0.12; }
  frame(dt) {
    const { o, stage, n } = this, { sim } = stage, { l, i } = o, v = sim.view, k = sim.sizes[l - 1], open = Math.max(0, o.open * 1.35 - 0.35), seg = sim.seg, p = sim.p, run = sim.playing || sim.stepping || p > 0, fw = seg.k === 'forward', inn = run && l && (fw || seg.k === 'backward') && seg.g === l - 1;
    this.w = this.beads.map((_, q) => (q === n - 1 ? sim.net.b[l][i] : sim.net.W[l][i * k + q])); this.x = this.beads.map((_, q) => (q === n - 1 ? 1 : v.A[l - 1][q])); this.c = this.w.map((w, q) => w * this.x[q]); this.z = l ? v.Z[l][i] : v.A[0][i]; this.a = v.A[l][i];
    this.nz = l ? v.N[l][i] : 0; this.eff = this.kind === 'softmax' ? Math.log(Math.max(1e-9, this.a) / Math.max(1e-9, 1 - this.a)) : this.nz; this.err = l ? v.D[l][i] : 0; this.group.scale.setScalar(Math.max(0.001, open)); this.group.visible = open > 0.01;
    const pulse = (u, s, e, c) => { const q = (p - s) / (e - s), on = inn && (fw || sim.sizes.length > 2) && q > 0 && q < 1; u.uI.value = on ? Math.min(1, Math.sin(Math.PI * q) * 3) * 0.9 : 0; u.uP.value = fw ? q : 1 - q; u.uC.value.set(fw ? (c >= 0 ? POS : NEG) : BACK); }, bk = inn && !fw ? Math.sin(Math.PI * p) * 0.7 : 0;
    const sumR = l ? 0.15 + 0.13 * Math.min(1, Math.abs(this.z) / 3) : 0.2 + 0.16 * Math.abs(this.a); this.sum.r = damp(this.sum.r, sumR, 8, dt); this.sum.scale.setScalar(this.sum.r); this.sum.position.copy(l ? SUM : V()); this.color(this.sum.material, l ? this.z / 1.5 : this.a, bk);
    this.beads.forEach((b, q) => { b.r = damp(b.r, 0.055 + 0.12 * Math.min(1, Math.abs(this.c[q]) / 2), 8, dt); const at = b.m.position; b.m.scale.setScalar(b.r * (stage.hot === b.h.userData.q ? 1.25 : 1)); this.color(b.m.material, this.c[q], bk * 0.6); const d = SUM.clone().sub(at).normalize(); this.join(b.link, at.clone().addScaledVector(d, b.r * 0.9), SUM.clone().addScaledVector(d, -this.sum.r * 0.95), this.w[q], 0.004 + 0.02 * Math.min(1, Math.abs(this.w[q]) / 2.5)); pulse(b.link.u, fw ? 0 : 0.5, fw ? 0.5 : 1, this.c[q]); });
    if (!l) return; this.zz = damp(this.zz ?? 0, Math.max(-4, Math.min(4, this.eff)), 9, dt); this.dot.position.set(this.zz * 0.11, this.fn(this.zz) * 0.28, 0.02); const out = sim.off(l, i) ? 0 : this.fn(this.eff); this.color(this.dot.material, out);
    const R = 0.57 * S; this.join(this.mid, V(SUM.x + this.sum.r, 0), V(CURVE.x - R, 0), this.z, 0.012); pulse(this.mid.u, fw ? 0.5 : 0.2, fw ? 0.75 : 0.5, this.z);
    this.out.position.copy(OUT); this.out.scale.setScalar(0.07 + 0.11 * Math.min(1, Math.abs(out))); this.color(this.out.material, out, bk); this.join(this.exit, V(CURVE.x + R, 0), V(OUT.x - this.out.scale.x, 0), out, 0.012); pulse(this.exit.u, fw ? 0.75 : 0, fw ? 1 : 0.2, out);
  }
  place() {
    if (!this.c) return; const { stage, o, n, group } = this, { sim } = stage, at = v => stage.project(v.clone().multiplyScalar(group.scale.x).add(group.position)), tiny = stage.w < 820, two = n < 6 && !tiny, grad = stage.lesson?.grad && (sim.seg.k === 'backward' || sim.seg.k === 'update'); this.dom.style.opacity = Math.max(0, o.open * 4 - 3);
    this.lb.forEach((el, q) => { const p = at(this.beads[q].m.position), b = q === n - 1, nm = b ? 'Bias' : this.name[q]; stage.put(el, p, grad ? `${nm}${two ? '\n' : ' '}${tiny ? 'grad' : 'gradient'} ${num(this.err * this.x[q])}` : b ? `Bias${two ? '\n' : ' '}${num(this.w[q])}` : `${nm}${two ? '\n' : '  '}${tiny ? '' : num(this.x[q]) + ' '}× ${num(this.w[q])}`, -this.beads[q].r * stage.unit - 12, 0); el.classList.toggle('hot', stage.hot === (b ? -1 : q)); el.classList.toggle('err', !!grad); });
    stage.put(this.ls, at(V(o.l ? SUM.x : 0, o.l ? (tiny ? 0.92 : 0.52) : -0.5)), !o.l ? `Value ${num(this.a)}` : grad ? `Error ${num(this.err)}` : `Linear function\n${n === 3 ? 'w₁x₁ + w₂x₂ + b' : 'Sum'} = ${num(this.z)}`, 0, 0); this.ls.classList.toggle('err', !!grad);
    if (this.lo) stage.put(this.lo, at(V(CURVE.x, tiny ? -0.8 : -0.66)), sim.off(o.l, o.i) ? 'Switched off by dropout' : `Activation function\n${sim.net.norm(o.l) ? `Normalized ${num(this.nz)}. ` : ''}${this.kind === 'linear' ? 'No squashing, output' : Sim.OPTIONS.outAct[this.kind] + ' gives'} ${num(this.a)}`, 0, 0);
  }
  dispose() { this.stage.scene.remove(this.group); disposeTree(this.group); this.dom.remove(); }
}
