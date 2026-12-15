// The 3D stage: camera, light, callouts, picking, and the network of pearls.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Inside, num } from './inside.js';
import { Physics, FEEL } from './physics.js';
import { V, damp, ease, tint, studio, backdrop, wire, paintWire, disposeTree, gold, POS, NEG, BACK } from './look.js';
import { GRID } from './engine/sim.js';
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), P = rgb(POS), N = rgb(NEG);
// Spheres keep a flat front projection, so a neuron's picture can be painted on its face.
const half = k => { const g = new THREE.SphereGeometry(0.5, 40, 36, k > 0 ? Math.PI / 2 : -Math.PI / 2, Math.PI), p = g.attributes.position, u = g.attributes.uv; for (let i = 0; i < p.count; i++) u.setXY(i, p.getX(i) + 0.5, p.getY(i) + 0.5); return g; };
export class Stage {
  constructor(canvas, labels, sim) {
    Object.assign(this, { canvas, labels, sim, hover: null, free: 0, motion: !matchMedia('(prefers-reduced-motion: reduce)').matches, shut: 1, net: null, nodes: [], edges: [], heads: [], boxes: [], clock: 0, uiAt: 0, paint: false, shownTo: 99, weights: false, crowded: false, world: new Physics() });
    this.netLabels = labels.appendChild(document.createElement('div'));
    this.call = document.createElement('div'); this.call.className = 'call'; this.call.setAttribute('role', 'status'); this.lead = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); this.lead.setAttribute('class', 'lead'); this.lead.innerHTML = '<path/><circle r="4"/>'; labels.after(this.lead, this.call);
    const r = (this.r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' })); r.setPixelRatio(Math.min(devicePixelRatio, 2)); r.toneMapping = THREE.NeutralToneMapping; r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap;
    const s = (this.scene = new THREE.Scene()); s.environment = studio(r); s.environmentIntensity = 0.85; s.add(backdrop());
    const sun = new THREE.DirectionalLight('#fff', 1.3); sun.position.set(-4, 8, 9); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, far: 40 }); sun.shadow.radius = 6; sun.shadow.normalBias = 0.02; s.add(sun);
    this.wall = new THREE.Mesh(new THREE.PlaneGeometry(90, 60), new THREE.ShadowMaterial({ opacity: 0.17, color: '#2c4472' })); this.wall.position.z = -0.85; this.wall.receiveShadow = true; s.add(this.wall);
    this.cam = new THREE.PerspectiveCamera(24, 1, 0.1, 200); this.cam.position.set(1, 0.6, 13); this.ctl = new OrbitControls(this.cam, canvas); Object.assign(this.ctl, { enableDamping: true, enablePan: false, minPolarAngle: 0.1, maxPolarAngle: 2.2, enableZoom: innerWidth > 820 });
    this.ctl.addEventListener('start', () => { this.goal = null; this.free = performance.now() + 7000; });
    this.ray = new THREE.Raycaster(); this.events(); addEventListener('resize', () => this.resize()); sim.on(k => { if (!this.lesson) return; if (k === 'arch') this.build(); else if (k === 'select') this.opened(); });
  }
  events() {
    const { canvas, sim } = this; let down, drag;
    canvas.addEventListener('pointerdown', e => {
      down = [e.clientX, e.clientY];
      const b = this.inside && this.cast(e, this.inside.hits); if (b) { drag = { q: b.q, y: e.clientY, v: this.weight(b.q) }; this.ctl.enabled = false; canvas.setPointerCapture(e.pointerId); return; }
      // Grab a pearl: a still click opens it, a drag pulls it on its wires.
      const n = !this.inside && this.pick(e); if (n) { const o = this.nodes[n.l][n.i]; drag = { o, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(this.cam.getWorldDirection(V()), o.p) }; this.ctl.enabled = false; canvas.setPointerCapture(e.pointerId); }
    });
    canvas.addEventListener('pointermove', e => {
      if (drag?.o) { const { o, plane } = drag; if (!o.held && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 6) return; this.aimRay(e); const at = this.ray.ray.intersectPlane(plane, V()); if (at) { drag.by ??= o.p.clone().sub(at); at.add(drag.by); o.held = at.sub(o.h).clampLength(0, 2.6 * FEEL).add(o.h); this.pulled = true; } canvas.style.cursor = 'grabbing'; return; }
      if (drag) { const [l, j] = sim.selected; sim.setWeight(l, j, drag.q, Math.max(-4, Math.min(4, drag.v + (drag.y - e.clientY) * 0.02))); return; }
      const b = !e.buttons && this.inside && this.cast(e, this.inside.hits); this.hover = e.buttons || this.inside ? null : this.pick(e); this.hot = b ? b.q : null; canvas.style.cursor = b ? 'ns-resize' : this.hover || (!e.buttons && this.shell(e)) ? 'pointer' : 'grab';
    });
    const up = e => { const click = down && e.type === 'pointerup' && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 6; if (drag) { const { o } = drag; drag = null; this.ctl.enabled = true; canvas.style.cursor = 'grab'; if (o) { const moved = o.held; o.held = null; if (click && !moved) sim.select(o.l, o.i); } } else if (click && this.shell(e)) { sim.select(); canvas.style.cursor = 'grab'; } down = null; };
    canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up); canvas.addEventListener('pointerleave', () => (this.hover = null));
    this.netLabels.addEventListener('click', e => { const a = e.target.closest('button')?.dataset.a; if (!a) return; const h = sim.sizes.slice(1, -1), up = a[0] === 'u'; h[+a.slice(1)] += up ? 1 : -1; sim.setSizes([sim.sizes[0], ...h, sim.sizes.at(-1)], up ? 'One more neuron gives this layer one more straight cut to work with.' : 'One neuron fewer. With too few, the network cannot fit the data.'); });
  }
  weight(q) { const [l, j] = this.sim.selected; return q < 0 ? this.sim.net.b[l][j] : this.sim.net.W[l][j * this.sim.sizes[l - 1] + q]; }
  aimRay(e) { const b = this.canvas.getBoundingClientRect(); this.ray.setFromCamera(new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, 1 - ((e.clientY - b.top) / b.height) * 2), this.cam); return true; }
  // Is the pointer on either half of the opened pearl?
  shell(e) { if (!this.inside) return false; const { A, B } = this.inside.o; this.aimRay(e); return this.ray.intersectObjects([A, B], true).length > 0; }
  cast(e, list) { this.aimRay(e); return this.ray.intersectObjects(list, false)[0]?.object.userData ?? null; }
  pick(e) { return this.cast(e, this.nodes.flat().filter(o => o.live).map(n => n.hit)); }

  // Switch page. Everything starts in the air and drops into place.
  load(page, shownTo = 99) {
    this.lesson = page; this.evt = this.last = this.seen = null; this.shownTo = shownTo; this.close(); document.body.classList.remove('open'); this.build(true);
    if (this.motion && this.goal) { const g = this.goal; this.ctl.target.copy(g.t); this.cam.position.copy(g.t).addScaledVector(g.dir.clone().applyAxisAngle(V(0, 1, 0), 0.35), g.d * 1.2); g.pace = 2.2; }
  }
  // Reveal the network up to this many layers. Newly shown pearls fall in one after another.
  show(n) { this.shownTo = n; let k = 0; for (const o of this.nodes.flat()) { const was = o.live; o.live = o.l < n; if (o.live && !was) this.drop(o, k++); } if (this.sim.selected && this.sim.selected[0] >= n) this.sim.select(); if (k || this.nodes.length > n) this.aim('glide'); }
  drop(o, k = 0) { o.p.copy(o.h).add(V(0, 1.2 * FEEL, 3.6 * FEEL)); o.v.set(0, 0, 0); o.vis = 0; o.wait = k * 0.07; }
  // A push on every pearl, used when the network is shaken up or gets new weights.
  jolt(f) { f *= FEEL; for (const o of this.nodes.flat()) o.v.add(V((Math.random() - 0.5) * f, (Math.random() - 0.5) * f, (Math.random() - 0.5) * f)); }
  clear() { if (this.net) { this.scene.remove(this.net); disposeTree(this.net); this.net = null; } this.nodes = []; this.edges = []; this.netLabels.replaceChildren(); this.heads = []; this.tags = []; this.hover = null; }
  pearl(l, i, p) {
    const px = new Uint8Array(GRID * GRID * 4).fill(255), tex = new THREE.DataTexture(px, GRID, GRID); tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = tex.minFilter = THREE.LinearFilter; tex.needsUpdate = true;
    const group = new THREE.Group(), mat = new THREE.MeshPhysicalMaterial({ map: tex, roughness: 0.22, clearcoat: 1, clearcoatRoughness: 0.04, iridescence: 1, iridescenceIOR: 1.5, iridescenceThicknessRange: [180, 420], sheen: 0.4, side: THREE.DoubleSide, envMapIntensity: 0.9 }), rim = gold();
    const part = k => { const g = new THREE.Group(), m = new THREE.Mesh(half(k), mat), r = new THREE.Mesh(new THREE.TorusGeometry(0.493, 0.012, 12, 72), rim); r.rotation.y = Math.PI / 2; m.castShadow = true; g.add(m, r); group.add(g); return g; }, A = part(-1), B = part(1);
    group.position.copy(p); const hit = new THREE.Mesh(new THREE.SphereGeometry(0.6, 8, 8)); hit.visible = false; hit.position.copy(p); hit.userData = { l, i }; return { group, hit, mat, A, B, px, tex, l, i, h: p, p: p.clone(), v: V(), push: V(), lean: V(), held: null, wait: 0, live: l < this.shownTo, size: 1, a: 0, f: 0, d: 0, s: 0, open: 0, vis: 1, out: 0, key: '' };
  }
  build(fresh) {
    const { sim } = this, S = sim.sizes, L = S.length, edit = this.lesson.edit, old = fresh ? [] : this.nodes, at = sim.grown?.[1] < 0 ? sim.grown[0] : -1; this.close();
    // Which old layer each layer continues, so pearls glide from where they were instead of jumping.
    const from = l => (!old.length ? null : old.length === L ? old[l] : old.length < L ? (l === at ? null : old[l > at ? l - 1 : l]) : l === L - 1 ? old[old.length - 1] : old[l]); let late = 0;
    this.clear(); this.net = new THREE.Group(); this.scene.add(this.net);
    this.nodes = S.map((n, l) => Array.from({ length: n }, (_, i) => { const o = this.pearl(l, i, V((l - (L - 1) / 2) * 2.25, ((n - 1) / 2 - i) * 1.28)), q = from(l)?.[i]; this.net.add(o.group, o.hit); if (q) { o.p.copy(q.p); o.v.copy(q.v); o.wait = q.wait; o.a = q.a; } else if (o.live) this.drop(o, late++); return o; }));
    for (let l = 1; l < L; l++) for (let j = 0; j < S[l]; j++) for (let i = 0; i < S[l - 1]; i++) {
      const t = wire(); this.net.add(t.mesh); this.edges.push({ l, j, i, w: 0, u: t.u, mat: t.mat, mesh: t.mesh, a: this.nodes[l - 1][i], b: this.nodes[l][j], m: V(), mv: V(), k: 0, grow: 0, share: Math.max(S[l], S[l - 1]) });
    }
    const focus = this.netLabels.contains(document.activeElement) ? document.activeElement.dataset.a : null;
    this.netLabels.innerHTML = S.map((n, l) => `<div class="head"><b>${l === 0 ? 'Inputs' : sim.layerName(l)}</b>${edit && l && l < L - 1 ? `<span><button type="button" data-a="d${l - 1}" aria-label="Remove a neuron from hidden layer ${l}" ${n < 2 ? 'disabled' : ''}>−</button><i>${n}</i><button type="button" data-a="u${l - 1}" aria-label="Add a neuron to hidden layer ${l}" ${n > 7 ? 'disabled' : ''}>+</button></span>` : ''}</div>`).join('');
    this.netLabels.classList.toggle('tight', L > 4); this.heads = [...this.netLabels.children]; if (focus) this.netLabels.querySelector(`[data-a="${focus}"]`)?.focus();
    this.tags = this.nodes.flat().filter(o => this.lesson.values || o.l === L - 1).map(o => { const el = document.createElement('span'); el.className = 'tag'; this.netLabels.append(el); return { el, o }; });
    const chip = cls => { const el = document.createElement('span'); el.className = cls; el.setAttribute('aria-hidden', 'true'); el.style.opacity = 0; this.netLabels.append(el); return el; };
    for (const e of this.edges) e.el = chip('chip'); this.biases = this.nodes.slice(1).flat().map(o => ({ o, el: chip('chip bias') })); this.chipAt = 0;
    const prev = this.grew ?? {}; this.grew = {}; for (const e of this.edges) { const id = `${e.a.l},${e.a.i},${e.b.i}`; this.grew[id] = e; if (!fresh && old.length === L) e.grow = prev[id]?.grow ?? 0; }
    this.world.set(this.nodes.flat(), this.edges); if (!fresh && !sim.grown) this.jolt(1.6); sim.grown = null; this.resize(!fresh); if (sim.selected) { for (const o of this.nodes.flat()) o.open = o.vis = +(sim.selected[0] === o.l && sim.selected[1] === o.i); this.opened(true); }
  }
  close() { if (this.inside) { this.inside.dispose(); this.inside = null; } }
  opened(now) { const s = this.sim.selected; this.close(); this.hot = null; document.body.classList.toggle('open', !!s); if (s) { const o = this.nodes[s[0]][s[1]]; o.p.copy(o.h); o.v.set(0, 0, 0); o.lean.set(0, 0, 0); this.inside = new Inside(this, o); } else this.jolt(1); this.aim(now); this.evt = null; }
  project(p) { const v = p.clone().project(this.cam); return [((v.x + 1) / 2) * this.w, ((1 - v.y) / 2) * this.h]; }
  // Position a text label, kept on screen. dx < -2 hangs it to the left, dx > 2 to the right, otherwise centred.
  put(el, [x, y], text, dx, dy) { if (el.t !== text) { el.textContent = el.t = text; el.w = el.offsetWidth; } const W = el.w || (el.w = el.offsetWidth), ax = dx < -2 ? W : dx > 2 ? 0 : W / 2; x = Math.max(8 + ax, Math.min(this.w - 8 - W + ax, x + dx)); el.style.transform = `translate(${x - ax}px,${y + dy}px) translateY(-50%)`; }

  // Where the camera wants to be: the whole scene, or one opened neuron.
  aim(now) {
    const { cam, w, h, m } = this, fw = (w - m.l - m.r) / w, fh = (h - m.t - m.b) / h, t = Math.tan((cam.fov * Math.PI) / 360), asp = w / h;
    if (this.inside) this.goal = { t: this.inside.o.p.clone(), d: Math.max(2.62 / (t * asp * fw), 1.25 / (t * fh)), dir: V(0.12, 0.1, 1).normalize() };
    else {
      const R = 0.72, pts = this.nodes.flat().filter(o => o.live).flatMap(o => [V(R), V(-R), V(0, R), V(0, -R)].map(q => q.add(o.h))), c2 = cam.clone(); if (!pts.length) return; c2.clearViewOffset(); c2.aspect = asp; c2.updateProjectionMatrix();
      const dir = V(0.08, 0.05, 1).normalize(), c = new THREE.Box3().setFromPoints(pts).getCenter(V()); let d = 14;
      for (let n = 0; n < 9; n++) { c2.position.copy(c).addScaledVector(dir, d); c2.lookAt(c); c2.updateMatrixWorld(); const q = pts.map(p => p.clone().project(c2)), X = q.map(p => p.x), Y = q.map(p => p.y), x0 = Math.min(...X), x1 = Math.max(...X), y0 = Math.min(...Y), y1 = Math.max(...Y), e = c2.matrixWorld.elements; c.addScaledVector(V(e[0], e[1], e[2]), ((x0 + x1) / 2) * d * t * asp).addScaledVector(V(e[4], e[5], e[6]), ((y0 + y1) / 2) * d * t); d *= Math.max((x1 - x0) / 2 / fw, (y1 - y0) / 2 / fh); }
      this.home = this.goal = { t: c, d: Math.max(d, 16), dir };
    }
    this.ctl.minDistance = this.inside ? this.goal.d * 0.5 : 2; this.ctl.maxDistance = this.goal.d * (this.inside ? 60 : 2.2);
    if (now === 'glide') { if (this.goal) this.goal.pace = 5; } else if (now || !this.motion) this.jump();
  }
  jump() { if (!this.goal) return; this.ctl.target.copy(this.goal.t); this.cam.position.copy(this.goal.t).addScaledVector(this.goal.dir, this.goal.d); }
  resize(glide) {
    if (!this.lesson) return; const w = (this.w = this.canvas.clientWidth), h = (this.h = this.canvas.clientHeight), cam = this.cam, small = innerWidth < 820, panel = innerWidth < 1120 ? 330 : 400, m = (this.m = small ? { l: 8, r: 50, t: 92, b: 30 } : { l: panel, r: 60, t: 142, b: 168 });
    this.r.setSize(w, h, false); cam.aspect = w / h; cam.setViewOffset(w, h, w / 2 - (m.l + (w - m.l - m.r) / 2), h / 2 - (m.t + (h - m.t - m.b) / 2), w, h); cam.updateProjectionMatrix(); this.uiAt = 0; this.aim(glide === true ? 'glide' : true);
  }
  center(l) { return this.nodes[l].reduce((a, o) => a.add(o.h), V()).divideScalar(this.nodes[l].length); }
  spotOf(e) { if (e.at) return typeof e.at === 'function' ? e.at() : e.at; const N = this.nodes; return e.l === 'edge' ? N[0][0].p.clone().lerp(N[1][0].p, 0.5) : N[Math.min(e.l, N.length - 1)][Math.min(e.i, N[Math.min(e.l, N.length - 1)].length - 1)].p; }
  // Move in on part of the scene: how far towards it, how close, and a slight turn so depth is felt.
  shot(c, near, close, turn, pace = 1.7) { if (!this.motion || this.inside || !this.home || performance.now() < this.free) return; const H = this.home; this.goal = { t: H.t.clone().lerp(c, near * 0.6), d: H.d * (1 - (1 - close) * 0.6), dir: H.dir.clone().applyAxisAngle(V(0, 1, 0), turn), pace }; }
  say(text, at) { this.evt = { at, text, until: performance.now() + 5500 }; this.spotKey = null; this.shot(this.spotOf(this.evt), 0.35, 0.8, 0.16, 2.6); }
  // One callout at a time. Something you just changed wins; otherwise, at slow speed, the current stage explains itself.
  guide() {
    const { sim } = this, now = performance.now(), L = sim.sizes.length - 1; if (sim.event && sim.event !== this.seen) { this.seen = sim.event; if (!sim.selected && (sim.event.l === 'edge' ? 1 : sim.event.l) < this.shownTo) { const e = { ...sim.event }; this.evt = { ...e, until: now + 5500 }; this.shot(e.l === 'edge' ? this.spotOf(e) : this.center(Math.min(e.l, L)), 0.32, 0.86, 0.16, 2.6); this.last = null; } }
    if (this.evt && now > this.evt.until) { this.evt = null; if (this.home) this.shot(this.home.t, 0, 1, 0); }
    const slow = !sim.selected && this.shownTo > L && (sim.speed === 0 || sim.stepping || (!sim.playing && sim.hand)), key = sim.si + '|' + sim.sample.p; let c = this.evt && !sim.selected ? this.evt : null;
    if (!c && slow && (sim.playing || sim.hand)) {
      const s = sim.seg, g = s.g; c = s.k === 'forward' ? { l: g + 1, i: 0 } : s.k === 'loss' ? { l: L, i: 0 } : s.k === 'backward' ? { l: g || 1, i: 0 } : { l: 'edge', i: 0 }; c.text = sim.say(); c.back = s.k === 'backward';
      if (this.last !== key) { this.last = key; const f = (c.l === 'edge' ? 0 : c.l / L) - 0.5; s.k === 'update' ? this.shot(this.home.t, 0, 1, 0) : s.k === 'loss' ? this.shot(this.center(L), 0.42, 0.78, -0.2) : this.shot(this.center(c.l), 0.3, 0.88, (c.back ? 0.22 : -0.22) * f * 2); }
    } else if (!c && this.last) { this.last = null; this.shot(this.home.t, 0, 1, 0); }
    this.call.classList.toggle('on', !!c); this.lead.classList.toggle('on', !!c); if (!c) return; if (this.call.textContent !== c.text) this.call.textContent = c.text; this.call.classList.toggle('back', !!c.back);
    const p = this.spotOf(c), [x, y] = this.project(p), W = this.call.offsetWidth, H = this.call.offsetHeight, r = c.l === 'edge' ? 0 : this.radius(p) * 0.8;
    // Try the space all round the target and take the spot that hides the fewest neurons and controls.
    if (this.spotKey !== c.text || now > (this.spotAt ?? 0)) {
      const balls = this.nodes.flat().map(o => [...this.project(o.p), this.radius(o.p)]), ui = [...this.boxes, ...this.heads.filter(e => e.style.opacity !== '0').map(e => e.getBoundingClientRect())], cost = k => { const [X, Y] = this.spot(k, x, y, r, W, H); let v = k.d * 0.2; const ax = Math.max(0, X - x, x - X - W), ay = Math.max(0, Y - y, y - Y - H); if (Math.hypot(ax, ay) < r + 14) v += 800; for (const [a, b, q] of balls) { const ox = Math.min(X + W, a + q) - Math.max(X, a - q), oy = Math.min(Y + H, b + q) - Math.max(Y, b - q); if (ox > 0 && oy > 0) v += ox * oy * 0.05; } for (const u of ui) if (X < u.right + 10 && X + W > u.left - 10 && Y < u.bottom + 10 && Y + H > u.top - 10) v += 900; return v; };
      let best = null, bc = 1e9; for (let a = 0; a < 16; a++) for (const d of [46, 100, 170]) { const k = { a: (a / 16) * Math.PI * 2, d }, v = cost(k); if (v < bc) { bc = v; best = k; } } const fresh = this.spotKey !== c.text; if (fresh || cost(this.at) > bc + 60) this.at = best; if (fresh) this.cx = null; this.spotKey = c.text; this.spotAt = now + 400;
    }
    const [X, Y] = this.spot(this.at, x, y, r, W, H); if (this.cx == null) { this.cx = X; this.cy = Y; } this.cx += (X - this.cx) * 0.18; this.cy += (Y - this.cy) * 0.18; this.call.style.transform = `translate(${this.cx}px,${this.cy}px)`;
    const ex = Math.max(this.cx, Math.min(this.cx + W, x)), ey = Math.max(this.cy, Math.min(this.cy + H, y)), a = Math.atan2(ey - y, ex - x), sx = x + Math.cos(a) * r, sy = y + Math.sin(a) * r; this.lead.firstChild.setAttribute('d', `M${sx} ${sy}L${ex} ${ey}`); this.lead.lastChild.setAttribute('cx', sx); this.lead.lastChild.setAttribute('cy', sy);
  }
  spot(k, x, y, r, W, H) { const c = Math.cos(k.a), s = Math.sin(k.a), t = Math.min(W / 2 / Math.max(1e-3, Math.abs(c)), H / 2 / Math.max(1e-3, Math.abs(s))), m = 12; return [Math.max(m, Math.min(this.w - W - m, x + c * (r + k.d + t) - W / 2)), Math.max(m, Math.min(this.h - H - m, y + s * (r + k.d + t) - H / 2))]; }
  radius(p) { const up = V(0, 1, 0).applyQuaternion(this.cam.quaternion), a = this.project(p), b = this.project(p.clone().addScaledVector(up, 0.5)); return Math.hypot(a[0] - b[0], a[1] - b[1]); }
  ui() { return (innerWidth < 820 ? ['#top', '#tools'] : ['#top', '#panel', '#go', '#result', '#tools']).map(q => document.querySelector(q)).filter(e => e.offsetWidth).map(e => e.getBoundingClientRect()); }

  // Slow computer: after two seconds of slow frames, draw a little less sharply and refresh shadows every third frame.
  adapt() {
    const now = performance.now(), ms = now - (this.was ?? now); this.was = now; this.beat = (this.beat ?? 0) + 1; if (ms > 0 && ms < 400) this.pace = (this.pace ?? 16) * 0.95 + ms * 0.05;
    if (this.pace < 26 || !this.slowAt) this.slowAt = now;
    if (now - this.slowAt > 2000 && (this.level ?? 0) < 2) { this.level = (this.level ?? 0) + 1; this.slowAt = now; this.r.setPixelRatio(Math.min(devicePixelRatio, this.level === 1 ? 1.5 : 1.2)); this.r.shadowMap.autoUpdate = false; }
    if (this.level && this.beat % 3 === 0) this.r.shadowMap.needsUpdate = true;
  }
  frame(dt) {
    if (!this.lesson) return; this.turn = (this.turn ?? 0) + 1; this.adapt(); const { ctl, cam } = this; this.clock += dt; if (this.clock > this.uiAt) { this.boxes = this.ui(); this.uiAt = this.clock + 0.5; } this.guide(); this.network(dt);
    if (this.goal) { const k = 1 - Math.exp(-(this.goal.pace ?? 3.4) * dt), dir = cam.position.clone().sub(ctl.target), d = dir.length(); ctl.target.lerp(this.goal.t, k); dir.normalize().lerp(this.goal.dir, k).setLength(d + (this.goal.d - d) * k); cam.position.copy(ctl.target).add(dir); if (Math.abs(d - this.goal.d) < 0.004 && ctl.target.distanceTo(this.goal.t) < 0.004) this.goal = null; }
    ctl.update(); cam.updateMatrixWorld(); this.unit = this.radius(this.inside ? this.inside.o.p : ctl.target) * 2; this.placeNet(); this.r.render(this.scene, cam);
  }
  face(o) { // paint what this neuron answers for every possible input onto its pearl
    const key = this.paint ? 'm' + this.sim.version : 'w'; if (o.key === key) return; if (this.paint && o.key) { const all = this.nodes.flat(), K = Math.ceil(all.length / 5); this.turn = (this.turn ?? 0) % K; if (all.indexOf(o) % K !== this.turn) return; } /* a few pearls per frame keeps big networks smooth */ o.key = key; const m = this.paint && this.sim.maps[o.l][o.i]; for (let k = 0; k < GRID * GRID; k++) { const v = m ? m[k] : 0, a = m ? Math.min(1, Math.abs(v)) ** 0.7 * 0.9 : 0, Q = v > 0 ? P : N; for (let c = 0; c < 3; c++) o.px[k * 4 + c] = 250 + (Q[c] - 250) * a; } if (!m) o.px.fill(255); o.tex.needsUpdate = true;
  }
  network(dt) {
    const { sim } = this, S = sim.sizes, seg = sim.seg, run = sim.playing || sim.stepping || sim.p > 0, sel = sim.selected, dm = Math.max(1e-6, ...sim.view.D.slice(1).flatMap(d => Array.from(d, Math.abs)));
    this.impact(dm); if (!sel) this.world.tick(dt);
    for (const o of this.nodes.flat()) {
      const { l, i } = o, me = sel && sel[0] === l && sel[1] === i; o.open = damp(o.open, me ? 1 : 0, 4, dt); o.vis = o.wait > 0 ? 0 : damp(o.vis, sel && !me ? 0 : 1, me ? 20 : 6.5, dt); o.out = damp(o.out, sim.off(l, i) && !me ? 1 : 0, 9, dt);
      o.a = damp(o.a, sim.shown(l, i), 9, dt); o.d = damp(o.d, run && seg.k === 'backward' && l && seg.g === l - 1 ? Math.abs(sim.view.D[l][i]) / dm : 0, 9, dt); o.f = damp(o.f, run && seg.k === 'forward' && seg.g === l ? 1 : 0, 9, dt); o.s = damp(o.s, this.hover?.l === l && this.hover?.i === i ? 1 : 0, 12, dt);
      o.group.visible = o.live && o.wait <= 0 && o.vis > 0.02; o.group.position.copy(o.p); o.hit.position.copy(o.p); o.lean.lerp(new THREE.Vector3(-o.v.y, o.v.x, -o.v.x).multiplyScalar(0.11 * FEEL).clampLength(0, 0.6 * FEEL), 1 - Math.exp(-14 * dt)); o.group.rotation.set(o.lean.x, o.lean.y, o.lean.z); o.size = 1 - o.out * 0.68; o.group.scale.setScalar(Math.max(0.001, o.vis) * (1 + o.s * 0.08) * (1 - o.out * 0.68)); this.face(o); const e = ease(o.open);
      if (this.paint) o.mat.color.set('#fff').lerp(tint(new THREE.Color(), 0, o.d), o.d); else tint(o.mat.color, o.a * (1 - o.open), o.d); for (const [g, k] of [[o.A, -1], [o.B, 1]]) { g.position.x = k * (e * 2.1 + o.s * 0.035); g.scale.setScalar(1 + e * 0.65); g.rotation.y = -k * e * 0.35; } o.mat.emissive.copy(o.mat.color); o.mat.emissiveIntensity = this.paint ? 0 : 0.08 + o.f * 0.15;
    }
    // A single neuron keeps its error to itself: nothing travels back along the wires.
    const on = run && (seg.k === 'forward' || (seg.k === 'backward' && S.length > 2)), fw = seg.k === 'forward'; this.shut = damp(this.shut, sel ? 0 : 1, sel ? 7 : 2.6, dt); this.wall.material.opacity = 0.17 * this.shut;
    for (const e of this.edges) {
      const w = sim.net.W[e.l][e.j * S[e.l - 1] + e.i]; e.w = damp(e.w, w, 7, dt); const k = Math.min(1, Math.abs(e.w) / 2.2), h = this.hover, near = !h || (e.l === h.l && e.j === h.i) || (e.l === h.l + 1 && e.i === h.i); let I = 0;
      if (on && seg.g === e.l - 1) { const c = fw ? w * sim.view.A[e.l - 1][e.i] : w * (sim.view.D[e.l][e.j] / dm); I = c ? (0.35 + 0.65 * Math.min(1, Math.abs(c) * 1.2)) * Math.min(1, Math.sin(Math.PI * Math.min(1, sim.p)) * 3) : 0; e.u.uC.value.set(fw ? (c >= 0 ? POS : NEG) : BACK); e.u.uP.value = fw ? sim.p : 1 - sim.p; }
      e.k = k; this.bend(e, dt); const gone = 1 - Math.max(this.nodes[e.l][e.j].out, this.nodes[e.l - 1][e.i].out); e.mesh.visible = e.grow > 0.01 && this.shut * gone > 0.03; e.u.uI.value = I; e.u.uR.value = (0.003 + k * 0.03) * this.shut * gone; paintWire(e.mat, e.w, near);
    }
    this.inside?.frame(dt);
  }
  // Lay a wire from pearl to pearl through the swinging middle of its string. New wires grow out of their source.
  bend(e, dt) {
    const { a, b, m, u } = e, ok = a.live && b.live && a.wait <= 0 && b.wait <= 0 && a.p.distanceTo(a.h) + b.p.distanceTo(b.h) < 2.2; e.grow = ok || (e.grow > 0.5 && a.live && b.live) ? Math.min(1, e.grow + dt * 1.8) : 0; u.uG.value = ease(e.grow);
    const A = u.uA.value.set(0.5 * a.size, 0, 0).applyEuler(a.group.rotation).add(a.p), B = u.uB.value.set(-0.5 * b.size, 0, 0).applyEuler(b.group.rotation).add(b.p), reach = Math.max(0.35, (B.x - A.x) * 0.5), dx = (m.x - (a.p.x + b.p.x) / 2) * 1.33, dy = (m.y - (a.p.y + b.p.y) / 2) * 1.33, dz = (m.z - (a.p.z + b.p.z) / 2) * 1.33;
    u.uC1.value.set(A.x + reach + dx, A.y + dy, A.z + dz); u.uC2.value.set(B.x - reach + dx, B.y + dy, B.z + dz);
  }
  // When a signal lands it hits the pearls it reaches, and plucks the wires it travelled along.
  impact(dm) {
    const { sim } = this, seg = sim.seg, was = this.seg; if (seg === was) return; this.seg = seg; if (!was || !(sim.playing || sim.stepping || sim.hand) || sim.selected || this.shownTo < sim.sizes.length) return; const q = FEEL ** 0.6 * (sim.speed > 1 ? 0.5 : 1), flip = () => (Math.random() < 0.5 ? -1 : 1);
    const push = (l, f) => this.nodes[l]?.forEach((o, i) => { const s = f(i); o.v.x += 2.1 * q * s; o.v.y += flip() * 0.5 * q * Math.abs(s); }), pluck = (l, f) => { for (const e of this.edges) if (l < 0 || e.l === l) { const s = f(e); e.mv.y += flip() * s * q; e.mv.z += s * 0.8 * q; } };
    if (was.k === 'forward') { push(was.g + 1, i => 0.35 + 0.65 * Math.min(1, Math.abs(sim.shown(was.g + 1, i)))); pluck(was.g + 1, e => 0.5 + e.k * 1.6); }
    else if (was.k === 'backward') { if (sim.sizes.length > 2) push(was.g, () => -0.6); if (sim.sizes.length > 2) pluck(was.g + 1, e => 0.4 + e.k * 1.4); }
    else if (was.k === 'loss') push(sim.sizes.length - 1, i => -(0.4 + 0.9 * Math.min(1, Math.abs(sim.view.D[sim.sizes.length - 1]?.[i] ?? 0) / dm)));
    else pluck(-1, e => 0.5 + e.k * 1.5);
  }
  placeNet() {
    const { sim } = this, sel = sim.selected, L = sim.sizes.length - 1, t = sim.task, back = this.lesson.values === 'd' && (sim.seg.k === 'backward' || sim.seg.k === 'update');
    this.heads.slice(0, L + 1).forEach((el, l) => { const row = this.nodes[l], top = row.length > 1 ? row[0].h : row[0].p, [x, y] = this.project(V(top.x, top.y + (this.lesson.edit && l && l < L ? 0.98 : 0.86))), hid = !!sel || l >= this.shownTo || this.boxes.some(b => x > b.left - 50 && x < b.right + 50 && y > b.top - 26 && y < b.bottom + 26); el.style.transform = `translate(${x}px,${y}px) translate(-50%,var(--up,-50%))`; el.style.opacity = hid ? 0 : 1; el.inert = hid; });
    for (const { el, o } of this.tags) {
      const out = o.l === L, lit = sim.lit?.[o.l], a = sim.view.A[o.l][o.i], err = back && o.l > 0 && (sim.seg.k === 'update' || sim.seg.g < o.l), p = this.project(out ? V(o.p.x + 0.56, o.p.y) : V(o.p.x, o.p.y - 0.66)); el.style.opacity = sel || !o.live || o.wait > 0 || !(lit || err) || o.vis < 0.9 ? 0 : 1; el.classList.toggle('err', err);
      this.put(el, p, err ? `error ${num(sim.view.D[o.l][o.i])}` : out && t.outs > 1 ? `${'ABC'[o.i]} ${Math.round(a * 100)}%` : num(a), out ? 8 : 0, 0);
    }
    this.inside?.place(); this.numbers();
  }
  // Each line carries its weight and each neuron its bias. Where they cannot all fit, the strongest weights win, or those of the neuron being pointed at.
  numbers() {
    const { sim, edges, hover: h } = this, one = sim.sizes.length === 2 && sim.sizes[1] === 1 && innerWidth > 819, off = !this.weights || !!sim.selected || this.shut < 0.6, now = this.clock, key = h ? h.l + ',' + h.i : '';
    const at = (e, s) => { const t = 1 - s, { uA, uC1, uC2, uB } = e.u; return this.project(V().addScaledVector(uA.value, t * t * t).addScaledVector(uC1.value, 3 * t * t * s).addScaledVector(uC2.value, 3 * t * s * s).addScaledVector(uB.value, s * s * s)); };
    const weight = e => sim.net.W[e.l][e.j * sim.sizes[e.l - 1] + e.i], text = e => (one ? `w${'₁₂₃₄₅₆₇₈₉'[e.i]} = ` : '') + num(weight(e)), bias = o => `b = ${num(sim.net.b[o.l][o.i])}`, under = o => this.project(V(o.p.x, o.p.y - 0.64, o.p.z));
    const ready = o => o.live && o.wait <= 0 && o.vis > 0.9 && o.out < 0.5;
    if (!off && (now > this.chipAt || key !== this.chipKey)) {
      this.chipAt = now + 0.25; this.chipKey = key; const px = one ? 9.4 : 8.6, H = one ? 28 : 22, taken = this.boxes.map(b => [b.left, b.top, b.right, b.bottom]), fits = ([x, y], w) => { const b = [x - w / 2, y - H / 2, x + w / 2, y + H / 2]; if (b[0] < 4 || b[2] > this.w - 4 || taken.some(t => b[0] < t[2] + 2 && b[2] > t[0] - 2 && b[1] < t[3] + 1 && b[3] > t[1] - 1)) return false; taken.push(b); return true; };
      for (const el of this.heads) if (el.style.opacity !== '0') { const b = el.getBoundingClientRect(); taken.push([b.left, b.top, b.right, b.bottom]); }
      for (const q of this.biases) q.on = ready(q.o) && (!h || (h.l === q.o.l && h.i === q.o.i)) && (h || this.unit > 44 || sim.sizes[q.o.l] === 1) && fits(under(q.o), bias(q.o).length * px + 10);
      const mine = edges.filter(e => e.grow > 0.95 && ready(e.a) && ready(e.b) && (!h || (e.l === h.l && e.j === h.i) || (e.l === h.l + 1 && e.i === h.i))), rank = e => Math.abs(weight(e)) + (e.on ? 0.35 : 0), base = taken.length;
      // A gap with many lines keeps to its six strongest. When a label finds no room, try again with that one placed first.
      let order = mine.sort((a, b) => rank(b) - rank(a)), best = null;
      for (let go = 0; go < 8 && (!best || best.lost.length); go++) {
        taken.length = base; const put = [], lost = [], shown = []; let extra = 0;
        for (const e of order) { if (!h && sim.sizes[e.l] * sim.sizes[e.l - 1] > 12 && (shown[e.l] ?? 0) > 5) { extra++; continue; } const w = text(e).length * px + 10, s = [...(e.on && !go ? [e.slot] : []), 0.5, 0.4, 0.6, 0.3, 0.7, 0.22, 0.78, 0.35, 0.65, 0.45, 0.55, 0.26, 0.74, 0.16, 0.84].find(s => fits(at(e, s), w)); if (s == null) lost.push(e); else { put.push([e, s]); shown[e.l] = (shown[e.l] ?? 0) + 1; } }
        if (!best || lost.length < best.lost.length) best = { put, lost, extra }; if (extra) break; order = [...lost, ...order.filter(e => !lost.includes(e))];
      }
      const want = new Set(best.put.map(([e, s]) => { if (!e.on) e.s = s; e.slot = s; return e; }));
      for (const e of edges) e.on = want.has(e); this.crowded = !h && best.lost.length + best.extra > 0;
    }
    if (off) this.crowded = false;
    const put = (el, on, p, t, cls) => { el.style.opacity = on ? 1 : 0; if (!on) return; if (el.t !== t) el.textContent = el.t = t; if (el.c !== cls) el.className = el.c = cls; el.style.transform = `translate(${p[0]}px,${p[1]}px) translate(-50%,-50%)`; };
    for (const e of edges) { const on = !off && e.on && e.grow > 0.95; if (on) e.s += (e.slot - e.s) * 0.15; put(e.el, on, on && at(e, e.s), on && text(e), `chip${one ? ' big' : ''} ${weight(e) < 0 ? 'neg' : 'pos'}`); }
    for (const q of this.biases) { const on = !off && q.on && ready(q.o); put(q.el, on, on && under(q.o), on && bias(q.o), `chip bias${one ? ' big' : ''}`); }
  }
}
