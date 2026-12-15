// The one look of the app: pearls with gold seams on a pale gradient. Materials, light and geometry helpers.
import * as THREE from 'three';
export const POS = '#f2553d', NEG = '#2f6fdd', BACK = '#a12bd6', GOLD = '#d9c08a', INK = '#1b2436', CLASS = ['#f2553d', '#2f6fdd', '#d99a1c'];
export const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
export const damp = (a, b, k, dt) => a + (b - a) * (1 - Math.exp(-k * dt));
export const ease = x => x * x * (3 - 2 * x);
const C = c => new THREE.Color(c), cPos = C(POS), cNeg = C(NEG), cBack = C(BACK), cRest = C('#f4f1ee');
// Signed value -> pearl colour; d blends in the backward-pass colour.
export const tint = (c, a, d = 0) => c.copy(cRest).lerp(a > 0 ? cPos : cNeg, Math.min(1, Math.abs(a) * 1.15)).lerp(cBack, Math.min(0.8, d));
export const bead = (color = '#f4f1ee') => new THREE.MeshPhysicalMaterial({ color, roughness: 0.18, clearcoat: 1, clearcoatRoughness: 0.05, envMapIntensity: 0.75 });
export const gold = () => new THREE.MeshStandardMaterial({ color: GOLD, metalness: 1, roughness: 0.2 });
export const flatMat = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity, toneMapped: false });
export const ball = (r, mat) => { const m = new THREE.Mesh(new THREE.SphereGeometry(r, 48, 32), mat); m.castShadow = true; return m; };

const BG_VERT = 'varying vec3 vD; void main(){ vD=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }';
export function studio(renderer) {
  const s = new THREE.Scene();
  s.add(new THREE.Mesh(new THREE.SphereGeometry(50, 32, 32), new THREE.ShaderMaterial({ side: THREE.BackSide, vertexShader: BG_VERT, uniforms: { a: { value: C('#ffffff') }, b: { value: C('#dfe6f1') }, c: { value: C('#d9c9d6') } },
    fragmentShader: 'varying vec3 vD; uniform vec3 a,b,c; void main(){ float h=normalize(vD).y; gl_FragColor=vec4(h>0.?mix(b,a,pow(h,.7)):mix(b,c,pow(-h,.6)),1.); }' })));
  for (const { p, w, h, i } of [{ p: [-8, 8, 6], w: 7, h: 6, i: 6 }, { p: [9, 3, 5], w: 1.6, h: 10, i: 7 }]) { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: C('#fff').multiplyScalar(i), side: THREE.DoubleSide })); m.position.set(...p); m.lookAt(0, 0, 0); s.add(m); }
  const g = new THREE.PMREMGenerator(renderer), t = g.fromScene(s, 0.015).texture; g.dispose(); disposeTree(s); return t;
}
// Full-screen gradient fixed to the view, dithered so it never bands.
export function backdrop() {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ depthWrite: false, depthTest: false, vertexShader: 'varying vec2 u; void main(){ u=uv; gl_Position=vec4(position.xy,1.,1.); }',
    fragmentShader: `varying vec2 u; float hash(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z);}
      vec3 hex(float r,float g,float b){return pow(vec3(r,g,b)/255.,vec3(2.2));}
      void main(){ vec3 c=mix(hex(214.,223.,240.),hex(252.,250.,249.),smoothstep(0.,1.,u.y*.8+u.x*.2)); c=mix(c,hex(246.,226.,224.),.55*smoothstep(.75,0.,length(u-vec2(.9,.05)))); c+=(hash(gl_FragCoord.xy)-.5)/170.; gl_FragColor=vec4(max(c,0.),1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      }` }));
  m.frustumCulled = false; m.renderOrder = -10; return m;
}
// A tube whose width follows |weight| and that carries a travelling signal.
export function tube({ swell = 1.2, width = 0.05 } = {}) {
  const u = { uR: { value: 0.01 }, uP: { value: -1 }, uI: { value: 0 }, uC: { value: new THREE.Color() } };
  const inject = m => {
    m.onBeforeCompile = s => {
      Object.assign(s.uniforms, u);
      s.vertexShader = 'uniform float uR,uP,uI; varying float vS;\n' + s.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
        float s_=uv.x; vS=s_; float q_=(s_-uP)/${width.toFixed(3)}; transformed+=normal*uR*(1.+${swell.toFixed(2)}*uI*exp(-q_*q_));`);
      s.fragmentShader = 'uniform float uP,uI; uniform vec3 uC; varying float vS;\n' + s.fragmentShader.replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        float q_=(vS-uP)/${width.toFixed(3)}; float g_=clamp(uI*exp(-q_*q_),0.,1.); diffuseColor.rgb*=1.-g_; diffuseColor.a=mix(diffuseColor.a,1.,g_); totalEmissiveRadiance=mix(totalEmissiveRadiance,uC*.9,g_);`);
    };
    m.customProgramCacheKey = () => `tube|${swell}|${width}|${m.type}`; return m;
  };
  return { mat: inject(new THREE.MeshStandardMaterial({ roughness: 0.35, transparent: true })), depth: inject(new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking })), u };
}
// A bendable wire: the GPU draws it along a curve that the physics moves every frame, so one shape serves them all.
const strand = (() => { const n = 40, r = 8, uv = [], ix = []; for (let i = 0; i <= n; i++) for (let j = 0; j <= r; j++) uv.push(i / n, j / r); for (let i = 0; i < n; i++) for (let j = 0; j < r; j++) { const a = i * (r + 1) + j, b = a + r + 1; ix.push(a, a + 1, b, b, a + 1, b + 1); } const g = new THREE.BufferGeometry(), c = uv.length / 2; g.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(c * 3), 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(new Float32Array(c * 3), 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(ix); return g; });
export function wire() {
  const t = tube(), u = Object.assign(t.u, { uA: { value: V() }, uB: { value: V() }, uC1: { value: V() }, uC2: { value: V() }, uG: { value: 1 } });
  for (const m of [t.mat, t.depth]) {
    const prev = m.onBeforeCompile; m.onBeforeCompile = s => {
      prev(s); s.vertexShader = `uniform vec3 uA,uB,uC1,uC2; uniform float uG;
        vec3 wireAt(float s){ float t=1.-s; return t*t*t*uA+3.*t*t*s*uC1+3.*t*s*s*uC2+s*s*s*uB; }
        vec3 wireOut(){ float s=uv.x*uG,t=1.-s; vec3 T=normalize(t*t*(uC1-uA)+2.*t*s*(uC2-uC1)+s*s*(uB-uC2)+vec3(1e-5,0.,0.)), N=normalize(cross(vec3(0.,0.,1.),T)); float a=uv.y*6.2831853; return cos(a)*N+sin(a)*cross(T,N); }
        ` + s.vertexShader.replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\nobjectNormal=wireOut();').replace('transformed+=normal*uR', 'transformed=wireAt(uv.x*uG); transformed+=wireOut()*uR');
    };
    m.customProgramCacheKey = () => 'wire|' + m.type;
  }
  const mesh = new THREE.Mesh(strand(), t.mat); mesh.customDepthMaterial = t.depth; mesh.castShadow = true; mesh.frustumCulled = false; return { mesh, mat: t.mat, u };
}
export const tubeGeo = (curve, seg = 44, rad = 8) => new THREE.TubeGeometry(curve, seg, 0.0005, rad, false);
export function paintWire(m, w, near = true) { const k = Math.min(1, Math.abs(w) / 2.2); m.color.copy(w > 0 ? cPos : cNeg); m.emissive.copy(m.color); m.emissiveIntensity = 0.2; m.opacity = near ? 0.4 + k * 0.6 : 0.08; }
export function disposeTree(root) { root.traverse(o => { o.geometry?.dispose(); for (const m of [o.material].flat()) if (m) { for (const v of Object.values(m)) if (v?.isTexture) v.dispose(); m.dispose(); } o.customDepthMaterial?.dispose(); if (o.isInstancedMesh) o.dispose(); }); }
// Plain horizontal shadow catcher for scenes that sit on a table.
export function floor(y) { const m = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.ShadowMaterial({ opacity: 0.16, color: '#2c4472' })); m.rotation.x = -Math.PI / 2; m.position.y = y; m.receiveShadow = true; return m; }
// A small lit table with its own camera, for the 3D pictures inside the lessons.
export function table(canvas, base) {
  const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); r.setPixelRatio(Math.min(devicePixelRatio, 2)); r.toneMapping = THREE.NeutralToneMapping; r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap;
  const scene = new THREE.Scene(); scene.environment = studio(r); scene.environmentIntensity = 0.75; const sun = new THREE.DirectionalLight('#fff', 1.9); sun.position.set(-3.5, 6, 2.5); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, far: 16 }); sun.shadow.radius = 4; sun.shadow.normalBias = 0.02; scene.add(sun, floor(base));
  return { r, scene, cam: new THREE.PerspectiveCamera(28, 1, 0.1, 60) };
}
