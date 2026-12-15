import '@fontsource-variable/instrument-sans'; import './style.css';
import { Sim } from './engine/sim.js'; import { Stage } from './stage.js'; import { bind } from './ui.js';
const $ = q => document.querySelector(q), app = { sim: new Sim() };
try { app.stage = new Stage($('#scene'), $('#labels'), app.sim); } catch (e) { console.error(e); $('#fail').hidden = false; }
if (app.stage) {
  const draw = bind(app); let t0 = performance.now();
  (function loop(t) { requestAnimationFrame(loop); const dt = Math.min(0.1, Math.max(0.001, (t - t0) / 1000 || 0.016)); t0 = t; if (app.compare?.box.open) return; /* a lesson covers the page */ if (app.deep.active) return app.deep.frame(dt); app.sim.tick(dt); app.stage.frame(dt); draw(dt); })(t0);
  if (import.meta.env.DEV) { window.app = app; app.run = (s, dt = 1 / 60) => { for (let t = 0; t < s; t += dt) { if (app.deep.active) app.deep.frame(dt); else { app.sim.tick(dt); app.stage.frame(dt); draw(dt); } } }; }
}
