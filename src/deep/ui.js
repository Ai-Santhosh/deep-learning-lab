// Runs the CNN, RNN, LSTM, GRU and Transformer pages inside the same panel, playback bar and result corner as the first two.
import { World } from './world.js';
import { CNN } from './cnn.js';
import { RNN, LSTM, GRU } from './recur.js';
import { FORMER } from './former.js';
import { Trainer } from '../engine/deep.js';
import { snd } from '../sound.js';
import { INK } from '../look.js';
export const DEEP = { cnn: CNN, rnn: RNN, lstm: LSTM, gru: GRU, transformer: FORMER };
const $ = q => document.querySelector(q), el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h != null) e.innerHTML = h; return e; }, calm = matchMedia('(prefers-reduced-motion: reduce)');
export function deepPages(app, BUILD) {
  const kept = {}, box = $('#controls'), next = $('#go-next'), out = $('#out'); let world, id, P, step = 0, refresh = [], trainer, S; const api = { active: null, go: i => go(i) };
  const sync = () => refresh.forEach(f => f()), wake = () => { const s = api.active; sync(); if (S?.run && !s.playing && s.t === s.from) s.toggle(); };
  const EXTRA = {
    btns(c, s, done) { const row = el('div', 'row wide', `${c.label ? `<span>${c.label}</span>` : ''}<div class="chips"></div>`), list = c.list(); for (const [t, f] of list) { const b = el('button', '', t); b.type = 'button'; b.onclick = () => { f(s); done(); }; row.lastChild.append(b); } return [row, () => list.forEach(([, , on], i) => on && row.lastChild.children[i].setAttribute('aria-pressed', on(s)))]; },
    html(c, s) { const d = el('div', 'say'); return [d, () => { const h = c.html(s); if (d.h !== h) d.innerHTML = d.h = h; }]; },
    folds(c) { const d = el('div', 'folds', c.list.map(([a, b], i) => `<details${i ? '' : ' open'}><summary>${a}</summary><div>${b}</div></details>`).join('')); return [d, () => {}]; },
    // Real training in the browser, started and paused by the reader.
    train(c, s) {
      const kind = typeof S.train === 'function' ? S.train(s.id) : S.train, d = el('div', 'train', '<canvas role="img" aria-label="Loss over time"></canvas><p></p><div><button type="button" class="pill"></button><button type="button" class="link">Use the finished network</button></div>'), [cv, p, btns] = d.children, [go_, done] = btns.children; let seed = 0, key;
      const begin = () => { trainer = { t: new Trainer(kind, ++seed), on: true, at: 0, kind }; s.use(trainer.t.model); snd('whoosh'); }; go_.onclick = () => { if (!trainer || trainer.t.done) begin(); else trainer.on = !trainer.on; key = ''; sync(); }; done.onclick = () => { trainer = null; if (s.good) s.use(s.good); else s.swap(s.kind); s.t = s.end; s.apply(); key = ''; sync(); };
      return [d, () => { const t = trainer?.t, k = [t?.step, trainer?.on, cv.clientWidth].join(); if (k === key || !cv.clientWidth) return; key = k; go_.textContent = !t ? 'Start from random' : t.done ? 'Train again' : trainer.on ? 'Pause' : 'Continue'; done.hidden = !t; p.innerHTML = t ? `Step <b>${t.step}</b> of ${t.n}<br><b>${Math.round(t.acc * 100)}%</b> right on new ${kind === 'cnn' ? 'digits' : 'sentences'}<br>Loss <b>${(t.ema ?? t.hist[0] ?? 0).toFixed(2)}</b>` : 'You are looking at the finished network.';
        const w = cv.clientWidth, h = cv.clientHeight, q = Math.min(devicePixelRatio, 2), g = cv.getContext('2d'); cv.width = w * q; cv.height = h * q; g.scale(q, q); g.strokeStyle = '#1b243633'; g.beginPath(); g.moveTo(0, h - 1); g.lineTo(w, h - 1); g.stroke(); if (t) { const m = Math.max(0.5, ...t.hist); g.lineWidth = 2.2; g.lineJoin = 'round'; g.strokeStyle = INK; g.beginPath(); t.hist.forEach((v, i) => g.lineTo((i / 80) * w, h - 3 - (v / m) * (h - 8))); g.stroke(); } }];
    },
  };
  const ALL = { ...BUILD, ...EXTRA };
  function go(i, first) {
    step = i; S = P.steps[i]; $('#leadText').hidden = i > 0; trainer = null; const s = api.active; s.playing = false; s.full = false; s.from = 0; s.until = null; if (s.good) s.model = s.good; s.back = false; s.jump = go; [...$('#steps').children].forEach((li, n) => { li.className = n < i ? 'past' : n === i ? 'now' : ''; li.firstChild.setAttribute('aria-expanded', n === i); });
    S.enter(s); if (S.full) { s.full = true; s.load(); } world.motion = app.stage.motion && !calm.matches; const at = typeof S.view === 'function' ? S.view(s) : S.view; world.look(at, first); document.body.dataset.run = !!S.run;
    box.replaceChildren(); const home = $('#steps').children[i].lastChild; home.replaceChildren(el('p', '', S.text), box); refresh = S.controls.map(c => { const [row, f] = ALL[c.type](c, s, wake); box.append(row); return f; }); sync(); const t = S.next ?? P.next?.[1]; next.hidden = !t; next.textContent = t ?? ''; home.append(next); if (S.run && !calm.matches) s.toggle(); shown = null; if (!first) $('#steps').children[i].scrollIntoView({ block: 'nearest', behavior: calm.matches ? 'auto' : 'smooth' });
  }
  next.addEventListener('click', e => { if (!api.active) return; e.stopImmediatePropagation(); if (!S.next) { location.hash = P.next[0]; return; } go(step + 1); $('#steps').children[step].firstChild.focus({ preventScroll: true }); }, true);
  api.open = to => {
    if (to === id) return; api.close(); id = to; P = DEEP[to]; document.body.dataset.deep = 'true'; world ??= app.world = new World($('#deep'), $('#dtags')); const k = (kept[to] ??= { scene: P.make(world), step: 0 }); api.active = app.deepScene = k.scene; k.scene.set = null;
    $('h1').textContent = P.title; $('#leadText').textContent = P.lead; $('#leadText').hidden = false; $('#learn').hidden = true; $('#note').textContent = ''; $('#inside').hidden = true; document.title = `${P.short} | Deep learning lab`; $('#steps').replaceChildren(...P.steps.map((s, i) => { const li = el('li', '', `<button type="button">${s.name}</button><div></div>`); li.firstChild.onclick = () => go(i); return li; })); out.hidden = false; go(k.step, true); $('#panel').scrollTop = 0; if (innerWidth < 820) scrollTo(0, 0);
  };
  api.close = () => { if (!id) return; kept[id].step = step; api.active.playing = false; api.active.set = null; world.clear(); api.active = null; id = null; trainer = null; out.hidden = true; delete document.body.dataset.deep; };
  let shown = '', beat = 0; api.frame = dt => {
    const s = api.active; if (trainer?.on) { trainer.t.work(9); trainer.at += dt; if (trainer.at > 0.3 || trainer.t.done) { trainer.at = 0; s.use(trainer.t.model); snd('tick', 0.5, 1 - Math.min(1, trainer.t.ema / 3)); } if (trainer.t.done) { trainer.on = false; snd(trainer.t.acc > 0.9 ? 'good' : 'bad'); } sync(); }
    s.tick(dt); world.tick(dt); beat += dt; if (beat > 0.12) { beat = 0; sync(); const o = s.out(), h = o?.html ? o.html : o ? `<b>${o.title}</b>${o.rows.map(([a, v, ok]) => `<span${ok ? ' class="want"' : ''}><em>${a}</em><i><u style="width:${Math.max(1, v * 100)}%"></u></i><output>${Math.round(v * 100)}%</output></span>`).join('')}<p>${o.note}</p>` : ''; if (h !== shown) { out.innerHTML = shown = h; out.hidden = !h; out.classList.toggle('sum', !!o?.html); } }
  };
  return api;
}
