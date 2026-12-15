// The fourth lesson: where a plain ANN fails, shown with real networks that train when you open it.
import { sound as sw, snd } from './sound.js';
import { Trial, TESTS, TICKS, BEEP, words, FILL } from './engine/limits.js';
import { Board } from './board.js';
import { seg, slider, plane, when, fold } from './learn.js';
const ANN = '#c2361f', NEW = '#2459c4', TICK = 0.025;
const K = {
  image: { name: 'Image', kinds: ['Circle', 'Square', 'Triangle'], out: ['Circle', 'Square', 'Triangle'], ask: 'Which shape is it?', net: 'CNN', tell: 'Both networks only saw shapes in the middle, inside the gold frame. Drag the shape sideways.', move: 'Move the shape', at: a => (a ? `${Math.abs(a)} ${a < 0 ? 'left' : 'right'}` : 'Middle'), axis: ['Left', 'Right'], guess: 33 },
  text: { name: 'Text', kinds: ['Really good', 'Not bad', 'Really bad', 'Not good'], out: ['Good', 'Bad'], ask: 'Is the review good or bad?', net: 'CNN, two words at a time', tell: 'Both networks only saw reviews that start with the opinion, inside the gold frame. Drag the two coloured words along the sentence.', move: 'Move the words', at: a => `Word ${a + 1}`, axis: ['Start', 'End'], guess: 50 },
  audio: { name: 'Audio', kinds: ['Rising beep', 'Falling beep'], out: ['Rising', 'Falling'], ask: 'Does the pitch rise or fall?', net: 'CNN', tell: 'Both networks only heard beeps near the start, inside the gold frame. Drag the beep to a later time.', move: 'Move the beep', at: a => `${(a * TICK).toFixed(1)} s`, axis: ['Early', 'Late'], guess: 50 },
  time: { name: 'Time series', kinds: ['Switched on', 'Switched off'], out: ['On', 'Off'], ask: 'Is the machine on?', net: 'RNN', tell: 'A jump up means the machine was switched on, a jump down means off. This ANN takes 8 readings, so it only sees the gold frame. Drag the jump further back.', move: 'Move the jump', at: a => (a ? `${a} ago` : 'Now'), axis: ['Long ago', 'Now'], guess: 50, flip: true },
};
const USE = when(['Your data', 'Use', 'Why'], [['Rows in a table, such as price or age', 'ANN', 'Every column always means the same thing'], ['Images', 'CNN', 'Finds a pattern wherever it is'], ['Short sounds, or spotting a phrase', 'CNN', 'The same filter slides over time'], ['Sensor readings and time series', 'RNN, LSTM or GRU', 'Carries a memory from step to step'], ['Long text', 'Transformer', 'Any word can look at any other word']]);
const WHY = [
  ['Why does the ANN fail here?', '<p>Every input has its own weights. Learning a circle in the middle only trains the weights of the middle inputs. Move the circle and other weights take over, and those never learned anything about circles.</p><p>It has not learned “circle”. It has learned “these pixels are on”.</p>'],
  ['How do the other networks fix it?', '<p>A <b>CNN</b> uses one small set of weights and slides it over the whole input, so a pattern learned in one place is known in every place. An <b>RNN</b> reads one step at a time and keeps a memory, so an old event still counts.</p>'],
  ['Would more examples fix the ANN?', '<p>For moved patterns, yes, but it is expensive. We showed shapes in every place and measured the right answers on new images:</p><table><tr><th>Training images</th><th>ANN</th><th>CNN</th></tr><tr><td>30</td><td>64%</td><td>100%</td></tr><tr><td>100</td><td>77%</td><td>100%</td></tr><tr><td>300</td><td>89%</td><td>100%</td></tr><tr><td>1,000</td><td>98%</td><td>100%</td></tr></table><p>For the time series, more examples cannot help. The ANN never receives the older readings. A wider window helps only until the event is older than that too.</p>'],
  ['What about a real photo?', '<p>A colour photo of 224 × 224 pixels has 150,528 numbers. One hidden layer of 1,000 neurons would need about 150 million weights. A CNN layer with 64 filters of 3 × 3 needs 1,792.</p>'],
  ['Does an RNN also fix the moved words?', '<p>Not by itself. Trained only on reviews that start with the opinion, a small RNN also got just 50% to 59% of the moved ones right. It has to see the words in different places while training. Its strength is memory.</p>'],
];
const trials = {}, pct = v => `${Math.round(v * 100)}%`, mean = a => a.reduce((x, y) => x + y, 0) / a.length; let kept, sound;
function listen(kind, at, pluck) {
  if (!sw.on) document.querySelector('#mute').click();
  sound ??= new (window.AudioContext || window.webkitAudioContext)(); sound.resume(); const t = sound.currentTime + 0.05 + at * TICK, d = BEEP * TICK, o = sound.createOscillator(), g = sound.createGain(), [a, b] = kind ? [990, 330] : [330, 990]; o.frequency.setValueAtTime(a, t); o.frequency.linearRampToValueAtTime(b, t + d); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.16, t + 0.06); g.gain.setValueAtTime(0.16, t + d - 0.08); g.gain.linearRampToValueAtTime(0, t + d); o.connect(g).connect(sound.destination); o.start(t); o.stop(t + d + 0.02); pluck.t = 0; pluck.i = -1;
}
export const LIMITS = {
  title: 'Where an ANN fails', step: 3, cta: 'Back to your network',
  mount(el, wake, st) {
    st.id ??= 'image'; const { id } = st, k = K[id], t = TESTS[id], T = (trials[id] ??= new Trial(id)), size = t.max - t.min, toAt = u => (k.flip ? t.max - u : u + t.min), toU = a => (k.flip ? t.max - a : a - t.min); st.kind = Math.min(st.kind ?? 0, t.kinds - 1); st.at = k.flip ? 3 : id === 'audio' ? 4 : 0;
    el.innerHTML = `<p>An ANN gives every input its own weight. So it learns a pattern only in the place where it saw it. Move the pattern, and it has to guess.</p><div class="pickers">${seg('Kind of data', Object.fromEntries(Object.entries(K).map(([i, q]) => [i, q.name])), id, 'id')}${seg('Pattern', k.kinds, st.kind, 'kind')}</div><p class="tell">${k.tell}</p>
      <div class="bench"><div><canvas class="board" role="img" aria-label="The input as a row of 3D pearls. Use the slider below to move the pattern."></canvas><div class="runner">${id === 'audio' ? '<button type="button" class="pill" data-listen>Listen</button>' : ''}${slider('place', k.move, 0, size, 1, toU(st.at))}</div></div>
      <div><h3>${k.ask}</h3><div class="duel" aria-live="polite">${[['ANN', ANN], [k.net, NEW]].map(([n, c]) => `<div><p><i style="background:${c}"></i><b>${n}</b><span></span></p>${k.out.map(o => `<div class="odds"><span>${o}</span><span class="push"><b style="background:${c}"></b></span><output></output></div>`).join('')}</div>`).join('')}</div></div></div>
      <h3>Right answers in every place</h3><canvas class="plot" role="img"></canvas><div class="ends"><span>${k.axis[0]}</span><span>${k.axis[1]}</span></div><p class="sum"></p>${USE}${fold(WHY)}<a class="pill" href="#cnn">Next: CNN</a>`;
    const board = (kept ??= new Board(el.querySelector('.board'))), place = el.querySelector('#place'), play = { t: -1, i: -1 }; el.querySelector('.board').replaceWith(board.canvas); board.canvas.style.cursor = 'grab'; board.canvas.classList.toggle('low', id !== 'image'); board.lay_(id);
    const chart = () => {
      const p = plane(el.querySelector('.plot'), -0.5, size + 0.5, 0, 1, 14), { g, X, Y, w } = p, [a, b] = t.home.map(toU).sort((x, y) => x - y), sum = el.querySelector('.sum'); g.fillStyle = '#d9c08a55'; g.fillRect(X(a - 0.5), 0, X(b + 0.5) - X(a - 0.5), p.h); g.strokeStyle = '#1b243622'; g.lineWidth = 1; g.font = '500 14px "Instrument Sans", sans-serif'; g.fillStyle = '#4d586c'; for (const v of [0, 0.5, 1]) { g.beginPath(); g.moveTo(0, Y(v)); g.lineTo(w, Y(v)); g.stroke(); g.fillText(pct(v), 2, Y(v) + (v === 1 ? 17 : -5)); }
      const u = toU(st.at); g.strokeStyle = '#1b2436'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(u), 0); g.lineTo(X(u), p.h); g.stroke(); if (!T.scores) { sum.textContent = T.step ? `Training both networks, ${Math.round((T.step / t.steps) * 100)}% done` : 'Training both networks'; return; }
      for (const [key, c] of [['other', NEW], ['ann', ANN]]) { g.strokeStyle = c; g.lineWidth = 3; g.beginPath(); for (const s of [...T.scores].sort((x, y) => toU(x.at) - toU(y.at))) g.lineTo(X(toU(s.at)), Y(s[key])); g.stroke(); const s = T.scores.find(q => q.at === st.at); g.beginPath(); g.arc(X(u), Y(s[key]), 6, 0, 7); g.fillStyle = c; g.fill(); g.lineWidth = 2; g.strokeStyle = '#fff'; g.stroke(); }
      const home = s => s.at >= t.home[0] && s.at <= t.home[1], A = T.scores.filter(home), B = T.scores.filter(s => !home(s)), n = k.net.split(',')[0]; sum.innerHTML = `${id === 'time' ? 'Inside its window' : 'Where it trained'}, the ANN gets <b>${pct(mean(A.map(s => s.ann)))}</b> right. Everywhere else it gets <b>${pct(mean(B.map(s => s.ann)))}</b>, and pure guessing gives ${k.guess}%. The ${n} gets <b>${pct(mean(B.map(s => s.other)))}</b> there, after learning from the same examples. “Right by luck” means it often fails in that place. The gold band marks ${id === 'time' ? 'what the ANN can see' : 'where the pattern was in training'}.`; el.querySelector('.plot').setAttribute('aria-label', sum.textContent);
    };
    const update = () => {
      const q = T.ask(st.kind, st.at); place.value = toU(st.at); place.style.setProperty('--p', `${(toU(st.at) / size) * 100}%`); place.nextElementSibling.textContent = k.at(st.at); id === 'text' ? board.say(words(st.kind, st.at, FILL[0]), st.at, q.y === 0) : board.show(q.x);
      [...el.querySelectorAll('.duel>div')].forEach((d, i) => { const p = i ? q.other : q.ann, top = p.indexOf(Math.max(...p)), s = d.querySelector('p span'), luck = T.scores?.find(v => v.at === st.at)[i ? 'other' : 'ann'] < 0.75; s.textContent = T.scores ? (top !== q.y ? 'Wrong' : luck ? 'Right by luck' : 'Right') : 'Learning'; s.className = T.scores ? (top !== q.y ? 'bad' : luck ? '' : 'good') : ''; [...d.querySelectorAll('.odds')].forEach((o, j) => { o.querySelector('b').style.width = pct(p[j]); o.lastChild.textContent = pct(p[j]); o.classList.toggle('true', j === q.y); }); }); chart();
    };
    const to = a => { a = Math.max(t.min, Math.min(t.max, Math.round(a))); if (a !== st.at) { snd('tick', 1, (a - t.min) / size); st.at = a; update(); wake(); } }; let grab; board.onGrab = () => (grab = st.at); board.onDrag = d => to(grab + (k.flip ? -d : d));
    el.oninput = () => to(toAt(+place.value)); el.onclick = e => { const b = e.target.closest('button'); if (!b) return; if (b.dataset.id && b.dataset.id !== id) { st.id = b.dataset.id; st.kind = 0; st.remount(); el.querySelector(`[data-id=${st.id}]`).focus(); } else if (b.dataset.kind) { st.kind = +b.dataset.kind; for (const q of el.querySelectorAll('[data-kind]')) q.setAttribute('aria-pressed', q === b); update(); } else if ('listen' in b.dataset) listen(st.kind, st.at, play); };
    update(); if (matchMedia('(prefers-reduced-motion: reduce)').matches) board.settle();
    return {
      draw: () => { board.render(); chart(); },
      frame(dt) {
        if (!T.scores) { const end = performance.now() + 9; while (!T.done && performance.now() < end) T.learn(2); if (T.done) T.scores = T.score(); update(); }
        if (play.t >= 0) { play.t += dt; const i = Math.floor((play.t - 0.05) / TICK); while (play.i < Math.min(i, TICKS)) if (++play.i >= st.at && play.i < st.at + BEEP) board.pluck(play.i); if (i > TICKS) play.t = -1; }
        board.tick(Math.min(0.05, Math.max(0.001, dt))); board.render(); return true;
      },
    };
  },
};
