// The two pages. The perceptron is one neuron to play with. The ANN is a playground built one step at a time.
import { Sim, taskOf } from './engine/sim.js';
import { GATES, gateInput } from './engine/net.js';
const O = Sim.OPTIONS, only = (o, ...k) => Object.fromEntries(k.map(x => [x, o[x]]));
const pick = (label, key, opts = O[key]) => ({ type: 'pick', label, opts, get: a => String(key === 'loss' ? a.sim.loss_ : a.sim[key]), set: (a, v) => a.sim.set(key, v) });
const range = (label, key, min, max, step, fmt) => ({ type: 'range', label, min, max, step, fmt, get: a => a.sim[key], set: (a, v) => a.sim.set(key, v) });
const pct = v => `${Math.round(v * 100)}%`;
const LR = { type: 'pick', label: 'Learning rate', opts: Object.fromEntries(Sim.RATES.map(r => [r, r])), get: a => String(a.sim.lr), set: (a, v) => a.sim.setLr(+v) };
const OUTPUT = { yesno: 'A yes or no needs one output. Sigmoid turns its sum into the chance of yes.', classes: 'Three groups need three outputs. Softmax makes their chances add up to 100%.', number: 'A number needs one output with nothing squashing it, so any value is possible.' };

const GATE = { and: 'AND', or: 'OR', xorgate: 'XOR' };
const solved = s => [0, 1, 2, 3].every(k => +(s.net.forward(s.input([gateInput(k >> 1), gateInput(k & 1)])).A.at(-1)[0] > 0.5) === GATES[s.data](k >> 1, k & 1));

export const PAGES = {
  perceptron: {
    title: 'Perceptron', lead: 'One neuron with two parts inside: a linear function, then an activation function.',
    cfg: { hidden: [], data: 'and', opt: 'sgd', lr: 1, speed: 1 }, controls: [{ type: 'seg', label: 'What should it learn?', opts: GATE, get: a => a.sim.data, set: (a, v) => { a.sim.setProbe(); a.sim.set('data', v); } }, { type: 'truth', names: GATE }, { type: 'flag', label: 'Look inside the neuron', get: a => !!a.sim.selected, set: (a, v) => (v ? a.sim.select(1, 0) : a.sim.select()) }],
    inside: 'Click either half to close it. Drag a bead to change its weight.\n\nThe linear function multiplies each input by its weight, adds them up and adds the bias.\n\nThe activation function, here sigmoid, turns that sum into an answer between 0 and 1.',
    hint: a => (!a.sim.step ? 'Press play. The neuron starts with random weights, so it has not learned anything yet.' : a.sim.data !== 'xorgate' && solved(a.sim) ? `Solved. One straight line is enough for ${GATE[a.sim.data]}, so a perceptron can always learn it.` : a.sim.data === 'xorgate' ? 'One neuron draws one straight line, so it can never get all four rows of XOR right. An ANN can.' : 'Click a pearl to look inside. Pull one to feel the wires.'),
  },
  ann: {
    title: 'Build a neural network', cfg: { hidden: [4], data: 'xor', speed: 2, epochs: 100 }, edit: true,
    steps: [
      { name: 'Inputs', text: () => 'Pick some data. Every number you feed in gets its own pearl.', next: 'Add a hidden layer', show: () => 1, controls: [pick('Data', 'data'), { type: 'inputs', label: 'Inputs' }] },
      { name: 'Hidden layers', text: () => 'These neurons find the patterns. Use + and − above a layer to resize it.', next: 'Add the output', show: a => a.sim.sizes.length - 1, controls: [{ type: 'depth', label: 'Layers' }, pick('Hidden activation', 'act'), { type: 'react' }] },
      { name: 'Output', text: a => OUTPUT[taskOf(a.sim.data)], next: 'Train it', controls: [{ ...pick('Output activation', 'outAct'), opts: a => Object.fromEntries(a.sim.outActs.map((k, i) => [k, O.outAct[k]])) }, { type: 'react', out: true }, { ...pick('Loss', 'loss'), opts: a => only(O.loss, ...a.sim.losses) }] },
      { name: 'Train', text: () => 'Press play. Signals run forward, the error runs back, and every weight moves a little.', next: 'Make it stronger', run: true, controls: [pick('Optimizer', 'opt'), LR, pick('Batch size', 'batch'), pick('Epochs', 'epochs'), { type: 'flag', label: 'Show what neurons see', get: a => a.stage.paint, set: (a, v) => { a.stage.paint = v; } }] },
      { name: 'Make it stronger', text: () => 'Add noise, train, and watch the loss on new data. These three keep it from memorizing.', next: 'See where an ANN fails', lesson: 'limit', run: true, unseen: true, controls: [range('Noise in the data', 'noise', 0, 0.3, 0.05, v => v.toFixed(2)), range('Dropout', 'drop', 0, 0.8, 0.1, pct), { type: 'flag', label: 'Batch normalization', get: a => a.sim.bn, set: (a, v) => a.sim.set('bn', v) }, { ...pick('Penalty', 'reg'), type: 'seg' }] },
    ],
  },
};
