// What each activation does, whether it suits the job, and why. Numbers come from scripts/measure.mjs.
import { taskOf } from './engine/sim.js';
const CURVED = { xor: 1, rings: 1, moons: 1, hills: 1 };
// Is this activation right for this layer and this data? Returns [good | ok | bad, short verdict, reason].
export function judge(sim, out) {
  const t = taskOf(sim.data), deep = sim.sizes.length - 2;
  if (!out) {
    if (!deep) return ['ok', 'Nothing to activate', 'Add a hidden layer first.'];
    return {
      relu: ['good', 'Good choice', 'Negative sums become 0, positive sums pass unchanged. Its slope of 1 keeps the error strong.'],
      leaky: ['good', 'Good choice', 'Like ReLU, but negative sums keep a small slope of 0.1, so no neuron can get stuck.'],
      tanh: ['good', 'Good choice', 'It squeezes sums to between −1 and 1. It suits small networks like this one.'],
      sigmoid: deep > 2 ? ['bad', 'Wrong choice here', `Its slope is never more than 0.25, so the error fades at each of your ${deep} hidden layers.`] : ['ok', 'Works, but only because this network is shallow', 'Its slope is never more than 0.25. Add a few more layers and learning stalls.'],
      softmax: deep > 2 ? ['bad', 'Wrong choice here', `Neurons must share a total of 1, so the error fades at each of your ${deep} hidden layers.`] : ['ok', 'Risky', 'Neurons must share a total of 1, so one can only rise if another falls. Hidden neurons should work independently.'],
      linear: CURVED[sim.data] ? ['bad', 'Wrong choice here', 'With no curve, all your layers act like one and can only split this data with a straight line.'] : ['ok', 'Works only on this data', 'Straight lines are enough here. Try it on Rings and it fails.'],
    }[sim.act];
  }
  if (t === 'yesno') return { sigmoid: ['good', 'Right choice', 'It turns the sum into the chance of yes, from 0 to 1.'], relu: ['bad', 'Wrong choice', 'For negative sums it answers 0 with a slope of 0, so the output can stop learning.'], tanh: ['ok', 'Learns, but not ideal', 'The answer runs from −1 to 1, so it is not a chance.'], leaky: ['ok', 'Learns, but not ideal', 'The answer has no upper limit, so it is not a chance.'], linear: ['ok', 'Learns, but not ideal', 'The answer can be any number, so it is not a chance.'] }[sim.outAct];
  if (t === 'classes') return { softmax: ['good', 'Right choice', 'The three chances add up to 1, so the network picks one group.'], sigmoid: ['ok', 'Right for a different question', 'Each group gets its own chance. Use it when several answers can be true at once.'], relu: ['bad', 'Wrong choice', 'An output with a negative sum has a slope of 0, so a whole group can be lost.'], tanh: ['ok', 'Learns, but not ideal', 'The three outputs are scores, not chances.'], leaky: ['ok', 'Learns, but not ideal', 'The three outputs are scores, not chances.'], linear: ['ok', 'Learns, but not ideal', 'The three outputs are scores, not chances.'] }[sim.outAct];
  return { linear: ['good', 'Right choice', 'With no squashing it can answer with any number.'], sigmoid: ['bad', 'Wrong choice', 'It only reaches from 0 to 1, and half of these answers are negative.'], relu: ['bad', 'Wrong choice', 'It never goes below 0, and half of these answers are negative.'], tanh: ['ok', 'Works only for small numbers', 'It reaches from −1 to 1, which covers this data. It could never answer 5.'], leaky: ['ok', 'Works poorly', 'Negative answers are possible, but they are squeezed to a tenth.'] }[sim.outAct];
}
const bars = (title, rows) => `<figure><figcaption>${title}</figcaption>${rows.map(([n, v, t]) => `<div class="bar"><span>${n}</span><i><b style="width:${v}%"></b></i><span>${t}</span></div>`).join('')}</figure>`;
export const WHY = {
  hidden: [
    ['Why use Leaky ReLU instead of ReLU?', `<p>ReLU turns every negative sum into 0, and its slope there is also 0. If a neuron’s sum is negative for every example, no error gets through and it never learns again. It is stuck. Leaky ReLU keeps a slope of 0.1 there, so the neuron can recover.</p>${bars('Neurons stuck at 0 after training with a high learning rate', [['ReLU', 36, '36%'], ['Leaky ReLU', 0, '0%']])}<p>ReLU is still the usual first choice. Switch to Leaky ReLU when many neurons get stuck.</p>`],
    ['Why not sigmoid in hidden layers?', `<p>On the way back, the error is multiplied by the slope at every layer. Sigmoid’s slope is never more than 0.25, so after a few layers almost nothing is left and the first layers stop learning. This is called the vanishing gradient.</p>${bars('Error signal in the first layer, compared with the last, across 5 hidden layers', [['tanh', 31, '31%'], ['ReLU', 20, '20%'], ['Leaky ReLU', 14, '14%'], ['Sigmoid', 0.3, '0.01%']])}<p>With one hidden layer it still works. Switch between 1 and 5 layers above to see it break.</p>`],
    ['Why not softmax in hidden layers?', `<p>Softmax makes a layer share a total of 1, so one neuron can only rise if the others fall. Hidden neurons should each find their own pattern, and several may need to be strong at once.</p>${bars('Error signal in the first layer, compared with the last, across 5 hidden layers', [['ReLU', 20, '20%'], ['Softmax', 0.4, '0.02%']])}<p>Sharing is what you want at the output, where exactly one group is correct.</p>`],
    ['What happens with no activation (Linear)?', '<p>A straight line of a straight line is still a straight line. However many layers you add, the network acts like a single layer. That is why XOR and Rings stay at about 50%, the same as guessing.</p>'],
  ],
  out: [
    ['What happens if I use the wrong one?', '<p>The network cannot reach the right answers, however long it trains. Hills needs numbers from −0.85 to 0.85. Sigmoid stops at 0 and ReLU never goes below 0, so every negative answer is wrong.</p><p>A ReLU output can also get stuck at 0, because its slope is 0 for negative sums.</p>'],
    ['Why are sigmoid and softmax fine here, but not in hidden layers?', '<p>There is only one output layer, so the error passes through their small slope once, not again and again. And when they are paired with cross-entropy, that slope cancels out. The error is simply the answer minus the target, so it stays strong.</p>'],
    ['Why softmax and not sigmoid for groups?', '<p>Softmax makes the chances add up to 1, so raising one group lowers the others. That fits when exactly one is correct. Sigmoid can learn it too, but it may say 90% for two groups at once.</p>'],
  ],
};
