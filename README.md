# Deep learning lab

See inside real neural networks in 3D. Change something and watch what happens.

**Open it:** https://ai-santhosh.github.io/deep-learning-lab/

| Page | What you can do |
| --- | --- |
| Perceptron | Teach one neuron AND, OR and XOR |
| ANN | Build a network step by step, then learn about activations, losses, optimizers and limits |
| CNN | Slide filters over a digit, or draw your own |
| RNN, LSTM, GRU | Open the memory cell, force its gates, and see what it forgets |
| Transformer | Walk through a small GPT with every weight in view, trace any number back to its sum, and let it write |

Every network is real. They run and train in your browser, with no server. Sound can be turned off at the top right.

## Run it on your computer

```bash
npm install
npm run dev
```

`npm test` checks the maths, including every gradient. `npm run build` makes one HTML file in `dist`.

## How it is made

- `src/engine` holds the networks, written from scratch in JavaScript.
- `src/models` holds the trained weights. Make them again with `node scripts/train.mjs cnn` (or `rnn`, `lstm`, `gru`, `former`).
- `scripts/claims.mjs` measures the numbers that the pages mention.
- `src/deep` draws the CNN, RNN, LSTM, GRU and Transformer pages with three.js.

The HCL GUVI logo belongs to its owner.

The Transformer page was inspired by [LLM Visualization](https://bbycroft.net/llm) and [Transformer Explainer](https://poloclub.github.io/transformer-explainer/). All code and visuals here are our own.
