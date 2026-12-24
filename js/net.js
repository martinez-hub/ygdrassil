/* The networks: data, forward pass, backpropagation, Adam, checkpoints.
   No DOM in here, so Node can load it for the tests. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Net = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const SIZES = [2, 16, 15, 14, 14, 13, 12, 2];
  const CLASSES = ['A', 'B'];
  const BETA1 = 0.9, BETA2 = 0.999, EPS = 1e-8;

  // Seeded generator (mulberry32), so a seed always gives the same tree.
  function rng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rand) {
    return Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  }

  // Points in the plane in two classes, by turns A and B. Moons: A is the upper
  // half circle, B the lower. Rings: A is inside. Spirals: one arm each.
  const SHAPES = {
    moons: (c, t) => { const a = Math.PI * t; return c ? [0.5 - Math.cos(a), 0.25 - Math.sin(a)] : [Math.cos(a) - 0.5, Math.sin(a) - 0.25]; },
    rings: (c, t) => { const a = 2 * Math.PI * t, r = c ? 1.25 : 0.5; return [r * Math.cos(a), r * Math.sin(a)]; },
    spirals: (c, t) => { const s = Math.sqrt(t), a = 6.6 * s + Math.PI * c, r = 0.12 + 1.25 * s; return [r * Math.cos(a), r * Math.sin(a)]; },
  };
  function dataset(kind, seed, noise = 0.08, count = 720, trainShare = 0.8) {
    if (!Object.hasOwn(SHAPES, kind)) throw new Error('There is no such data set.');
    const rand = rng(seed), x = new Float64Array(count * 2), y = new Uint8Array(count), train = new Uint8Array(count);
    for (let i = 0; i < count; i++) {
      const c = i % 2, [u, v] = SHAPES[kind](c, rand());
      x[i * 2] = u + noise * gaussian(rand);
      x[i * 2 + 1] = v + noise * gaussian(rand);
      y[i] = c;
      train[i] = rand() < trainShare ? 1 : 0;
    }
    return { kind, x, y, train, count, noise, seed };
  }
  const moons = (...args) => dataset('moons', ...args);

  // The error function, to about 1e-7 (Numerical Recipes); GELU needs it.
  function erf(x) {
    const t = 1 / (1 + 0.5 * Math.abs(x));
    const r = t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
      + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? 1 - r : r - 1;
  }
  const sigmoid = v => 1 / (1 + Math.exp(-v));
  // As PyTorch defines them, with its default settings.
  const ACTS = {
    relu: v => v > 0 ? v : 0, tanh: Math.tanh, sigmoid,
    gelu: v => 0.5 * v * (1 + erf(v / Math.SQRT2)), silu: v => v * sigmoid(v),
    leaky: v => v > 0 ? v : 0.01 * v, elu: v => v > 0 ? v : Math.expm1(v), linear: v => v,
  };

  // A plain fully connected network that can answer.
  // w[l][j * inputs + i] joins neuron i of layer l to neuron j of layer l + 1.
  class Network {
    constructor(sizes, w, b, act = 'tanh', out = 'softmax') {
      Object.assign(this, { sizes: sizes.slice(), w, b, act, out });
      this.a = sizes.map(n => new Float64Array(n));
      this.z = sizes.map(n => new Float64Array(n));
    }

    get neurons() { return this.sizes.reduce((s, n) => s + n, 0); }
    get connections() { return this.w.reduce((s, w) => s + w.length, 0); }
    get parameters() { return this.connections + this.b.reduce((s, b) => s + b.length, 0); }

    // Fills a and z for the input that starts at x[at].
    forward(x, at = 0) {
      const { sizes, a, z, w, b, out } = this, last = sizes.length - 1, act = ACTS[this.act];
      for (let i = 0; i < sizes[0]; i++) a[0][i] = z[0][i] = x[at + i];
      for (let l = 0; l < last; l++) {
        const n = sizes[l], from = a[l], W = w[l], B = b[l], Z = z[l + 1], to = a[l + 1];
        for (let j = 0, k = 0; j < Z.length; j++) {
          let s = B[j];
          for (let i = 0; i < n; i++, k++) s += W[k] * from[i];
          Z[j] = s;
          to[j] = l + 1 < last ? act(s) : s;
        }
      }
      const Z = z[last], A = a[last];
      if (out === 'sigmoid') for (let c = 0; c < Z.length; c++) A[c] = sigmoid(Z[c]);
      if (out === 'softmax') {
        let top = -Infinity, sum = 0;
        for (let c = 0; c < Z.length; c++) top = Math.max(top, Z[c]);
        for (let c = 0; c < Z.length; c++) sum += A[c] = Math.exp(Z[c] - top);
        for (let c = 0; c < Z.length; c++) A[c] /= sum;
      }
      return A;
    }

    // The strongest output for the input last given to forward().
    get answer() { const A = this.a[this.a.length - 1]; let c = 0; for (let k = 1; k < A.length; k++) if (A[k] > A[c]) c = k; return c; }

    // Log-odds of output c against the rest; for plain values, the value.
    odds(c) {
      const Z = this.z[this.z.length - 1];
      return this.out === 'softmax' ? -this.rest(c) : Z[c];
    }
    // log of the sum of exp(z - z[c]) over the other outputs, safe for large z.
    rest(c) {
      const Z = this.z[this.z.length - 1];
      let top = -Infinity, sum = 0;
      for (let k = 0; k < Z.length; k++) if (k !== c) top = Math.max(top, Z[k] - Z[c]);
      if (top === -Infinity) return top;
      for (let k = 0; k < Z.length; k++) if (k !== c) sum += Math.exp(Z[k] - Z[c] - top);
      return top + Math.log(sum);
    }
    // Cross-entropy from the logits, so a confident answer never gives log(0).
    crossEntropy(label) {
      const r = this.rest(label);
      return r > 0 ? r + Math.log1p(Math.exp(-r)) : Math.log1p(Math.exp(r));
    }

    // Loss on each split, the probability of each point's own class, and which
    // points are on the wrong side.
    evaluate(data) {
      const p = new Float64Array(data.count), wrong = new Uint8Array(data.count), last = this.sizes.length - 1;
      const soft = this.out === 'softmax', single = this.sizes[last] === 1;
      let loss = 0, vloss = 0, n = 0, errors = 0;
      for (let i = 0; i < data.count; i++) {
        const A = this.forward(data.x, i * this.sizes[0]), y = data.y[i];
        p[i] = single ? (y ? A[0] : 1 - A[0]) : A[y];
        const ce = soft ? this.crossEntropy(y) : 0;
        if (data.train[i]) { loss += ce; n++; } else vloss += ce;
        if ((single ? (A[0] > 0.5 ? 1 : 0) : this.answer) !== y) { wrong[i] = 1; errors++; }
      }
      return { p, wrong, errors, loss: loss / n, validation: vloss / (data.count - n) };
    }

  }

  // What can still be trained live, several times a second.
  function checkSizes(sizes) {
    const ok = Array.isArray(sizes) && sizes.every(n => Number.isInteger(n) && n > 0) && sizes[0] === 2 && sizes[sizes.length - 1] === 2;
    if (!ok || sizes.length < 3) throw new Error('A tree that trains needs 2 inputs, 2 outputs and at least one hidden layer.');
    if (sizes.length > 12) throw new Error('A tree that trains can have at most 10 hidden layers.');
    if (sizes.slice(1).reduce((s, n, l) => s + n * sizes[l], 0) > 4000) throw new Error('That is more than 4,000 connections, too many to train live.');
  }

  // One that learns: tanh inside, softmax over two classes, full-batch Adam.
  class Learner extends Network {
    constructor(seed = 1, sizes = SIZES) {
      const rand = rng(seed), per = make => Array.from({ length: sizes.length - 1 }, (_, l) => make(l));
      const forW = l => new Float64Array(sizes[l] * sizes[l + 1]), forB = l => new Float64Array(sizes[l + 1]);
      super(sizes, per(l => forW(l).map(() => gaussian(rand) * Math.sqrt(2 / (sizes[l] + sizes[l + 1])))), per(forB));
      this.seed = seed;
      this.step = 0;
      this.mw = per(forW); this.vw = per(forW);
      this.mb = per(forB); this.vb = per(forB);
      // Last gradient and last change, kept so that the tree can show them.
      this.gw = per(forW); this.gb = per(forB);
      this.dw = per(forW); this.db = per(forB);
      this.delta = sizes.map(n => new Float64Array(n));
    }

    // Fills delta = dCE/dz for the input last given to forward().
    backward(label) {
      const { sizes, a, w, delta } = this, last = sizes.length - 1;
      for (let c = 0; c < sizes[last]; c++) delta[last][c] = a[last][c] - (label === c ? 1 : 0);
      for (let l = last - 1; l >= 0; l--) {
        const n = sizes[l], W = w[l], next = delta[l + 1], D = delta[l], A = a[l];
        D.fill(0);
        for (let j = 0, k = 0; j < next.length; j++) {
          const d = next[j];
          for (let i = 0; i < n; i++, k++) D[i] += W[k] * d;
        }
        if (l > 0) for (let i = 0; i < n; i++) D[i] *= 1 - A[i] * A[i];
      }
    }

    // Mean loss and gradient over the training points; leaves them in gw and gb.
    gradient(data) {
      const { gw, gb, a, delta, sizes } = this;
      for (const g of gw) g.fill(0);
      for (const g of gb) g.fill(0);
      let loss = 0, n = 0;
      for (let p = 0; p < data.count; p++) {
        if (!data.train[p]) continue;
        this.forward(data.x, p * sizes[0]);
        loss += this.crossEntropy(data.y[p]);
        this.backward(data.y[p]);
        n++;
        for (let l = 0; l < gw.length; l++) {
          const G = gw[l], B = gb[l], from = a[l], D = delta[l + 1], m = sizes[l];
          for (let j = 0, k = 0; j < D.length; j++) {
            const d = D[j];
            B[j] += d;
            for (let i = 0; i < m; i++, k++) G[k] += d * from[i];
          }
        }
      }
      let norm = 0;
      for (const set of [gw, gb]) for (const g of set) for (let k = 0; k < g.length; k++) {
        g[k] /= n;
        norm += g[k] * g[k];
      }
      return { loss: loss / n, norm: Math.sqrt(norm) };
    }

    // One full-batch Adam update.
    update(data, rate) {
      const result = this.gradient(data);
      this.step++;
      const c1 = 1 - BETA1 ** this.step, c2 = 1 - BETA2 ** this.step;
      const apply = (P, G, M, V, D) => {
        for (let k = 0; k < P.length; k++) {
          M[k] = BETA1 * M[k] + (1 - BETA1) * G[k];
          V[k] = BETA2 * V[k] + (1 - BETA2) * G[k] * G[k];
          D[k] = -rate * (M[k] / c1) / (Math.sqrt(V[k] / c2) + EPS);
          P[k] += D[k];
        }
      };
      for (let l = 0; l < this.w.length; l++) {
        apply(this.w[l], this.gw[l], this.mw[l], this.vw[l], this.dw[l]);
        apply(this.b[l], this.gb[l], this.mb[l], this.vb[l], this.db[l]);
      }
      return result;
    }

    // Everything needed to grow the same tree again, and to go on training it
    // as if nothing had happened. JSON keeps every bit of a double.
    checkpoint() {
      const copy = set => set.map(v => Array.from(v));
      return {
        format: 'yggdrasil-checkpoint-1', sizes: this.sizes.slice(), seed: this.seed, step: this.step,
        w: copy(this.w), b: copy(this.b),
        adam: { mw: copy(this.mw), vw: copy(this.vw), mb: copy(this.mb), vb: copy(this.vb) },
        last: { gw: copy(this.gw), gb: copy(this.gb), dw: copy(this.dw), db: copy(this.db) },
      };
    }

    static restore(c) {
      if (!c || c.format !== 'yggdrasil-checkpoint-1') throw new Error('This is not a Yggdrasil checkpoint.');
      checkSizes(c.sizes);
      const net = new Learner(c.seed, c.sizes);
      const fill = (into, from) => into.forEach((v, l) => {
        if (!from || !from[l] || from[l].length !== v.length || !from[l].every(Number.isFinite)) {
          throw new Error('This checkpoint is damaged: some weights are missing.');
        }
        v.set(from[l]);
      });
      fill(net.w, c.w); fill(net.b, c.b);
      for (const k of ['mw', 'vw', 'mb', 'vb']) fill(net[k], c.adam && c.adam[k]);
      for (const k of ['gw', 'gb', 'dw', 'db']) fill(net[k], c.last && c.last[k]);
      net.step = c.step >>> 0;
      return net;
    }

    // What the blade does: the live network forgets everything.
    wipe() {
      for (const k of ['w', 'b', 'mw', 'vw', 'mb', 'vb', 'gw', 'gb', 'dw', 'db']) for (const v of this[k]) v.fill(0);
      this.step = 0;
    }
  }

  return { SIZES, CLASSES, ACTS, Network, Learner, checkSizes, dataset, moons, rng, gaussian };
});
