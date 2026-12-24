/* The network itself: data, forward pass, backpropagation, Adam, checkpoints.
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

  // Two interleaved half circles. Class A is the upper moon, class B the lower.
  function moons(seed, noise = 0.08, count = 720, trainShare = 0.8) {
    const rand = rng(seed);
    const x = new Float64Array(count * 2), y = new Uint8Array(count);
    const train = new Uint8Array(count);
    for (let i = 0; i < count; i++) {
      const c = i % 2, a = Math.PI * rand();
      x[i * 2] = (c ? 1 - Math.cos(a) : Math.cos(a)) - 0.5 + noise * gaussian(rand);
      x[i * 2 + 1] = (c ? 0.5 - Math.sin(a) : Math.sin(a)) - 0.25 + noise * gaussian(rand);
      y[i] = c;
      train[i] = rand() < trainShare ? 1 : 0;
    }
    return { x, y, train, count, noise, seed };
  }

  class Network {
    constructor(seed = 1, sizes = SIZES) {
      this.sizes = sizes.slice();
      this.seed = seed;
      this.step = 0;
      const rand = rng(seed);
      const gaps = sizes.length - 1;
      const per = make => Array.from({ length: gaps }, (_, l) => make(l));
      const forW = l => new Float64Array(sizes[l] * sizes[l + 1]);
      const forB = l => new Float64Array(sizes[l + 1]);
      // w[l][j * inputs + i] joins neuron i of layer l to neuron j of layer l + 1.
      this.w = per(l => forW(l).map(() => gaussian(rand) * Math.sqrt(2 / (sizes[l] + sizes[l + 1]))));
      this.b = per(forB);
      this.mw = per(forW); this.vw = per(forW);
      this.mb = per(forB); this.vb = per(forB);
      // Last gradient and last change, kept so that the tree can show them.
      this.gw = per(forW); this.gb = per(forB);
      this.dw = per(forW); this.db = per(forB);
      this.a = sizes.map(n => new Float64Array(n));
      this.z = sizes.map(n => new Float64Array(n));
      this.delta = sizes.map(n => new Float64Array(n));
    }

    get neurons() { return this.sizes.reduce((s, n) => s + n, 0); }
    get connections() { return this.w.reduce((s, w) => s + w.length, 0); }
    get parameters() { return this.connections + this.b.reduce((s, b) => s + b.length, 0); }

    // Fills a and z for one input and returns P(B).
    forward(x1, x2) {
      const { sizes, a, z, w, b } = this, last = sizes.length - 1;
      a[0][0] = z[0][0] = x1; a[0][1] = z[0][1] = x2;
      for (let l = 0; l < last; l++) {
        const n = sizes[l], from = a[l], W = w[l], B = b[l], Z = z[l + 1], to = a[l + 1];
        for (let j = 0, k = 0; j < Z.length; j++) {
          let s = B[j];
          for (let i = 0; i < n; i++, k++) s += W[k] * from[i];
          Z[j] = s;
          to[j] = l + 1 < last ? Math.tanh(s) : s;
        }
      }
      const out = z[last], top = Math.max(out[0], out[1]);
      const e0 = Math.exp(out[0] - top), e1 = Math.exp(out[1] - top);
      a[last][0] = e0 / (e0 + e1); a[last][1] = e1 / (e0 + e1);
      return a[last][1];
    }

    // Fills delta = dCE/dz for the input last given to forward().
    backward(label) {
      const { sizes, a, w, delta } = this, last = sizes.length - 1;
      delta[last][0] = a[last][0] - (label === 0 ? 1 : 0);
      delta[last][1] = a[last][1] - (label === 1 ? 1 : 0);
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

    // Cross-entropy from the logits, so a confident answer never gives log(0).
    crossEntropy(label) {
      const out = this.z[this.sizes.length - 1], margin = out[label] - out[1 - label];
      return margin > 0 ? Math.log1p(Math.exp(-margin)) : -margin + Math.log1p(Math.exp(margin));
    }

    // Mean loss and gradient over the training points; leaves them in gw and gb.
    gradient(data) {
      const { gw, gb, a, delta, sizes } = this;
      for (const g of gw) g.fill(0);
      for (const g of gb) g.fill(0);
      let loss = 0, n = 0;
      for (let p = 0; p < data.count; p++) {
        if (!data.train[p]) continue;
        this.forward(data.x[p * 2], data.x[p * 2 + 1]);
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

    // Loss on each split, plus which points are on the wrong side.
    evaluate(data) {
      const p = new Float64Array(data.count), wrong = new Uint8Array(data.count);
      let loss = 0, vloss = 0, n = 0, errors = 0;
      for (let i = 0; i < data.count; i++) {
        p[i] = this.forward(data.x[i * 2], data.x[i * 2 + 1]);
        const ce = this.crossEntropy(data.y[i]);
        if (data.train[i]) { loss += ce; n++; } else vloss += ce;
        if ((p[i] > 0.5 ? 1 : 0) !== data.y[i]) { wrong[i] = 1; errors++; }
      }
      return { p, wrong, errors, loss: loss / n, validation: vloss / (data.count - n) };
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
      if (JSON.stringify(c.sizes) !== JSON.stringify(SIZES)) throw new Error('This checkpoint is for a tree of another shape.');
      const net = new Network(c.seed, c.sizes);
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

  return { SIZES, CLASSES, Network, moons, rng, gaussian };
});
