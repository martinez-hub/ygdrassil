/* Turns the network's shape into a tree in space: where each neuron sits, the
   path of each strand of light, a leaf for every data point, and the dead wood
   that carries them. Units are arbitrary; y is up and the ground is near 0. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./net.js'));
  else root.Tree = factory(root.Net);
})(typeof self !== 'undefined' ? self : this, function (Net) {
  'use strict';

  const GROUND = -30, FIELD = 620;                     // level of the ground, half-size of the landscape
  const TRUNK = [                                      // one row per layer: height, radius, lean
    { y: 44, r: 170, x: 0, z: 0 }, { y: 118, r: 138, x: 8, z: 4 }, { y: 190, r: 113, x: 12, z: 0 },
    { y: 262, r: 97, x: 8, z: -8 }, { y: 336, r: 91, x: 0, z: -8 }, { y: 410, r: 97, x: -6, z: 0 },
    { y: 484, r: 112, x: -4, z: 6 }, { y: 590, r: 84, x: 0, z: 0 },
  ];
  const CORDS = 7;                                     // strands between two layers gather into cords
  const EDGE_STRANDS = 4, LIMB_STRANDS = 20, ROOTLETS = 8, ROOT_STRANDS = 8, FEED_STRANDS = 7;
  const FLOATS = 20;                                   // per strand; see the attribute list in render.js

  const mix = (a, b, t) => a + (b - a) * t, TURN = Math.PI * 2;
  const mix3 = (a, b, t) => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];
  const wrap = a => a - TURN * Math.round(a / TURN);   // to −π..π
  const unit = v => { const d = Math.hypot(...v) || 1; return v.map(c => c / d); };
  // p: twelve numbers, four Bézier points.
  const point = (p, t) => {
    const u = 1 - t, a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
    return [0, 1, 2].map(k => a * p[k] + b * p[k + 3] + c * p[k + 6] + d * p[k + 9]);
  };
  // The trunk at any height.
  const trunk = y => {
    let l = 0;
    while (l < TRUNK.length - 2 && y > TRUNK[l + 1].y) l++;
    const a = TRUNK[l], b = TRUNK[l + 1], t = (y - a.y) / (b.y - a.y);
    return { r: mix(a.r, b.r, t), x: mix(a.x, b.x, t), z: mix(a.z, b.z, t) };
  };
  const around = (angle, radius, y) => { const t = trunk(y); return [t.x + radius * t.r * Math.sin(angle), y, t.z + radius * t.r * Math.cos(angle)]; };

  const pack = (into, p, slot, seed, o) => into.push(
    p[0], p[1], p[2], slot, p[3], p[4], p[5], seed, p[6], p[7], p[8], o.spread, p[9], p[10], p[11], o.width,
    o.phase[0], o.phase[1], o.over || 0, o.taper || 0);

  // labels: the class of every data point, so that each can have its leaf.
  function build(sizes, seed, labels) {
    const rand = Net.rng(seed), spread = s => (rand() - 0.5) * 2 * s, last = sizes.length - 1;
    const near = (p, s) => [p[0] + spread(s), p[1] + spread(s), p[2] + spread(s)];

    // Neurons stand around the trunk like staves of a barrel, turned a little per layer.
    const angles = sizes.map((n, l) => Array.from({ length: n }, (_, i) => TURN * (i + 0.5 * rand()) / n + l * 0.6));
    const nodes = sizes.map((n, l) => {
      if (l === 0) return [[-178, 34, 74], [186, 30, -18]];
      if (l === last) return [[68, 612, -10], [-72, 584, 14]]; // class A right, class B left
      return angles[l].map(a => around(a, mix(0.9, 1.1, rand()), TRUNK[l].y + spread(27)));
    });

    const strands = [], edges = [], phaseOf = l => 0.12 + 0.5 * l / last;
    const strand = (p, slot, o) => pack(strands, p, slot, rand(), o);
    for (let l = 0; l < last; l++) {
      const cords = Array.from({ length: CORDS }, (_, k) => TURN * (k + 0.5 * rand()) / CORDS);
      for (let j = 0; j < sizes[l + 1]; j++) for (let i = 0; i < sizes[l]; i++) {
        const a = nodes[l][i], b = nodes[l + 1][j], rise = b[1] - a[1];
        const from = Math.atan2(a[0], a[2]), by = wrap(Math.atan2(b[0], b[2]) - from);
        const gather = angle => {
          const c = cords.reduce((m, c) => Math.abs(wrap(c - angle)) < Math.abs(wrap(m - angle)) ? c : m);
          return angle + wrap(c - angle) * 0.55;
        };
        // Neighbours are joined around the bark, opposites straight through the heartwood.
        let far = Math.abs(by) < 1.9 ? 1 / Math.cos(by * 0.3) : mix(0.75, 0.15, (Math.abs(by) - 1.9) / 1.25);
        if (rand() < 0.12) far += mix(0.35, 1.15, rand());      // some fibres leave the bark and come back
        const handle = () => mix(-0.25, 1.15, rand());
        const c1 = around(gather(from + by * 0.33), far, a[1] + rise * handle());
        const c2 = around(gather(from + by * 0.67), far, b[1] - rise * handle());
        const p = [...a, ...mix3(a, c1, 0.85), ...mix3(b, c2, 0.85), ...b];
        const slot = edges.length, over = rand() < 0.14 ? mix(0.4, 1.2, rand()) : 0;
        edges.push({ l, i, j, p });
        for (let s = 0; s < EDGE_STRANDS; s++) {
          strand(p, slot, { spread: 5.5, width: 1.15, phase: [phaseOf(l), phaseOf(l + 1)], over: s < 2 ? over : 0 });
        }
      }
    }

    // Each output opens into one limb per neuron of the last hidden layer,
    // filling its own half of the sky.
    const limbs = [], twigs = [[], []], count = sizes[last - 1];
    for (let c = 0; c < 2; c++) for (let j = 0; j < count; j++) {
      const o = nodes[last][c], side = c ? -1 : 1;
      const u = (j + 0.5) / count, lift = mix(0.02, 1.32, u ** 1.15) + spread(0.07);
      const swing = ((j * 0.618034 + 0.13) % 1 - 0.5) * mix(2.7, 4.6, u);
      const aim = [side * Math.cos(lift) * Math.cos(swing), Math.sin(lift), Math.cos(lift) * Math.sin(swing)];
      const long = mix(430, 235, u) * mix(0.82, 1.1, rand());
      const steep = unit(mix3(aim, [0, 1, 0], 0.72)), flat = unit([aim[0], aim[1] - 0.34 * Math.cos(lift), aim[2]]);
      const at = (d, k) => [o[0] + d[0] * k, o[1] + d[1] * k, o[2] + d[2] * k];
      const tip = at(aim, long); tip[1] += 60 * Math.cos(lift);
      const p = [...o, ...at(steep, long * 0.36), ...near(at(flat, long * 0.7), 26), ...tip];
      const slot = edges.length + limbs.length;
      limbs.push({ c, j, p });
      for (let s = 0; s < LIMB_STRANDS; s++) {
        if (s < 8) {                                    // the limb, fraying towards its tip
          const q = [...o, ...near(p.slice(3, 6), 5), ...near(p.slice(6, 9), 18), ...near(tip, 46)];
          strand(q, slot, { spread: 6, width: 2, phase: [0.62, 1], taper: 1 });
          twigs[c].push({ p: q, from: 0.62 });
        } else {                                        // side shoots
          const t = mix(0.26, 0.86, rand()), start = point(p, t), ahead = unit(point(p, t + 0.03).map((v, k) => v - start[k]));
          const way = unit([ahead[0] + spread(0.75), ahead[1] + spread(0.6) + 0.14, ahead[2] + spread(0.75)]), far = long * mix(0.2, 0.44, rand());
          const end = start.map((v, k) => v + way[k] * far); end[1] += 22 * rand();
          const q = [...start, ...start.map((v, k) => v + ahead[k] * far * 0.36), ...near(mix3(start, end, 0.66), 13), ...end];
          strand(q, slot, { spread: 3, width: 1.35, phase: [mix(0.62, 1, t), 1], taper: 1 });
          twigs[c].push({ p: q, from: 0.25 }, { p: q, from: 0.25 });
        }
      }
    }

    // One leaf per data point, on the crown of its true class.
    const leaves = labels.map(c => {
      const twig = twigs[c][Math.floor(rand() * twigs[c].length)];
      return near(point(twig.p, mix(twig.from, 1, Math.sqrt(rand()))), 7);
    });

    // Roots, spreading over the ground from the two inputs.
    const roots = [];
    for (let i = 0; i < 2; i++) {
      const o = nodes[0][i], slot = edges.length + limbs.length + i, out = Math.atan2(o[0], o[2]);
      roots.push({ i });
      for (let r = 0; r < ROOTLETS; r++) {
        const angle = out + mix(-1.75, 1.75, r / (ROOTLETS - 1)) + spread(0.12), long = mix(95, 235, rand());
        const reach = (k, y) => [o[0] + Math.sin(angle) * long * k, y, o[2] + Math.cos(angle) * long * k];
        const bend = near(reach(0.62, GROUND + 26), 24), end = reach(1, GROUND + 4);
        for (let s = 0; s < ROOT_STRANDS; s++) {
          const tip = [end[0] + spread(26), end[1], end[2] + spread(26)];
          strand([...o, ...near(reach(0.26, 44), 7), ...near(bend, 9), ...tip], slot, { spread: 4, width: 1.7, phase: [0.12, 0.02], taper: 1 });
        }
      }
    }

    return {
      nodes, edges, limbs, roots, leaves, slots: edges.length + limbs.length + roots.length,
      strands: new Float32Array(strands), count: strands.length / FLOATS,
      labels: TRUNK.map((t, l) => ({ text: l === 0 ? 'Input' : l === last ? 'Output' : `Hidden ${l}`, at: [t.x, t.y, t.z], r: l ? t.r : 205 })),
      crowns: [[330, 905, 0], [-340, 885, 0]],
    };
  }

  // Threads from the observed point on the ground to the two inputs.
  function feed(tree, spot) {
    const rand = Net.rng(3), out = [];
    tree.roots.forEach(({ i }) => {
      const o = tree.nodes[0][i], slot = tree.edges.length + tree.limbs.length + i;
      for (let s = 0; s < FEED_STRANDS; s++) {
        const lift = 60 + 50 * rand(), a = mix3(spot, o, 0.3), b = mix3(spot, o, 0.72);
        pack(out, [...spot, a[0], a[1] + lift, a[2], b[0], b[1] + lift * 0.8, b[2], ...o], slot, rand(), { spread: 7, width: 1.5, phase: [0, 0.12] });
      }
    });
    return new Float32Array(out);
  }

  // The dead wood: ribs that rise out of the ground, twist round the trunk and
  // open into boughs. Returns one mesh of tapered tubes: position, normal and
  // radius for each vertex.
  function wood(seed) {
    const rand = Net.rng(seed), spread = s => (rand() - 0.5) * 2 * s, SIDES = 7;
    const vertex = [], index = [];
    const tube = path => {                              // path: points with a width
      let across = unit([1, 0.2, 0.3]);
      path.forEach(({ p, w }, n) => {
        const a = path[Math.max(0, n - 1)].p, b = path[Math.min(path.length - 1, n + 1)].p, d = unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
        const k = across[0] * d[0] + across[1] * d[1] + across[2] * d[2];
        across = unit(across.map((v, i) => v - d[i] * k));
        const other = [d[1] * across[2] - d[2] * across[1], d[2] * across[0] - d[0] * across[2], d[0] * across[1] - d[1] * across[0]];
        for (let s = 0; s < SIDES; s++) {
          const t = TURN * s / SIDES, m = across.map((v, i) => v * Math.cos(t) + other[i] * Math.sin(t)), r = w * mix(0.8, 1.2, rand());
          if (n > 0) {
            const base = vertex.length / 7, next = s === SIDES - 1 ? base - SIDES + 1 : base + 1;
            index.push(base - SIDES, next - SIDES, base, base, next - SIDES, next);
          }
          vertex.push(p[0] + m[0] * r, p[1] + m[1] * r, p[2] + m[2] * r, ...m, r);
        }
      });
    };
    const bough = (p, d, width, length, depth, path = [], aim = null) => {
      const step = 17, steps = Math.max(4, Math.round(length / step));
      let lean = [0, 0, 0];
      for (let s = 0; s <= steps; s++) {
        const w = mix(width, width * 0.14, s / steps);
        path.push({ p, w });
        if (depth < 3 && s > 1 && s < steps - 1 && rand() < (depth ? 0.26 : 0.34)) {
          bough(p, unit([d[0] + spread(0.95), d[1] + spread(0.7), d[2] + spread(0.95)]), w * 0.7, length * mix(0.28, 0.6, rand()), depth + 1);
        }
        lean = lean.map(v => v * 0.45 + spread(aim ? 0.2 : 0.3));
        if (aim) d = mix3(d, aim, 0.16);                // the trunk bends into its bough, without an elbow
        d = unit([d[0] + lean[0], d[1] + lean[1] + (d[1] < 0.1 ? 0.05 : 0), d[2] + lean[2]]);
        p = p.map((v, k) => v + d[k] * step);
      }
      tube(path);
    };
    const RIBS = 7;
    for (let k = 0; k < RIBS; k++) {
      const start = TURN * (k + 0.35 * rand()) / RIBS, twist = mix(0.75, 1.25, rand()), size = mix(7, 11, rand()), path = [];
      // A root: from deep in the ground, over the surface and up into the rib.
      const root = (turn, long, thick, into) => {
        const foot = around(start + 0.03, 0.96, 30), way = start + turn, steps = 13, phase = rand() * 6;
        for (let s = 0; s < steps; s++) {
          const t = 1 - s / steps, side = 15 * Math.sin(t * 7 + phase) * t, far = long * t;
          const y = mix(30, GROUND + 14, 1 - (1 - t) ** 2.6) - 78 * Math.max(0, t - 0.55) ** 1.5 + 5 * Math.sin(t * 11 + phase);
          into.push({ p: [foot[0] + Math.sin(way) * far + Math.cos(way) * side, y, foot[2] + Math.cos(way) * far - Math.sin(way) * side], w: thick * mix(1.25, 0.22, t) });
        }
        return foot;
      };
      root(spread(0.35), mix(190, 290, rand()), size, path);
      for (const turn of [-0.75, 0.8]) {
        const side = []; side.push({ p: root(turn + spread(0.25), mix(110, 210, rand()), size * 0.72, side), w: size * 0.9 }); tube(side);
      }
      for (let y = 30; y <= 520; y += 20) {
        const u = (y - 30) / 490;
        path.push({ p: around(start + twist * u + 0.09 * Math.sin(y * 0.031 + k * 2), mix(0.96, 0.84, Math.min(1, u * 5)), y), w: size * mix(1.25, 0.85, u) });
      }
      const n = path.length, top = path[n - 1].p, d = unit(top.map((v, i) => v - path[n - 2].p[i])), angle = start + twist;
      const aim = unit([Math.sin(angle) * 0.85, mix(0.3, 0.9, rand()), Math.cos(angle) * 0.85]);
      bough(top, d, size * 0.85, mix(320, 450, rand()), 0, path, aim);
    }
    return { vertex: new Float32Array(vertex), index: new Uint32Array(index) };
  }

  return { build, feed, wood, point, GROUND, FIELD, FLOATS };
});
