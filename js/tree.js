/* Turns the network's shape into a tree: where each neuron sits and the path
   each strand of light takes. Units are "world" units, about one pixel at 100%;
   y grows downwards, and (0, 0) is the middle of the trunk. */
(function () {
  'use strict';

  const TRUNK = [ // one row per layer: height, centre and half-width of the trunk
    { y: 318, x: 55, half: 150 }, { y: 250, x: 24, half: 132 }, { y: 182, x: 18, half: 112 },
    { y: 112, x: 10, half: 96 }, { y: 42, x: 6, half: 90 }, { y: -30, x: 2, half: 98 },
    { y: -102, x: -4, half: 112 }, { y: -190, x: -30, half: 66 },
  ];
  const BUNDLES = 4;        // strands between two layers gather into this many cords
  const EDGE_STRANDS = 4, LIMB_STRANDS = 18, ROOTLETS = 7, ROOT_STRANDS = 9;
  const FLOATS = 16;        // per strand; see the attribute list in render.js

  const mix = (a, b, t) => a + (b - a) * t;
  const point = (p, t) => {
    const u = 1 - t, a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
    return [a * p[0] + b * p[2] + c * p[4] + d * p[6], a * p[1] + b * p[3] + c * p[5] + d * p[7]];
  };

  function build(sizes, seed) {
    const rand = Net.rng(seed), spread = s => (rand() - 0.5) * 2 * s;
    const last = sizes.length - 1;

    // Neurons stand around the trunk like staves of a barrel, turned a little per layer.
    const nodes = sizes.map((n, l) => {
      const t = TRUNK[l];
      if (l === 0) return [{ x: -112, y: 314 }, { x: 224, y: 304 }];
      if (l === last) return [{ x: 34, y: -222 }, { x: -92, y: -178 }]; // class A right, class B left
      return Array.from({ length: n }, (_, i) => {
        const turn = 2 * Math.PI * (i + 0.6 * rand()) / n + l * 0.7;
        return { x: t.x + t.half * Math.cos(turn) * mix(0.62, 1, rand()), y: t.y + 10 * Math.sin(turn) + spread(29) };
      });
    });
    // Push neighbours apart so that each can be pointed at.
    const loose = nodes.slice(1, last).flat();
    for (let round = 0; round < 60; round++) {
      for (let a = 0; a < loose.length; a++) for (let b = a + 1; b < loose.length; b++) {
        const dx = loose[b].x - loose[a].x, dy = loose[b].y - loose[a].y, d = Math.hypot(dx, dy) || 1;
        if (d >= 24) continue;
        const push = (24 - d) / 4 / d;
        loose[a].x -= dx * push; loose[a].y -= dy * push;
        loose[b].x += dx * push; loose[b].y += dy * push;
      }
    }

    const strands = [];
    // p: four Bézier points; phase: how far up the tree it starts and ends (0 roots, 1 tips).
    const strand = (p, slot, o) => strands.push(
      ...p, slot, rand(), o.spread, o.width, o.phase[0], o.phase[1], o.over || 0, o.taper || 0);

    const edges = [], phaseOf = l => 0.12 + 0.5 * l / last;
    for (let l = 0; l < last; l++) {
      const from = TRUNK[l], to = TRUNK[l + 1];
      const cords = Array.from({ length: BUNDLES }, (_, k) => ({
        x: mix(from.x, to.x, 0.5) + mix(from.half, to.half, 0.5) * (mix(-0.9, 0.9, k / (BUNDLES - 1)) + spread(0.18)),
        y: mix(from.y, to.y, 0.5) + spread(12),
      }));
      for (let j = 0; j < sizes[l + 1]; j++) for (let i = 0; i < sizes[l]; i++) {
        const a = nodes[l][i], b = nodes[l + 1][j], dy = b.y - a.y;
        const near = x => cords.reduce((m, c) => Math.abs(c.x - x) < Math.abs(m.x - x) ? c : m);
        const c1 = near(mix(a.x, b.x, 0.3) + spread(40)), c2 = near(mix(a.x, b.x, 0.7) + spread(40));
        // Handles of very different lengths: the fibres weave instead of lying in rings.
        const p = [a.x, a.y,
          mix(a.x, c1.x, 0.62), a.y + dy * mix(-0.35, 1.25, rand()),
          mix(b.x, c2.x, 0.55), b.y - dy * mix(-0.35, 1.25, rand()), b.x, b.y];
        if (rand() < 0.12) { // some fibres leave the bark and come back
          const side = Math.sign(a.x + b.x - from.x - to.x) || 1, far = side * from.half * mix(0.4, 1.2, rand());
          p[2] += far; p[4] += far * 0.7; p[3] += 70 * rand(); p[5] -= 90 * rand();
        }
        const slot = edges.length, over = rand() < 0.2 ? mix(0.6, 1.6, rand()) : 0;
        edges.push({ l, i, j, p });
        for (let s = 0; s < EDGE_STRANDS; s++) {
          strand(p, slot, { spread: 6, width: 1.1, phase: [phaseOf(l), phaseOf(l + 1)], over: s < 2 ? over : 0 });
        }
      }
    }

    // Each output opens into one limb per neuron of the last hidden layer.
    const limbs = [], twigs = sizes[last - 1];
    for (let c = 0; c < 2; c++) for (let j = 0; j < twigs; j++) {
      const o = nodes[last][c], u = (j + 0.5 + spread(0.35)) / twigs;
      const angle = (c ? mix(184, 74, u) : mix(-4, 104, u)) * Math.PI / 180;
      const flat = Math.abs(Math.cos(angle)), long = mix(168, c ? 450 : 410, flat ** 1.2) * mix(0.72, 1.08, rand());
      const up = Math.PI / 2, dir = (a, d) => [o.x + d * Math.cos(a), o.y - d * Math.sin(a)];
      const c1 = dir(mix(angle, up, 0.78), long * 0.4), c2 = dir(mix(angle, up, -0.3) + spread(0.24), long * 0.66);
      const tip = dir(angle, long);
      tip[1] -= 58 * flat + spread(26);
      const p = [o.x, o.y, ...c1, ...c2, ...tip], slot = edges.length + limbs.length;
      limbs.push({ c, j, p });
      for (let s = 0; s < LIMB_STRANDS; s++) {
        if (s < 9) { // the limb, fraying towards its tip
          strand([p[0], p[1], p[2] + spread(5), p[3] + spread(5), p[4] + spread(17), p[5] + spread(17),
            p[6] + spread(46), p[7] + spread(40)], slot, { spread: 6, width: 1.9, phase: [0.62, 1], taper: 1 });
        } else { // side shoots
          const t = mix(0.28, 0.82, rand()), at = point(p, t), next = point(p, t + 0.02);
          const heading = Math.atan2(next[1] - at[1], next[0] - at[0]) + spread(0.62), far = long * mix(0.2, 0.46, rand());
          const x = at[0] + far * Math.cos(heading), y = at[1] + far * Math.sin(heading) - 26 * rand();
          strand([...at, at[0] + (next[0] - at[0]) * far / 14, at[1] + (next[1] - at[1]) * far / 14,
            mix(at[0], x, 0.62) + spread(16), mix(at[1], y, 0.62) + spread(16), x, y],
          slot, { spread: 3, width: 1.3, phase: [mix(0.62, 1, t), 1], taper: 1 });
        }
      }
    }

    // Roots, spreading below the two inputs.
    const roots = [];
    for (let i = 0; i < 2; i++) {
      const o = nodes[0][i], slot = edges.length + limbs.length + i;
      roots.push({ i });
      for (let r = 0; r < ROOTLETS; r++) {
        const u = r / (ROOTLETS - 1), angle = (i ? mix(-4, 74, u) : mix(62, 158, u)) * Math.PI / 180 + spread(0.1);
        const long = mix(80, i ? 215 : 170, rand());
        const x = o.x + long * Math.cos(angle), y = o.y + long * 0.62 * Math.sin(angle);
        for (let s = 0; s < ROOT_STRANDS; s++) {
          strand([o.x, o.y, mix(o.x, x, 0.3) + spread(7), mix(o.y, y, 0.22) + spread(5),
            mix(o.x, x, 0.62) + spread(14), mix(o.y, y, 0.75) + spread(9), x + spread(24), y + spread(13)],
          slot, { spread: 4, width: 1.7, phase: [0.12, 0], taper: 1 });
        }
      }
    }

    return {
      nodes, edges, limbs, roots, point,
      slots: edges.length + limbs.length + roots.length,
      strands: new Float32Array(strands), count: strands.length / FLOATS,
      labels: TRUNK.map((t, l) => ({
        text: l === 0 ? 'Input' : l === last ? 'Output' : `Hidden ${l}`,
        x: l === last ? -124 : t.x - t.half - 34 + (l === 0 ? -38 : 0), y: l === last ? -166 : t.y,
      })),
    };
  }

  // The dead wood behind the light: dark boughs drawn once into a texture.
  const WOOD = { x: -800, y: -600, w: 1600, h: 1040 };
  function wood(tree, seed) {
    const canvas = document.createElement('canvas'), k = 1;
    canvas.width = WOOD.w * k; canvas.height = WOOD.h * k;
    const g = canvas.getContext('2d'), rand = Net.rng(seed);
    g.scale(k, k); g.translate(-WOOD.x, -WOOD.y);
    g.lineCap = g.lineJoin = 'round'; g.strokeStyle = '#fff';
    // A dark halo along each lit limb, so that the light sits inside the wood.
    for (const [width, alpha] of [[44, 0.07], [26, 0.12], [13, 0.2]]) {
      g.lineWidth = width; g.globalAlpha = alpha;
      for (const { p } of tree.limbs) { g.beginPath(); g.moveTo(p[0], p[1]); g.bezierCurveTo(...p.slice(2)); g.stroke(); }
    }
    // Then boughs that nobody lit, forking and drooping away from the trunk.
    const bough = (x, y, a, width, length, depth) => {
      const steps = Math.max(4, length / 13 | 0);
      let lean = 0;
      for (let s = 0; s < steps; s++) {
        lean = lean * 0.5 + (rand() - 0.5) * 0.95;
        a += lean * 0.6;
        const nx = x + 13 * Math.cos(a), ny = y + 13 * Math.sin(a);
        g.lineWidth = mix(width, width * 0.12, s / steps);
        g.globalAlpha = mix(1, 0.7, depth / 4);
        g.beginPath(); g.moveTo(x, y); g.lineTo(nx, ny); g.stroke();
        x = nx; y = ny;
        if (depth < 4 && s > 1 && rand() < 0.2) {
          bough(x, y, a + (rand() < 0.5 ? -1 : 1) * mix(0.45, 1.15, rand()), g.lineWidth * 0.68, length * mix(0.3, 0.62, rand()), depth + 1);
        }
      }
    };
    for (const [x, y, a, w, l] of [
      [-70, -120, 3.5, 17, 430], [-90, -60, 3.0, 13, 380], [-85, 0, 2.7, 9, 250], [-60, -170, 4.0, 12, 330],
      [70, -130, -0.35, 18, 450], [95, -80, 0.12, 14, 420], [90, -10, 0.45, 10, 280], [50, -190, -0.95, 12, 340], [0, -200, -1.6, 9, 260],
    ]) bough(x, y, a, w, l, 0);
    // Soften: average the drawing over a small ring (Safari has no canvas blur).
    const soft = document.createElement('canvas'); soft.width = canvas.width; soft.height = canvas.height;
    const sg = soft.getContext('2d');
    for (let i = 0; i < 14; i++) {
      const r = 1.7 * Math.sqrt((i + 0.5) / 14);
      sg.globalAlpha = 1 / (i + 1); sg.fillRect(0, 0, soft.width, soft.height);
      sg.drawImage(canvas, r * Math.cos(i * 2.4), r * Math.sin(i * 2.4));
    }
    return soft;
  }

  self.Tree = { build, wood, WOOD, FLOATS, point };
})();
