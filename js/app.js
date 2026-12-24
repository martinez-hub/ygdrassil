/* Ties the network, the tree and the page together. */
{
  'use strict';
  const $ = id => document.getElementById(id);
  const { Network, moons, SIZES, CLASSES } = Net;
  const LAST = SIZES.length - 1, HIDDEN = LAST - 1;
  const EXTENT = { x: 1.78, y: 1.78 };               // half-size of the decision field
  const SCALE = Tree.FIELD / EXTENT.x;               // input space to ground
  const GRID = 64, HISTORY = 240, KEY = 'yggdrasil.checkpoint';
  const LIME = [198, 224, 28], TEAL = [47, 191, 155], DARK = [9, 13, 9];
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const offsets = SIZES.map((_, l) => SIZES.slice(0, l).reduce((s, n) => s + n, 0));
  const NEURONS = offsets[LAST] + SIZES[LAST];

  const signed = (v, d = 4) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(d);
  const small = v => v === 0 ? '0' : (v < 0 ? '−' : '') + (Math.abs(v) >= 0.01 ? Math.abs(v).toFixed(4) : Math.abs(v).toExponential(2).replace('-', '−'));
  const layerName = l => l === 0 ? 'Input' : l === LAST ? 'Output' : `Hidden ${l}`;
  const neuronName = (l, i) => l === 0 ? `Input x${i + 1}` : l === LAST ? `Class ${CLASSES[i]}` : `Hidden ${l}, neuron ${i + 1}`;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const text = (id, s) => { const e = $(id); if (e.textContent !== s) e.textContent = s; };

  // ---- state -------------------------------------------------------------
  let data, net, before, scores;
  let state = 'alive';                               // alive, felled, or barren once the weights are gone too
  let checkpoint = null, atFelling = null;
  let running = true, speed = 10, rate = 0.003, mode = 'activation', fieldMode = 'decision';
  let input = { x: 0.46, y: 0.14, label: 0 }, chosen = { l: 1, i: 0 }, hover = null;
  let losses = [], history = [], lastNorm = 0, normBefore = 0;
  const prior = SIZES.map(n => new Float64Array(n)); // activations for this input before the last update
  const field = { margin: new Float32Array(GRID * GRID), cells: new Float32Array(NEURONS * GRID * GRID), stale: true, at: 0 };

  const tree = Tree.build(SIZES, 11, Array.from(moons(1).y));   // which class a point has never changes
  const camera = new Camera();
  let renderer = null;
  try { renderer = new Renderer($('tree'), tree, Tree.wood(5), GRID); } catch (e) {
    console.error(e);
    note('This browser cannot draw the tree: it needs WebGL 2. The network still trains.', 1e9);
  }

  // ---- training ----------------------------------------------------------
  function observe() {
    before.forward(input.x, input.y);
    before.a.forEach((a, l) => prior[l].set(a));
    net.forward(input.x, input.y);
    net.backward(input.label);
  }
  function remember() {
    const row = new Float32Array(NEURONS);
    net.a.forEach((a, l) => row.set(a, offsets[l]));
    history.push(row);
    if (history.length > HISTORY) history.shift();
  }
  function train() {
    net.w.forEach((w, l) => before.w[l].set(w));
    net.b.forEach((b, l) => before.b[l].set(b));
    const r = net.update(data, rate);
    normBefore = lastNorm; lastNorm = r.norm;
    scores = net.evaluate(data);
    losses.push([net.step, scores.loss, scores.validation]);
    if (losses.length > 1600) losses = losses.filter((_, i) => i % 2 === 0 || i === losses.length - 1);
    observe(); remember();
    field.stale = true; dirty = true;
  }
  // Input space lies flat on the ground: x1 to the right, x2 away from the front.
  const onGround = (x, y) => [x * SCALE, -y * SCALE];
  function heightAt(x, z) {                          // the landscape as drawn, for things that stand on it
    const f = renderer ? renderer.field : field.margin, at = v => clamp((v / Tree.FIELD + 1) / 2 * GRID - 0.5, 0, GRID - 1.001);
    const q = at(x), r = at(z), i = Math.floor(q), j = Math.floor(r), u = q - i, v = r - j, c = j * GRID + i;
    const m = (f[c] * (1 - u) + f[c + 1] * u) * (1 - v) + (f[c + GRID] * (1 - u) + f[c + GRID + 1] * u) * v;
    return Tree.GROUND + 34 * Math.tanh(m * 0.22);
  }
  function scatter() {
    if (!renderer) return;
    const xz = new Float32Array(data.count * 2);
    for (let p = 0; p < data.count; p++) xz.set(onGround(data.x[p * 2], data.x[p * 2 + 1]), p * 2);
    renderer.setEmbers(xz);
  }
  let fed = '';
  function feed() {                                  // threads from the observed point to the inputs
    if (!renderer) return;
    const [x, z] = onGround(input.x, input.y), y = heightAt(x, z) + 6, key = [x, y, z].map(v => v.toFixed(1)).join();
    if (key !== fed) { fed = key; renderer.setFeed(Tree.feed(tree, [x, y, z])); }
  }
  function adopt(next) {                             // makes a network the live one
    net = next;
    before = new Network(net.seed);
    net.w.forEach((w, l) => before.w[l].set(w.map((v, k) => v - net.dw[l][k])));
    net.b.forEach((b, l) => before.b[l].set(b.map((v, k) => v - net.db[l][k])));
    scores = net.evaluate(data);
    observe();
    field.stale = true; dirty = true;
  }
  function plant(seed, noise) {
    data = moons(seed + 6, noise); scatter();
    losses = []; history = []; lastNorm = normBefore = 0;
    adopt(new Network(seed));
    losses.push([0, scores.loss, scores.validation]);
    remember(); setInput(input.x, input.y);
    state = 'alive'; grow();
  }
  function setInput(x, y) {
    x = clamp(x, -EXTENT.x, EXTENT.x); y = clamp(y, -EXTENT.y, EXTENT.y);
    let best = 0, nearest = Infinity;                // the label comes from the closest data point
    for (let p = 0; p < data.count; p++) {
      const d = (data.x[p * 2] - x) ** 2 + (data.x[p * 2 + 1] - y) ** 2;
      if (d < nearest) { nearest = d; best = p; }
    }
    input = { x, y, label: data.y[best] };
    history = []; observe(); remember(); dirty = true;
  }

  // ---- checkpoints -------------------------------------------------------
  function save() {
    checkpoint = JSON.stringify({ ...net.checkpoint(), data: { seed: data.seed, noise: data.noise }, losses, norms: [lastNorm, normBefore] });
    try { localStorage.setItem(KEY, checkpoint); } catch { /* private mode: it lives as long as the page */ }
  }
  function restore(json) {
    const c = JSON.parse(json), next = Network.restore(c);
    if (!c.data || !Number.isFinite(c.data.seed) || !Number.isFinite(c.data.noise)) throw new Error('This checkpoint does not say what it was trained on.');
    data = moons(c.data.seed, c.data.noise); scatter();
    losses = Array.isArray(c.losses) ? c.losses.filter(r => Array.isArray(r) && r.length === 3 && r.every(Number.isFinite)) : [];
    [lastNorm, normBefore] = Array.isArray(c.norms) && c.norms.every(Number.isFinite) ? c.norms : [0, 0];
    history = [];
    adopt(next);
    if (!losses.length) losses.push([net.step, scores.loss, scores.validation]);
    setInput(input.x, input.y);
    state = 'alive'; grow(); controls();
  }
  function fell() {
    if (state !== 'alive') return;
    save();
    atFelling = scores.p;
    net.wipe(); before.wipe();                       // the live network really is gone
    scores = net.evaluate(data); lastNorm = normBefore = 0; history = [];
    observe(); state = 'felled'; hover = null; field.stale = true; dirty = true;
    motion.fellFrom = performance.now();
    controls();
  }
  function regrow() {
    if (!checkpoint) return;
    try { restore(checkpoint); } catch (e) { note(e.message); return; }
    if (atFelling) {
      let worst = 0;
      scores.p.forEach((p, i) => { worst = Math.max(worst, Math.abs(p - atFelling[i])); });
      note(`Grown back from ${net.parameters.toLocaleString('en')} parameters. Largest difference across ${data.count} predictions: ${worst === 0 ? '0' : small(worst)}`, 7000);
      atFelling = null;
    }
  }
  function remove() {
    checkpoint = null;
    try { localStorage.removeItem(KEY); } catch { /* nothing was stored */ }
    if (state === 'felled') state = 'barren'; else note('checkpoints/ is empty. The living tree still holds its weights.');
    controls();
  }

  // ---- strengths: what the light shows ------------------------------------
  const strength = new Float32Array(tree.slots), focus = new Float32Array(tree.slots).fill(1);
  function edgeValue(e) {
    const k = e.j * SIZES[e.l] + e.i;
    return mode === 'activation' ? net.w[e.l][k] * net.a[e.l][e.i] : mode === 'gradient' ? net.gw[e.l][k] : net.dw[e.l][k];
  }
  function measure() {
    // Each gap is scaled to its own strongest connections, so quiet layers stay visible.
    let at = 0;
    for (let l = 0; l < LAST; l++) {
      const n = SIZES[l] * SIZES[l + 1], raw = [];
      for (let k = 0; k < n; k++) raw.push(edgeValue(tree.edges[at + k]));
      const top = raw.map(Math.abs).sort((a, b) => a - b)[Math.floor(n * 0.965)] || 1;
      for (let k = 0; k < n; k++) strength[at + k] = clamp(raw[k] / top, -1, 1);
      at += n;
    }
    // Limbs are coloured by class; their brightness is what that neuron adds to the class.
    for (let c = 0; c < 2; c++) {
      const raw = tree.limbs.filter(b => b.c === c).map(b => Math.abs(edgeValue({ l: LAST - 1, i: b.j, j: c })));
      const top = Math.max(...raw) || 1;
      raw.forEach((v, j) => { strength[at++] = (c ? 1 : -1) * (net.step || v ? 0.16 + 0.84 * v / top : 0); });
    }
    const root = tree.roots.map(({ i }) => {
      if (mode === 'activation') return net.a[0][i];
      const W = mode === 'gradient' ? net.gw[0] : net.dw[0];
      let s = 0;
      for (let j = 0; j < SIZES[1]; j++) s += W[j * 2 + i];
      return s;
    });
    const top = Math.max(Math.abs(root[0]), Math.abs(root[1])) || 1;
    for (const v of root) strength[at++] = v ? Math.sign(v) * (0.35 + 0.65 * Math.abs(v) / top) : 0;
  }

  function focusOf(slot) {
    if (!hover || hover.leaf !== undefined) return 1;
    if (hover.edge !== undefined) return slot === hover.edge ? 3.2 : 0.16;
    const { l, i } = hover, e = tree.edges[slot];
    if (e) return (e.l === l && e.i === i) || (e.l === l - 1 && e.j === i) ? 1.7 : 0.05;
    const b = tree.limbs[slot - tree.edges.length];
    if (b) return (l === LAST && b.c === i) || (l === HIDDEN && b.j === i) ? 1.4 : 0.06;
    return l === 0 && tree.roots[slot - tree.edges.length - tree.limbs.length].i === i ? 1.4 : 0.06;
  }

  // ---- the camera ----------------------------------------------------------
  const view = { w: 1, h: 1 };
  let turning = !still.matches;                      // it circles slowly until someone takes hold of it
  const phone = () => view.w < 620;
  const narrow = matchMedia('(max-width: 860px)');
  function turn(on) { turning = on; $('turn').setAttribute('aria-pressed', on); dirty = true; }
  function resize() { camera.resize(view.w, view.h, narrow.matches ? { top: 96, bottom: phone() ? 236 : 256 } : { top: 12, bottom: 62 }); zoomed(); }
  function zoomed() {
    text('percent', Math.round(100 * camera.zoom) + '%');
    $('tree').classList.toggle('zoomed', camera.zoom > 1.05);
    dirty = true;
  }
  function flyTo(at, zoom) { turn(false); const { yaw, pitch } = camera.goal; camera.look(yaw, pitch, camera.fit / Math.max(zoom, camera.zoom), at); zoomed(); }
  const PLACES = {
    fit: () => camera.home(),
    above: () => camera.look(0, 1.28, camera.fit * 0.98, [0, 120, 0]),
    inside: () => camera.look(-0.5, -1.02, 430, [0, 470, 0]),
  };

  // ---- drawing -------------------------------------------------------------
  const motion = { growFrom: 0, fellFrom: 0, grow: 0, fell: 0 };
  let dirty = true;
  function grow() { motion.growFrom = performance.now(); motion.fellFrom = 0; controls(); dirty = true; }

  const labels = $('labels').getContext('2d');
  function drawLabels() {
    const c = $('labels'), dpr = Math.min(devicePixelRatio || 1, 2);
    if (c.width !== Math.round(view.w * dpr) || c.height !== Math.round(view.h * dpr)) { c.width = Math.round(view.w * dpr); c.height = Math.round(view.h * dpr); }
    const g = labels;
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, view.w, view.h);
    if (state !== 'alive') return;
    const say = (s, x, y, colour, align, size = 13) => {
      g.font = `${size}px "Alegreya Sans", Optima, sans-serif`; g.textAlign = align;
      g.lineWidth = 3; g.strokeStyle = 'rgba(4,7,4,.75)'; g.strokeText(s, x, y); g.fillStyle = colour; g.fillText(s, x, y);
    };
    g.lineJoin = 'round'; g.globalAlpha = clamp(motion.grow * 1.6 - 0.6, 0, 1);
    // Keep clear of the title and of the figures along the bottom.
    const taken = (x, y) => (x < 330 && y < 128) || y > view.h - 98 || (x > view.w - 350 && y < 104);
    const inside = camera.now.dist < 700 && camera.now.pitch < -0.4, above = camera.now.pitch > 1;
    if (!phone() && !inside && !above) for (const n of tree.labels) { // beside the trunk, whichever way it is turned
      const s = camera.project(n.at.map((v, k) => v - camera.right[k] * (n.r + 34)));
      if (s.depth > 60 && s.x > 74 && !taken(s.x - 40, s.y)) say(n.text, s.x, s.y + 4, '#b6bfab', 'right');
    }
    const out = net.a[LAST];
    if (!inside) CLASSES.forEach((name, c) => {
      const s = camera.project(tree.crowns[c]);
      if (s.depth < 60 || s.x < 20 || s.x > view.w - 20 || s.y < 0 || s.y > view.h) return;
      let y = s.y;
      if (!phone() && (taken(s.x - 30, y - 12) || taken(s.x + 34, y - 12)) && y < 130) y = s.x < 330 ? 142 : 124; // below the title or the buttons
      say(`Class ${name}`, s.x, y, c ? '#dcf04a' : '#7fe0c6', 'center', 16);
      say(out[c].toFixed(3), s.x, y + 17, '#b6bfab', 'center');
    });
    if (camera.zoom > 2.1 || inside) {
      const reach = camera.now.dist + 190;           // only the near side: the far one would be clutter
      tree.nodes.forEach((row, l) => row.forEach((n, i) => {
        const s = camera.project(n);
        if (s.depth < 60 || s.depth > reach || s.x < -40 || s.x > view.w + 40 || s.y < -20 || taken(s.x, s.y)) return;
        g.globalAlpha = clamp((reach - s.depth) / 150, 0, 1);
        say(`${i + 1}  ${signed(net.a[l][i], 2)}`, s.x, s.y - 12, '#eceedd', 'center');
      }));
    }
    g.globalAlpha = 1;
  }

  let slow = 0, lastFrame = 0;
  function frame(now) {
    requestAnimationFrame(frame);
    const gap = now - lastFrame; lastFrame = now;
    if (state === 'alive' && running) {
      due = Math.min(due + gap * speed / 1000, 3);
      const start = performance.now();
      while (due >= 1 && performance.now() - start < 14) { due--; train(); }
    }
    const quick = still.matches;
    motion.grow = motion.growFrom ? quick ? 1.2 : Math.min(1.2, (now - motion.growFrom) / 2600) : 0;
    motion.fell = motion.fellFrom ? quick ? 1 : Math.min(1, (now - motion.fellFrom) / 3800) : 0;
    // With motion reduced, draw only when something has changed.
    let moving = !quick;
    if (turning && !hover) { camera.goal.yaw += Math.min(gap, 60) * 0.00009; moving = true; }
    if (camera.ease(quick ? 1 : 1 - Math.exp(-Math.min(gap, 60) / 95))) moving = true;
    if (dirty) { measureAll(); refresh(); }
    for (let s = 0; s < tree.slots; s++) {
      const want = focusOf(s), step = quick ? 1 : 0.2;
      if (Math.abs(want - focus[s]) > 0.004) { focus[s] += (want - focus[s]) * step; moving = true; }
      if (renderer) {
        const old = renderer.values[s * 4], to = state === 'alive' ? strength[s] : old;
        renderer.set(s, old + (to - old) * (quick ? 1 : 0.18), focus[s]);
      }
    }
    if (renderer && (moving || dirty) && view.w > 1) {
      const r = renderer, leaf = hover && hover.leaf;
      for (let n = 0; n < NEURONS; n++) {
        const l = offsets.findLastIndex(o => o <= n), i = n - offsets[l];
        const near = !hover || hover.l === undefined ? 1 : hover.l === l && hover.i === i ? 1.6 : Math.abs(hover.l - l) === 1 ? 1 : 0.35;
        if (state === 'alive') r.nodeState[n * 2] = Math.min(1, Math.abs(net.a[l][i]) ** 0.7);
        r.nodeState[n * 2 + 1] = near;
      }
      if (state === 'alive') for (let p = 0; p < data.count; p++) {
        const c = data.y[p], sure = c ? scores.p[p] : 1 - scores.p[p], o = p * 4, was = Math.abs(r.pointState[o]);
        r.pointState[o] = (c ? 1 : -1) * Math.max(0.002, was + (sure - was) * (quick ? 1 : 0.12));
        r.pointState[o + 1] = scores.wrong[p]; r.pointState[o + 2] = data.train[p];
      }
      for (let p = 0; p < data.count; p++) r.pointState[p * 4 + 3] = p === leaf ? 2.4 : hover && leaf === undefined ? 0.45 : 1;
      const land = quick ? 1 : 0.09;                 // the ground heaves slowly into its new shape
      for (let c = 0; c < field.margin.length; c++) r.field[c] += (field.margin[c] - r.field[c]) * land;
      feed();
      r.resize(view.w, view.h);
      r.draw(camera, { time: quick ? 1.2 : now / 1000 % 3600, grow: motion.grow, fell: motion.fell });
      // Trade sharpness for speed on slow machines.
      slow = gap > 42 && gap < 1000 ? slow + 1 : Math.max(0, slow - 0.5);
      if (slow > 40 && r.quality > 0.5 && !self.yggdrasil.sharp) { r.quality -= 0.25; slow = 0; }
    }
    if (moving || dirty) drawLabels();
    if (field.stale && now - field.at > 280) { solveField(); field.at = now; drawField(); if (hover) tip(); }
    dirty = false;
    if (pending) { pending = false; point(find(pointer.x, pointer.y)); }
  }
  let due = 0;
  function measureAll() { if (state === 'alive') measure(); }

  // ---- the decision field ---------------------------------------------------
  function solveField() {
    for (let r = 0, c = 0; r < GRID; r++) for (let q = 0; q < GRID; q++, c++) {
      net.forward((2 * (q + 0.5) / GRID - 1) * EXTENT.x, (1 - 2 * (r + 0.5) / GRID) * EXTENT.y);
      field.margin[c] = net.z[LAST][1] - net.z[LAST][0];
      for (let l = 0; l <= LAST; l++) for (let i = 0; i < SIZES[l]; i++) field.cells[(offsets[l] + i) * GRID * GRID + c] = net.a[l][i];
    }
    observe();                                       // leave the network looking at the observed input
    // Mean slope of the log-odds over the cells that the boundary crosses.
    const step = 2 * EXTENT.x / GRID, m = field.margin;
    let sum = 0, n = 0;
    for (let r = 0; r < GRID - 1; r++) for (let q = 0; q < GRID - 1; q++) {
      const c = r * GRID + q, right = m[c + 1], down = m[c + GRID];
      if (m[c] > 0 !== right > 0 || m[c] > 0 !== down > 0) { sum += Math.hypot(right - m[c], down - m[c]) / step; n++; }
    }
    text('sharp', state === 'alive' && n ? (sum / n).toFixed(2) : '–');
    field.stale = false;
  }
  const shade = (v, out, o) => {                     // −1 teal, 0 near black, +1 lime
    const to = v > 0 ? LIME : TEAL, t = Math.abs(v) ** 0.8 * 0.4;
    for (let k = 0; k < 3; k++) out[o + k] = DARK[k] + (to[k] - DARK[k]) * t;
    out[o + 3] = 255;
  };
  const cell = document.createElement('canvas'); cell.width = cell.height = GRID;
  const cellG = cell.getContext('2d'), image = cellG.createImageData(GRID, GRID);
  function paint(g, size, l, i) {                    // a neuron's response, or the decision when l is null
    const from = l === null ? offsets[LAST] + 1 : offsets[l] + i, unit = l === null || l === LAST, wide = l === 0 ? EXTENT.x : 1;
    for (let c = 0; c < GRID * GRID; c++) {
      const v = field.cells[from * GRID * GRID + c];
      shade(unit ? 2 * v - 1 : clamp(v / wide, -1, 1), image.data, c * 4);
    }
    cellG.putImageData(image, 0, 0);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(cell, 0, 0, size, size);
  }
  function contour(g, size) {                        // where P(B) = 0.5, by marching squares
    const m = field.margin, at = (r, q) => m[r * GRID + q], s = size / GRID;
    g.beginPath();
    for (let r = 0; r < GRID - 1; r++) for (let q = 0; q < GRID - 1; q++) {
      const v = [at(r, q), at(r, q + 1), at(r + 1, q + 1), at(r + 1, q)], hit = [];
      const corner = [[q, r], [q + 1, r], [q + 1, r + 1], [q, r + 1]];
      for (let k = 0; k < 4; k++) {
        const a = v[k], b = v[(k + 1) % 4];
        if (a > 0 === b > 0) continue;
        const t = a / (a - b), [x0, y0] = corner[k], [x1, y1] = corner[(k + 1) % 4];
        hit.push([(x0 + (x1 - x0) * t + 0.5) * s, (y0 + (y1 - y0) * t + 0.5) * s]);
      }
      for (let k = 0; k + 1 < hit.length; k += 2) { g.moveTo(...hit[k]); g.lineTo(...hit[k + 1]); }
    }
    g.stroke();
  }
  function drawField() {
    const c = $('field'), size = c.clientWidth, dpr = Math.min(devicePixelRatio || 1, 2);
    if (!size) return;
    if (c.width !== Math.round(size * dpr)) c.width = c.height = Math.round(size * dpr);
    const g = c.getContext('2d'), X = x => (x / EXTENT.x + 1) / 2 * size, Y = y => (1 - y / EXTENT.y) / 2 * size;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (fieldMode === 'neuron') paint(g, size, chosen.l, chosen.i); else paint(g, size, null);
    g.strokeStyle = 'rgba(236,238,221,.8)'; g.lineWidth = 1.5;
    if (state === 'alive') contour(g, size);
    const r = Math.max(1.3, size / 190);
    for (let p = 0; p < data.count; p++) {
      const x = X(data.x[p * 2]), y = Y(data.x[p * 2 + 1]);
      g.fillStyle = data.y[p] ? '#d3ea3c' : '#4fd0ae';
      if (data.train[p]) { g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); } else g.fillRect(x - r, y - r, 2 * r, 2 * r);
      if (state === 'alive' && scores.wrong[p]) { g.strokeStyle = '#ffffff'; g.lineWidth = 1.2; g.beginPath(); g.arc(x, y, r + 3, 0, 7); g.stroke(); }
    }
    const x = X(input.x), y = Y(input.y);
    g.lineWidth = 4; g.strokeStyle = '#050805'; g.beginPath(); g.arc(x, y, r + 4.5, 0, 7); g.stroke();
    g.lineWidth = 2; g.strokeStyle = '#fff'; g.beginPath(); g.arc(x, y, r + 4.5, 0, 7); g.stroke();
  }

  // ---- words and numbers -----------------------------------------------------
  function facts(l, i) {
    let moved = 0;
    if (l > 0) {
      const n = SIZES[l - 1];
      for (let k = 0; k < n; k++) moved += net.dw[l - 1][i * n + k] ** 2;
      moved = Math.sqrt(moved + net.db[l - 1][i] ** 2);
    }
    return { a: net.a[l][i], before: prior[l][i], z: net.z[l][i], b: l ? net.b[l - 1][i] : 0, delta: net.delta[l][i], moved };
  }
  const list = rows => rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
  function refresh() {
    const alive = state === 'alive', { l, i } = chosen, f = facts(l, i);
    $('observing').innerHTML = `Observing x<sub>1</sub> ${input.x.toFixed(3).replace('-', '−')}, x<sub>2</sub> ${input.y.toFixed(3).replace('-', '−')}, class ${CLASSES[input.label]}`;
    text('step', alive ? net.step.toLocaleString('en') : '–');
    text('loss', alive ? scores.loss.toFixed(4) : '–');
    text('validation', alive ? `validation ${scores.validation.toFixed(4)}` : '');
    text('norm', alive && lastNorm ? lastNorm.toFixed(4) : '–');
    text('trend', alive && lastNorm && normBefore ? (lastNorm < normBefore ? 'falling' : 'rising') : '');
    text('errors', alive ? `${scores.errors}/${data.count}` : '–');

    text('name', neuronName(l, i));
    $('value').children[0].textContent = alive ? signed(f.a, 5) : '–';
    $('value').children[1].textContent = l === 0 ? 'input' : l === LAST ? 'softmax' : 'tanh';
    $('formula').innerHTML = l === 0 ? 'Read straight from the observed input' : l === LAST ? 'a = softmax(z), the class probability' : 'a = tanh(Σ w<sub>i</sub> a<sub>i</sub> + b)';
    $('facts').innerHTML = !alive ? '' : list([
      ['Before, same input', signed(f.before, 5)], ['Change Δa', small(f.a - f.before)],
      ...(l ? [['Preactivation z', signed(f.z, 5)], ['Bias b', signed(f.b, 5)]] : []),
      ['Loss gradient δ', small(f.delta)], ...(l ? [['Parameter change ‖Δθ‖₂', small(f.moved)]] : []),
    ]);
    text('meaning', alive ? 'δ = ∂CE/∂z for the observed input' : 'Nothing to measure without weights.');
    drawSpark(); drawChart();
  }

  function drawSpark() {
    const svg = $('spark'), w = svg.clientWidth, h = 44, at = offsets[chosen.l] + chosen.i;
    if (!w) return;
    const v = history.map(r => r[at]), lo = Math.min(...v), hi = Math.max(...v), room = Math.max(hi - lo, 1e-4);
    svg.innerHTML = v.length < 2 ? '' : `<path fill="none" stroke="#c9cfba" stroke-width="1.5" d="M${v.map((y, k) =>
      `${(k / (v.length - 1) * w).toFixed(1)} ${(h - 5 - (y - lo + (room - hi + lo) / 2) / room * (h - 10)).toFixed(1)}`).join('L')}"/>`;
  }

  let cross = null;                                   // pointer position on the loss chart
  function drawChart() {
    const svg = $('chart'), w = svg.clientWidth, h = 150, L = 38, R = 8, T = 22, B = 20;
    if (!w || !losses.length) return;
    if (state !== 'alive') { svg.innerHTML = ''; return; }
    const all = losses.flatMap(r => [r[1], r[2]]).map(v => Math.max(v, 1e-7));
    const lo = Math.floor(Math.log10(Math.min(...all))), hi = Math.max(lo + 1, Math.ceil(Math.log10(Math.max(...all)) - 0.05));
    const end = Math.max(10, losses[losses.length - 1][0]), X = s => L + s / end * (w - L - R);
    const Y = v => T + (hi - Math.log10(Math.max(v, 1e-7))) / (hi - lo) * (h - T - B);
    const line = k => 'M' + losses.map(r => `${X(r[0]).toFixed(1)} ${Y(r[k]).toFixed(1)}`).join('L');
    let s = '';
    for (let e = lo; e <= hi; e++) s += `<path stroke="#1d241b" d="M${L} ${Y(10 ** e).toFixed(1)}H${w - R}"/><text x="${L - 6}" y="${Y(10 ** e) + 4}" text-anchor="end">${e >= 0 ? 10 ** e : e >= -3 ? (10 ** e).toFixed(-e) : `1e−${-e}`}</text>`;
    s += `<path fill="none" stroke="#8b957f" stroke-width="2" stroke-dasharray="4 3" d="${line(2)}"/><path fill="none" stroke="#eceedd" stroke-width="2" stroke-linejoin="round" d="${line(1)}"/>`;
    s += `<text x="${L}" y="${h - 3}">0</text><text x="${w - R}" y="${h - 3}" text-anchor="end">update ${end}</text>`;
    const near = cross === null ? null : losses.reduce((m, r) => Math.abs(X(r[0]) - cross) < Math.abs(X(m[0]) - cross) ? r : m);
    if (near) s += `<path stroke="#5b6553" d="M${X(near[0])} ${T}V${h - B}"/><circle r="4" fill="#8b957f" cx="${X(near[0])}" cy="${Y(near[2])}"/><circle r="4" fill="#eceedd" cx="${X(near[0])}" cy="${Y(near[1])}"/>`;
    const t = near ? near[1].toFixed(4) : '', q = near ? near[2].toFixed(4) : '';
    s += `<path stroke="#eceedd" stroke-width="2" d="M${L} 8h16"/><text x="${L + 21}" y="12">Train ${t}</text><path stroke="#8b957f" stroke-width="2" stroke-dasharray="4 3" d="M${L + 100} 8h16"/><text x="${L + 121}" y="12">Validation ${q}</text>`;
    svg.innerHTML = s;
  }

  // ---- pointing at things ------------------------------------------------------
  const pointer = { x: 0, y: 0 };
  let pending = false;                               // look under the pointer once per frame at most
  function find(px, py, finger = 1) {                // fingers are less exact than mice
    if (state !== 'alive' || motion.grow < 1) return null;
    let best = null, nearest = 1;                    // distances are shares of each thing's own reach
    const near = camera.now.dist, scale = camera.focal / near, consider = (s, reach, what) => {
      if (s.depth < 40) return;
      const d = Math.hypot(s.x - px, s.y - py) / reach * (1 + 0.45 * clamp((s.depth - near) / 400, -0.8, 1.5)); // the near side wins
      if (d < nearest) { nearest = d; best = what; }
    };
    tree.nodes.forEach((row, l) => row.forEach((n, i) => consider(camera.project(n), clamp(11 * scale, 7, 18) * finger, { l, i })));
    if (best) return best;
    tree.leaves.forEach((n, leaf) => consider(camera.project(n), clamp(5 * scale, 5, 16) * finger, { leaf }));
    if (best) return best;
    for (let e = 0; e < tree.edges.length; e++) {
      if (Math.abs(strength[e]) < 0.05) continue;    // too faint to see is too faint to point at
      const { p } = tree.edges[e];
      for (let k = 1; k < 20; k++) consider(camera.project(Tree.point(p, k / 20)), 7 * (0.55 + 0.6 * Math.abs(strength[e])), { edge: e });
    }
    return best;
  }
  const same = (a, b) => a === b || (a && b && a.edge === b.edge && a.leaf === b.leaf && a.l === b.l && a.i === b.i);
  function point(target) {
    if (same(target, hover)) { if (hover) placeTip(); return; }
    hover = target; dirty = true;
    $('tree').classList.toggle('hit', !!hover);
    tip();
  }
  function tip() {
    const box = $('tip');
    box.hidden = !hover;
    if (!hover) return;
    if (hover.edge !== undefined) {
      const e = tree.edges[hover.edge], k = e.j * SIZES[e.l] + e.i;
      box.innerHTML = `<span>${neuronName(e.l, e.i)} to ${e.l + 1 === LAST ? 'class ' + CLASSES[e.j] : `${layerName(e.l + 1).toLowerCase()}, neuron ${e.j + 1}`}</span><b>w = ${signed(net.w[e.l][k])}</b>
        <dl class="list">${list([['Signal w · a', signed(net.w[e.l][k] * net.a[e.l][e.i])], ['Gradient', small(net.gw[e.l][k])], ['Last change Δw', small(net.dw[e.l][k])]])}</dl>`;
    } else if (hover.leaf !== undefined) {
      const n = hover.leaf, c = data.y[n], p = scores.p[n];
      box.innerHTML = `<span>Data point ${n + 1}, ${data.train[n] ? 'training' : 'validation'}</span><b>Class ${CLASSES[c]}${scores.wrong[n] ? ', misread' : ''}</b>
        <dl class="list">${list([[`P(${CLASSES[c]})`, (c ? p : 1 - p).toFixed(4)], ['x<sub>1</sub>, x<sub>2</sub>', `${data.x[n * 2].toFixed(2)}, ${data.x[n * 2 + 1].toFixed(2)}`.replaceAll('-', '−')]])}</dl><span>Click to observe it</span>`;
    } else {
      const f = facts(hover.l, hover.i);
      box.innerHTML = `<div><canvas width="92" height="92"></canvas><p><span>${neuronName(hover.l, hover.i)}</span><b>${signed(f.a)}</b></p></div>
        <dl class="list">${list([['Change Δa', small(f.a - f.before)], ['Loss gradient δ', small(f.delta)], ...(hover.l ? [['Parameter change', small(f.moved)]] : [])])}</dl>`;
      paint(box.querySelector('canvas').getContext('2d'), 92, hover.l, hover.i);
    }
    placeTip();
  }
  function placeTip() {
    const box = $('tip'), w = box.offsetWidth, h = box.offsetHeight;
    const x = pointer.x + 18 + w > view.w ? pointer.x - w - 14 : pointer.x + 18, y = clamp(pointer.y + 14, 8, view.h - h - 8);
    box.style.transform = `translate(${clamp(x, 8, Math.max(8, view.w - w - 8))}px,${y}px)`;
  }
  function choose(l, i) { chosen = { l, i }; dirty = true; drawField(); }

  { // mouse, touch, wheel and keys on the tree
    const c = $('tree'), down = new Map();
    let moved = 0, pinch = null;
    const local = e => { const r = c.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
    c.addEventListener('contextmenu', e => e.preventDefault());
    c.addEventListener('pointerdown', e => {
      if (e.pointerType === 'mouse' && e.button === 1) e.preventDefault();
      down.set(e.pointerId, { ...local(e), pan: e.button === 2 || e.shiftKey }); moved = 0; pinch = null;
      try { c.setPointerCapture(e.pointerId); } catch { /* the pointer has already gone */ }
    });
    c.addEventListener('pointermove', e => {
      const p = local(e), was = down.get(e.pointerId);
      Object.assign(pointer, p);
      if (!was) { if (e.pointerType === 'mouse') pending = true; return; }
      const dx = p.x - was.x, dy = p.y - was.y;
      moved += Math.hypot(dx, dy); down.set(e.pointerId, { ...p, pan: was.pan });
      if (moved <= 5) return;
      point(null); turn(false); c.classList.add('drag');
      if (down.size === 2) {
        const [a, b] = [...down.values()], n = { d: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
        if (pinch) { camera.dolly(n.d / pinch.d, n.x, n.y); camera.pan(n.x - pinch.x, n.y - pinch.y); zoomed(); }
        pinch = n;
      } else if (was.pan) camera.pan(dx, dy);
      else camera.orbit(-dx * 0.0062, e.pointerType !== 'mouse' && narrow.matches && camera.zoom <= 1.05 ? 0 : dy * 0.0052); // there a vertical swipe scrolls the page
      dirty = true;
    });
    const up = e => {
      const p = down.get(e.pointerId); down.delete(e.pointerId); pinch = null; c.classList.remove('drag');
      if (!p || e.type === 'pointercancel' || moved > 5 || e.button === 2) return;
      Object.assign(pointer, p);
      const target = find(p.x, p.y, e.pointerType === 'mouse' ? 1 : 1.8); point(target);
      if (!target) {                                 // bare ground: observe that spot
        let g = state === 'alive' ? camera.ground(p.x, p.y, Tree.GROUND) : null;
        for (let k = 0; g && k < 5; k++) g = camera.ground(p.x, p.y, heightAt(g[0], g[2])); // it is hilly
        if (g && Math.hypot(g[0], g[2]) < Tree.FIELD) { setInput(g[0] / SCALE, -g[2] / SCALE); drawField(); }
      } else if (target.leaf !== undefined) { setInput(data.x[target.leaf * 2], data.x[target.leaf * 2 + 1]); drawField(); } else if (target.l !== undefined) choose(target.l, target.i);
    };
    c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
    c.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse' && !down.size) { pending = false; point(null); } });
    c.addEventListener('dblclick', e => {
      const p = local(e), target = find(p.x, p.y);
      if (target && target.l !== undefined) flyTo(tree.nodes[target.l][target.i], 3.2);
    });
    c.addEventListener('wheel', e => {
      if (narrow.matches && !e.ctrlKey) return;      // there the wheel scrolls the page
      e.preventDefault(); const p = local(e); camera.dolly(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0014)), p.x, p.y); zoomed();
    }, { passive: false });
    c.addEventListener('keydown', e => {
      const d = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[e.key];
      if (d) { turn(false); camera.orbit(...d); } else if (e.key === '+' || e.key === '=') camera.dolly(1.2); else if (e.key === '-') camera.dolly(1 / 1.2); else return;
      e.preventDefault(); zoomed();
    });
  }

  { // the field: click or arrow keys
    const c = $('field');
    const at = e => { const r = c.getBoundingClientRect(); setInput(((e.clientX - r.left) / r.width * 2 - 1) * EXTENT.x, (1 - (e.clientY - r.top) / r.height * 2) * EXTENT.y); drawField(); };
    let held = false;
    c.addEventListener('pointerdown', e => { held = e.pointerType === 'mouse'; at(e); });
    addEventListener('pointermove', e => { if (held) at(e); });
    addEventListener('pointerup', () => { held = false; });
    c.addEventListener('keydown', e => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
      if (!d) return;
      e.preventDefault(); setInput(input.x + d[0] * 0.05, input.y + d[1] * 0.05); drawField();
    });
  }
  $('chart').addEventListener('pointermove', e => { cross = e.clientX - $('chart').getBoundingClientRect().left; drawChart(); });
  $('chart').addEventListener('pointerleave', () => { cross = null; drawChart(); });

  // ---- buttons ---------------------------------------------------------------
  let noteTimer = 0;
  function note(message, time = 4500) {
    const n = $('note'); n.textContent = message; n.classList.add('on');
    clearTimeout(noteTimer); if (time < 1e8) noteTimer = setTimeout(() => n.classList.remove('on'), time);
  }
  function controls() {
    const alive = state === 'alive';
    $('felled').hidden = alive;
    $('felled').firstElementChild.textContent = state === 'barren' ? 'No weights, no tree. Nothing can bring this one back.' : 'The tree is gone. Its weights are still in checkpoints/';
    $('regrow').hidden = $('remove-felled').hidden = state !== 'felled'; $('replant').hidden = state !== 'barren';
    for (const id of ['pause', 'once', 'fell', 'save']) $(id).disabled = !alive;
    $('copy').disabled = $('remove').disabled = !checkpoint;
    text('pause', running ? 'Pause' : 'Run');
    text('pace', !alive ? 'felled' : running ? `${speed} per second` : 'paused');
    text('rate-now', String(rate));
    text('saved', checkpoint ? `1 file, saved at update ${JSON.parse(checkpoint).step.toLocaleString('en')}.` : 'Empty.');
  }
  const click = (id, f) => $(id).addEventListener('click', f);
  const press = (selector, key, f) => document.querySelectorAll(selector).forEach(b => b.addEventListener('click', () => {
    document.querySelectorAll(selector).forEach(o => o.setAttribute('aria-pressed', o === b)); f(b.dataset[key]); dirty = true;
  }));
  press('[data-mode]', 'mode', m => { mode = m; });
  press('[data-field]', 'field', m => {
    fieldMode = m; const d = m === 'decision'; text('low', d ? 'P(B) = 0' : 'a = −1'); text('high', d ? 'P(B) = 1' : 'a = +1'); drawField();
  });
  click('zoom-in', () => { camera.dolly(1.4); zoomed(); }); click('zoom-out', () => { camera.dolly(1 / 1.4); zoomed(); });
  for (const place in PLACES) click(`go-${place}`, () => { if (place !== 'fit') turn(false); PLACES[place](); zoomed(); });
  click('turn', () => turn(!turning));
  click('pause', () => { running = !running; controls(); });
  click('once', () => { running = false; train(); controls(); });
  click('fell', () => { point(null); fell(); $('regrow').focus({ preventScroll: true }); });
  click('regrow', regrow); click('remove', remove);
  click('remove-felled', () => { remove(); $('replant').focus({ preventScroll: true }); });
  click('replant', () => { $('seed').value = Number($('seed').value) + 1; $('plant').click(); });
  click('plant', () => {
    const seed = clamp(Math.round(Number($('seed').value)) || 1, 1, 999999);
    $('seed').value = seed; atFelling = null; plant(seed, Number($('noise').value));
  });
  click('save', () => { save(); controls(); note(`Saved ${net.parameters.toLocaleString('en')} parameters at update ${net.step}.`); });
  click('copy', async () => {
    try { await navigator.clipboard.writeText(checkpoint); note('Checkpoint copied.'); } catch { note('The browser refused to copy.'); }
  });
  $('load').addEventListener('change', async e => {
    const file = e.target.files[0]; e.target.value = '';
    if (!file) return;
    try { const json = await file.text(); restore(json); atFelling = null; save(); controls(); note(`Grown from ${file.name}.`); } catch (err) {
      note(err instanceof SyntaxError ? 'That file is not JSON.' : err.message);
    }
  });
  $('speed').addEventListener('change', e => { speed = Number(e.target.value); controls(); });
  $('rate').addEventListener('change', e => { rate = Number(e.target.value); controls(); });
  const step = by => { const n = (offsets[chosen.l] + chosen.i + by + NEURONS) % NEURONS, l = offsets.findLastIndex(o => o <= n); choose(l, n - offsets[l]); };
  click('previous', () => step(-1)); click('next', () => step(1));
  function expand(on) {
    $('field').classList.toggle('big', on); $('expand').classList.toggle('close', on);
    $('expand').setAttribute('aria-pressed', on); text('expand', on ? 'Close' : 'Expand'); drawField();
  }
  click('expand', () => expand(!$('field').classList.contains('big')));
  addEventListener('keydown', e => { if (e.key === 'Escape') expand(false); });
  click('open-controls', () => { const on = $('controls').hidden; $('controls').hidden = !on; $('open-controls').setAttribute('aria-expanded', on); });
  click('open-side', () => { const off = document.body.classList.toggle('wide-tree'); $('open-side').setAttribute('aria-expanded', !off); });

  // ---- begin -------------------------------------------------------------------
  text('shape', `${LAST - 1} hidden layers, ${NEURONS} neurons, ${tree.edges.length.toLocaleString('en')} connections`);
  self.yggdrasil = { get net() { return net; }, get state() { return state; }, camera, turn, tree, renderer, train, sharp: false };
  const stageSize = new ResizeObserver(() => {
    const s = $('stage');
    view.w = s.clientWidth; view.h = s.clientHeight; resize();
  });
  stageSize.observe($('stage'));
  const fieldSize = new ResizeObserver(() => { drawField(); dirty = true; });
  let stored = null;
  try { stored = localStorage.getItem(KEY); } catch { /* storage is blocked */ }
  try {
    if (!stored) throw null;
    checkpoint = stored; restore(stored); note('Grown back from the weights saved in this browser.');
  } catch { checkpoint = null; plant(1, 0.08); }
  fieldSize.observe($('field'));
  turn(turning);
  document.fonts?.ready.then(() => { dirty = true; });
  requestAnimationFrame(t => { lastFrame = t; frame(t); });
}
