/* Ties the networks, the tree and the page together. One network lives in the
   tree at a time: ours, which is learning, or a guest that somebody brought. */
{
  'use strict';
  const $ = id => document.getElementById(id);
  const { Learner, dataset, SIZES } = Net, { FIELD, PLATE } = Tree;
  const GRID = 64, HISTORY = 240, KEY = 'yggdrasil.checkpoint';
  const LIME = [198, 224, 28], TEAL = [47, 191, 155], DARK = [9, 13, 9];
  const ACT_NAMES = { relu: 'ReLU', tanh: 'tanh', sigmoid: 'sigmoid', gelu: 'GELU', silu: 'SiLU', leaky: 'leaky ReLU', elu: 'ELU', linear: 'identity' };
  const still = matchMedia('(prefers-reduced-motion: reduce)');

  const signed = (v, d = 4) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(d);
  const small = v => v === 0 ? '0' : (v < 0 ? '−' : '') + (Math.abs(v) >= 0.01 ? Math.abs(v).toFixed(4) : Math.abs(v).toExponential(2).replace('-', '−'));
  const short = v => Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.001) ? v.toExponential(1).replaceAll('-', '−') : String(+v.toPrecision(3)).replace('-', '−');
  const count = n => n.toLocaleString('en');
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const text = (id, s) => { const e = $(id); if (e.textContent !== s) e.textContent = s; };
  const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`); // names come out of other people's files

  // ---- state -------------------------------------------------------------
  let guest = null;                                  // what the opener handed over, while a guest is in the tree
  let resting = null;                                // our own tree, as a checkpoint, meanwhile
  let data, net, before, scores;
  let state = 'alive';                               // alive, felled, or barren once the weights are gone too
  let checkpoint = null, atFelling = null;
  let running = true, speed = 10, rate = 0.003, mode = 'activation', fieldMode = 'decision';
  let input = { x: [0.46, 0.14], label: 0 }, chosen = { l: 1, i: 0 }, hover = null, row = -1;
  let losses = [], history = [], lastNorm = 0, normBefore = 0;

  // The shape of the network in the tree, and everything sized by it.
  let sizes, last, offsets, neurons, tree, strength, focus, prior, field, planted = '';
  let names = ['A', 'B'], shown = 1;                 // outputs, and the one that the ground and the lime colour stand for
  let space = { lo: [-1.78, -1.78], hi: [1.78, 1.78], axes: [0, 1] }; // the inputs' ranges, and the two that span the ground
  const camera = new Camera();
  let renderer = null;
  try { renderer = new Renderer($('tree'), Tree.wood(5), GRID); } catch (e) {
    console.error(e);
    note('This browser cannot draw the tree: it needs WebGL 2. The network still works.', 1e9);
  }
  function reshape(like, options) {
    const key = JSON.stringify([like.sizes, !guest, guest && guest.title]);
    hover = null; $('tip').hidden = true; history = [];
    if (key === planted && !guest) return;
    planted = key;
    sizes = like.sizes.slice(); last = sizes.length - 1;
    offsets = sizes.map((_, l) => sizes.slice(0, l).reduce((s, n) => s + n, 0));
    neurons = offsets[last] + sizes[last];
    tree = Tree.build(sizes, 11, options);
    strength = new Float32Array(tree.slots); focus = new Float32Array(tree.slots).fill(1);
    prior = sizes.map(n => new Float64Array(n));     // activations for this input before the last update
    // Large networks answer slowly, so their ground is sampled at fewer points.
    const side = net.connections > 6e5 ? GRID / 4 : net.connections > 1.5e5 ? GRID / 2 : GRID;
    const slices = !options.picture && neurons <= 2000 && side === GRID;
    field = { margin: new Float32Array(GRID * GRID), next: new Float32Array(GRID * GRID), cells: slices ? new Float32Array(neurons * GRID * GRID) : null, low: 0, high: 1, stale: true, at: 0, from: 0, side, x: null };
    chosen = { l: 1, i: 0 };
    if (renderer) renderer.plant(tree, options.points);
    text('shape', guest ? `${guest.title}: ${sizes.join('-')}` : `${last - 1} hidden layers, ${neurons} neurons, ${count(net ? net.connections : like.connections)} connections`);
  }

  const className = c => guest ? guest.classes ? names[c] : sizes[last] === 1 ? 'Output' : `Output ${c}` : `Class ${names[c]}`;
  const inputName = i => guest && guest.inputs ? guest.inputs[i] : guest && guest.picture ? `Pixel ${i % guest.picture.w + 1}, ${Math.floor(i / guest.picture.w) + 1}` : `x${i + 1}`;
  const layerName = l => l === 0 ? 'Input' : l === last ? 'Output' : `Hidden ${l}`;
  const neuronName = (l, i) => l === 0 ? guest ? inputName(i) : `Input x${i + 1}` : l === last ? className(i) : `Hidden ${l}, neuron ${i + 1}`;
  const certain = () => net.out !== 'linear';        // outputs are probabilities
  const sure = p => p > 0.9995 && p < 1 ? 'over 99.9% sure' : `${(100 * p).toFixed(1)}% sure`;
  const value = v => certain() ? v.toFixed(3) : short(v);

  // ---- input space and the ground ------------------------------------------
  // The ground runs from −1 to 1 both ways: the first axis to the right, the
  // second away from the front.
  const unit = (i, v) => i === null ? 0 : (v - space.lo[i]) / (space.hi[i] - space.lo[i]) * 2 - 1;
  const real = (i, u) => space.lo[i] + (u + 1) / 2 * (space.hi[i] - space.lo[i]);
  const spot = (x, at = 0) => space.axes.map(i => unit(i, i === null ? 0 : x[at + i]));
  const onGround = ([u, v]) => [u * FIELD, -v * FIELD];
  function heightAt(x, z) {                          // the landscape as drawn, for things that stand on it
    const f = renderer ? renderer.field : field.margin, at = v => clamp((v / FIELD + 1) / 2 * GRID - 0.5, 0, GRID - 1.001);
    const q = at(x), r = at(z), i = Math.floor(q), j = Math.floor(r), u = q - i, v = r - j, c = j * GRID + i;
    const m = (f[c] * (1 - u) + f[c + 1] * u) * (1 - v) + (f[c + GRID] * (1 - u) + f[c + GRID + 1] * u) * v;
    return Tree.GROUND + 34 * Math.tanh(m * 0.22);
  }
  function scatter() {                               // the data points on the ground
    if (!renderer) return;
    if (!data || tree.picture) { renderer.setEmbers(new Float32Array(0)); return; }
    const xz = new Float32Array(data.count * 2);
    for (let p = 0; p < data.count; p++) xz.set(onGround(spot(data.x, p * sizes[0])), p * 2);
    renderer.setEmbers(xz);
  }
  let fed = '';
  function feed() {                                  // threads from the observed point to the inputs it sets
    if (!renderer || tree.picture || !tree.roots.length) return;
    const [x, z] = onGround(spot(input.x)), y = heightAt(x, z) + 6, key = [planted, x.toFixed(1), y.toFixed(1), z.toFixed(1), space.axes].join();
    if (key !== fed) { fed = key; renderer.setFeed(Tree.feed(tree, [x, y, z], space.axes)); }
  }

  // ---- training ----------------------------------------------------------
  function observe() {
    if (!guest) { before.forward(input.x); before.a.forEach((a, l) => prior[l].set(a)); }
    net.forward(input.x);
    if (!guest) net.backward(input.label);
  }
  function remember() {
    if (guest) return;
    const r = new Float32Array(neurons);
    net.a.forEach((a, l) => r.set(a, offsets[l]));
    history.push(r);
    if (history.length > HISTORY) history.shift();
  }
  function train() {
    if (guest) return;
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
  function adopt(next, points) {                     // makes a learning network the live one
    const strangers = !!guest;
    leave(); data = points;
    net = next;
    if (strangers) planted = '';
    reshape(net, { labels: Array.from(data.y), points: data.count }); scatter();
    before = new Learner(net.seed, net.sizes);
    net.w.forEach((w, l) => before.w[l].set(w.map((v, k) => v - net.dw[l][k])));
    net.b.forEach((b, l) => before.b[l].set(b.map((v, k) => v - net.db[l][k])));
    scores = net.evaluate(data);
    observe();
    field.stale = true; dirty = true;
  }
  function plant(kind, seed, noise, shape) {
    const points = dataset(kind, seed + 6, noise);
    losses = []; lastNorm = normBefore = 0;
    adopt(new Learner(seed, shape), points);
    losses.push([0, scores.loss, scores.validation]);
    setInput(input.x);
    state = 'alive'; grow();
  }
  function setInput(x) {                             // x: one number per input
    x = Float64Array.from(x, (v, i) => clamp(Number.isFinite(v) ? v : 0, space.lo[i], space.hi[i]));
    let label = 0, nearest = Infinity;               // the label comes from the closest data point
    if (!guest) for (let p = 0; p < data.count; p++) {
      const d = (data.x[p * 2] - x[0]) ** 2 + (data.x[p * 2 + 1] - x[1]) ** 2;
      if (d < nearest) { nearest = d; label = data.y[p]; }
    }
    input = { x, label }; row = -1;
    history = []; observe(); remember(); dirty = true;
    if (!guest) return;
    if (tree.picture) shown = net.answer;
    if (tree.picture || sizes[0] > 2) field.stale = true;
  }
  function lookAt(u, v) {                            // sets the two inputs that span the ground
    const x = Array.from(input.x);
    [u, v].forEach((t, k) => { const i = space.axes[k]; if (i !== null) x[i] = real(i, clamp(t, -1, 1)); });
    setInput(x);
  }
  function takeRow(p) {
    const x = data.x.subarray(p * sizes[0], (p + 1) * sizes[0]);
    setInput(x); row = p; drawField();
  }

  // ---- checkpoints -------------------------------------------------------
  const snapshot = () => JSON.stringify({ ...net.checkpoint(), data: { kind: data.kind, seed: data.seed, noise: data.noise }, losses, norms: [lastNorm, normBefore] });
  function save() {
    checkpoint = snapshot();
    try { localStorage.setItem(KEY, checkpoint); } catch { /* private mode: it lives as long as the page */ }
  }
  function restore(json) {
    const c = JSON.parse(json), next = Learner.restore(c);
    if (!c.data || !Number.isFinite(c.data.seed) || !Number.isFinite(c.data.noise)) throw new Error('This checkpoint does not say what it was trained on.');
    const points = dataset(c.data.kind || 'moons', c.data.seed, c.data.noise);
    losses = Array.isArray(c.losses) ? c.losses.filter(r => Array.isArray(r) && r.length === 3 && r.every(Number.isFinite)) : [];
    [lastNorm, normBefore] = Array.isArray(c.norms) && c.norms.every(Number.isFinite) ? c.norms : [0, 0];
    adopt(next, points);
    if (!losses.length) losses.push([net.step, scores.loss, scores.validation]);
    setInput(input.x);
    $('set').value = data.kind; $('hidden').value = net.sizes.slice(1, -1).join(', ');
    state = 'alive'; grow(); controls();
  }
  function fell() {
    if (state !== 'alive' || guest) return;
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
      note(`Grown back from ${count(net.parameters)} parameters. Largest difference across ${data.count} predictions: ${worst === 0 ? '0' : small(worst)}`, 7000);
      atFelling = null;
    }
  }
  function remove() {
    checkpoint = null;
    try { localStorage.removeItem(KEY); } catch { /* nothing was stored */ }
    if (state === 'felled') state = 'barren'; else note('checkpoints/ is empty. The living tree still holds its weights.');
    controls();
  }

  // ---- guests ------------------------------------------------------------------
  function leave() {                                 // the page goes back to showing our own tree
    if (!guest) return;
    guest = null; names = ['A', 'B']; shown = 1; input = { x: [0.46, 0.14], label: 0 };
    space = { lo: [-1.78, -1.78], hi: [1.78, 1.78], axes: [0, 1] };
    document.body.classList.remove('guest'); setMode('activation'); setFieldMode('decision'); resize();
  }
  function welcome(g) {
    if (!guest) resting = state === 'alive' ? snapshot() : checkpoint;
    guest = g; net = g.net; state = 'alive'; atFelling = null;
    const n = net.sizes[0], outputs = net.sizes[net.sizes.length - 1];
    names = g.classes || Array.from({ length: outputs }, (_, c) => String(c));
    space = { lo: g.lo, hi: g.hi, axes: [0, n > 1 ? 1 : null] };
    data = g.data;
    if (data) {
      scores = net.evaluate(data);
      if (!data.labelled) {                          // without classes, a leaf goes where the network puts it
        for (let p = 0; p < data.count; p++) { net.forward(data.x, p * n); data.y[p] = outputs === 1 ? (net.a[net.a.length - 1][0] > 0.5 ? 1 : 0) : net.answer; }
        scores = net.evaluate(data);
      }
    }
    if (n > 2 && !g.picture) {                       // the ground starts with the two inputs that weigh most
      const weigh = i => { let s = 0; for (let j = 0; j < net.sizes[1]; j++) s += Math.abs(net.w[0][j * n + i]); return s * (g.lo[i] === g.hi[i] ? 0 : data ? g.hi[i] - g.lo[i] : 1); };
      const [a, b] = Array.from({ length: n }, (_, i) => [weigh(i), i]).sort((p, q) => q[0] - p[0]);
      space.axes = [Math.min(a[1], b[1]), Math.max(a[1], b[1])];
    }
    document.body.classList.add('guest'); setMode('activation'); setFieldMode('decision');
    planted = '';
    const leaves = data && certain();
    reshape(net, { w: net.w, picture: g.picture, points: data ? data.count : 0, labels: leaves ? Array.from(data.y, y => outputs === 1 ? 0 : y) : [] });
    scatter();
    setInput(g.lo.map((lo, i) => g.picture ? lo : (lo + g.hi[i]) / 2));
    if (data) takeRow(0);
    shown = net.answer;
    furnish(); point(null); resize();
    state = 'alive'; field.stale = true; grow();
    camera.home(); zoomed();
  }
  // What a guest needs in the side panel.
  function furnish() {
    const n = sizes[0], slice = !guest.picture, options = (list, on) => list.map(([v, s]) => `<option value="${v}"${v === on ? ' selected' : ''}>${esc(s)}</option>`).join('');
    $('axes').hidden = !slice || (n < 3 && sizes[last] < 2); $('draw').hidden = slice; document.body.classList.toggle('picture', !slice); erasing(false); $('outputs-part').hidden = sizes[last] < 2;
    document.querySelector('.scale').classList.toggle('ink', !slice); $('errors-row').hidden = !data || !data.labelled || !certain();
    text('field-title', guest.picture ? 'Picture' : certain() ? 'Decision field' : n > 1 ? 'Output over two inputs' : 'Output over the input');
    if (slice) {
      const inputs = Array.from({ length: n }, (_, i) => [i, inputName(i)]);
      $('axis-x').innerHTML = options(inputs, space.axes[0]); $('axis-y').innerHTML = n > 1 ? options(inputs, space.axes[1]) : '<option>Nothing</option>';
      $('axis-x').disabled = $('axis-y').disabled = n < 3;
      $('shown').innerHTML = options(names.map((_, c) => [c, className(c)]), shown); $('shown').disabled = sizes[last] < 2;
    }
    $('inputs-part').hidden = !data && guest.picture; $('points-row').hidden = !data;
    $('paste-row').hidden = !slice || n <= 24; text('paste-count', String(n));
    const sliders = $('sliders'); sliders.innerHTML = '';
    if (slice && n <= 24) for (let i = 0; i < n; i++) {
      const label = document.createElement('label'), name = document.createElement('span'), range = document.createElement('input'), out = document.createElement('output');
      name.textContent = name.title = inputName(i);
      Object.assign(range, { type: 'range', min: space.lo[i], max: space.hi[i], step: 'any' });
      range.addEventListener('input', () => { const x = Array.from(input.x); x[i] = Number(range.value); setInput(x); drawField(); });
      label.append(name, range, out); sliders.append(label);
    }
    $('outputs').innerHTML = '';
  }

  // ---- strengths: what the light shows ------------------------------------
  function edgeValue({ l, i, k }) {
    return mode === 'activation' ? net.w[l][k] * net.a[l][i] : mode === 'weight' ? net.w[l][k] : mode === 'gradient' ? net.gw[l][k] : net.dw[l][k];
  }
  function measure() {
    // Each gap is scaled to its own strongest connections, so quiet layers stay visible.
    tree.layers.forEach(([from, to]) => {
      const raw = new Float64Array(to - from);
      for (let e = from; e < to; e++) raw[e - from] = Math.abs(edgeValue(tree.edges[e]));
      raw.sort();
      const top = raw[Math.floor(raw.length * 0.965)] || raw[raw.length - 1] || 1;
      for (let e = from; e < to; e++) strength[e] = clamp(edgeValue(tree.edges[e]) / top, -1, 1);
    });
    // Limbs: the shown class is lime and the others teal, and the brightness is
    // what each neuron adds. A guest's crowns also dim with their probability.
    const at = tree.edges.length, tops = new Float64Array(sizes[last]);
    const raw = tree.limbs.map(b => { const v = Math.abs(edgeValue({ l: last - 1, i: b.j, k: b.k })); tops[b.c] = Math.max(tops[b.c], v); return v; });
    raw.forEach((v, n) => {
      const { c } = tree.limbs[n], much = guest && mode === 'activation' && certain() ? 0.22 + 0.78 * net.a[last][c] : 1;
      strength[at + n] = (c === shown ? 1 : -1) * much * (guest || net.step || v ? 0.16 + 0.84 * v / (tops[c] || 1) : 0);
    });
    const root = tree.roots.map(({ i }) => {
      if (mode === 'activation') return guest ? unit(i, input.x[i]) : net.a[0][i];
      const W = mode === 'gradient' ? net.gw[0] : mode === 'weight' ? net.w[0] : net.dw[0];
      let s = 0;
      for (let j = 0; j < sizes[1]; j++) s += mode === 'weight' ? Math.abs(W[j * sizes[0] + i]) : W[j * sizes[0] + i];
      return s;
    });
    const top = Math.max(...root.map(Math.abs)) || 1;
    root.forEach((v, n) => { strength[at + raw.length + n] = v ? Math.sign(v) * (0.35 + 0.65 * Math.abs(v) / top) : 0; });
  }

  function focusOf(slot) {
    if (!hover || hover.leaf !== undefined) return 1;
    if (hover.edge !== undefined) return slot === hover.edge ? 3.2 : 0.16;
    const { l, i } = hover, e = tree.edges[slot];
    if (e) return (e.l === l && e.i === i) || (e.l === l - 1 && e.j === i) ? 1.7 : 0.05;
    const b = tree.limbs[slot - tree.edges.length];
    if (b) return (l === last && b.c === i) || (l === last - 1 && b.j === i) ? 1.4 : 0.06;
    return l === 0 && tree.roots[slot - tree.edges.length - tree.limbs.length].i === i ? 1.4 : 0.06;
  }

  // ---- the camera ----------------------------------------------------------
  const view = { w: 1, h: 1 };
  let turning = !still.matches;                      // it circles slowly until someone takes hold of it
  const phone = () => view.w < 620;
  const narrow = matchMedia('(max-width: 860px)');
  function turn(on) { turning = on; $('turn').setAttribute('aria-pressed', on); dirty = true; }
  function resize() { camera.resize(view.w, view.h, narrow.matches ? { top: guest ? 96 : 146, bottom: phone() ? 236 : 256 } : { top: 12, bottom: 62 }); zoomed(); }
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
    const headEnd = guest ? 128 : 172, taken = (x, y) => (x < 330 && y < headEnd) || y > view.h - 98 || (x > view.w - 350 && y < 104);
    const inside = camera.now.dist < 700 && camera.now.pitch < -0.4, above = camera.now.pitch > 1;
    let lastLabel = -99;
    if (!phone() && !inside && !above) for (const n of tree.labels) { // beside the trunk, whichever way it is turned
      const s = camera.project(n.at.map((v, k) => v - camera.right[k] * (n.r + 34)));
      if (s.depth > 60 && s.x > 74 && !taken(s.x - 40, s.y) && Math.abs(s.y - lastLabel) > 13) { lastLabel = s.y; say(n.text, s.x, s.y + 4, '#b6bfab', 'right'); }
    }
    const out = net.a[last];
    if (!inside) {                                   // the crowns, the strongest first, as many as fit
      const order = names.map((_, c) => c).sort((a, b) => (b === shown) - (a === shown) || out[b] - out[a]), placed = [];
      for (const c of names.length > 10 ? order.slice(0, 6) : order) {
        const s = camera.project(tree.crowns[c]);
        if (s.depth < 60 || s.x < 20 || s.x > view.w - 20 || s.y < 0 || s.y > view.h) continue;
        let y = s.y;
        if (!phone() && (taken(s.x - 30, y - 12) || taken(s.x + 34, y - 12)) && y < headEnd) y = s.x < 330 ? headEnd + 14 : 124; // below the title or the buttons
        if (placed.some(p => Math.abs(p[0] - s.x) < 62 && Math.abs(p[1] - y) < 36)) continue;
        placed.push([s.x, y]);
        say(className(c), s.x, y, c === shown ? '#dcf04a' : '#7fe0c6', 'center', 16);
        say(value(out[c]), s.x, y + 17, '#b6bfab', 'center');
      }
    }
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
    if (state === 'alive' && running && !guest) {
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
      for (let l = 0, n = 0; l <= last; l++) for (let i = 0; i < sizes[l]; i++, n++) {
        const near = !hover || hover.l === undefined ? 1 : hover.l === l && hover.i === i ? 1.6 : Math.abs(hover.l - l) === 1 ? 1 : 0.35;
        // Pixels show their value; inputs of other kinds are as bright as they are far from the middle.
        if (state === 'alive') r.nodeState[n * 2] = l === 0 && guest ? (tree.picture ? (unit(i, input.x[i]) + 1) / 2 : Math.abs(unit(i, input.x[i]))) : Math.min(1, Math.abs(net.a[l][i]) ** 0.7);
        r.nodeState[n * 2 + 1] = l === 0 && tree.picture && !hover ? 0.12 + 0.88 * r.nodeState[n * 2] : near;
      }
      const points = data ? data.count : 0, sorted = certain();
      if (state === 'alive') for (let p = 0; p < points; p++) {
        const lime = sizes[last] === 1 ? data.y[p] : data.y[p] === shown, bright = sorted ? scores.p[p] : 0.6, o = p * 4, was = Math.abs(r.pointState[o]);
        r.pointState[o] = (lime || !sorted ? 1 : -1) * Math.max(0.002, was + (bright - was) * (quick ? 1 : 0.12));
        r.pointState[o + 1] = sorted ? scores.wrong[p] : 0; r.pointState[o + 2] = data.train[p];
      }
      for (let p = 0; p < points; p++) r.pointState[p * 4 + 3] = p === leaf || (leaf === undefined && p === row) ? 2.4 : hover && leaf === undefined ? 0.45 : 1;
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
    if (field.from || (field.stale && now - field.at > (guest ? 60 : 280))) { if (solveField()) { field.at = now; drawField(); dirty = true; if (hover) tip(); return; } }
    dirty = false;
    if (pending) { pending = false; point(find(pointer.x, pointer.y)); }
  }
  let due = 0;
  function measureAll() { if (state === 'alive' && tree) measure(); }

  // ---- the decision field ---------------------------------------------------
  // Returns whether it is done. A large guest takes several frames.
  function solveField() {
    if (tree.picture) { solvePicture(); field.stale = false; return true; }
    const start = performance.now(), side = field.side, size = side * side, m = field.next, [a, b] = space.axes;
    if (!field.from) { field.stale = false; field.x = Float64Array.from(input.x); } // whatever changes from here on asks for another round
    const x = field.x, pace = net.connections > 20000 ? 1 : 16;
    let c = field.from;
    for (; c < size; c++) {
      if (guest && c % pace === 0 && c > field.from && performance.now() - start > 9) break;
      const q = c % side, r = (c - q) / side;
      if (a !== null) x[a] = real(a, 2 * (q + 0.5) / side - 1);
      if (b !== null) x[b] = real(b, 1 - 2 * (r + 0.5) / side);
      net.forward(x);
      m[c] = clamp(net.odds(shown) || 0, -2000, 2000); // what the ground's texture can hold
      if (field.cells) for (let l = 0, n = 0; l <= last; l++) for (let i = 0; i < sizes[l]; i++, n++) field.cells[n * size + c] = net.a[l][i];
    }
    observe();                                       // leave the network looking at the observed input
    field.from = c < size ? c : 0;
    if (c < size) return false;
    if (side < GRID) widen(m, side);
    if (!certain()) {                                // plain values: the middle of their range is level ground
      field.low = Infinity; field.high = -Infinity;
      for (const v of m) { field.low = Math.min(field.low, v); field.high = Math.max(field.high, v); }
      const middle = (field.low + field.high) / 2, half = (field.high - field.low) / 2 || 1;
      for (let k = 0; k < m.length; k++) m[k] = (m[k] - middle) / half * 6;
    }
    field.margin.set(m);
    legend();
    if (guest) return true;
    // Mean slope of the log-odds over the cells that the boundary crosses.
    const step = (space.hi[0] - space.lo[0]) / GRID;
    let sum = 0, n = 0;
    for (let r = 0; r < GRID - 1; r++) for (let q = 0; q < GRID - 1; q++) {
      const k = r * GRID + q, right = m[k + 1], down = m[k + GRID];
      if (m[k] > 0 !== right > 0 || m[k] > 0 !== down > 0) { sum += Math.hypot(right - m[k], down - m[k]) / step; n++; }
    }
    text('sharp', state === 'alive' && n ? (sum / n).toFixed(2) : '–');
    return true;
  }
  function widen(m, side) {                          // fills the whole grid from a coarser one
    const from = m.slice(0, side * side), at = v => clamp((v + 0.5) * side / GRID - 0.5, 0, side - 1.001);
    for (let c = 0; c < GRID * GRID; c++) {
      const q = at(c % GRID), r = at(Math.floor(c / GRID)), i = Math.floor(q), j = Math.floor(r), u = q - i, v = r - j, k = j * side + i;
      m[c] = (from[k] * (1 - u) + from[k + 1] * u) * (1 - v) + (from[k + side] * (1 - u) + from[k + side + 1] * u) * v;
    }
  }
  function solvePicture() {                          // the picture itself, in relief
    const { w, h } = tree.picture, side = Math.max(w, h), at = (r, q) => r < 0 || q < 0 || r >= h || q >= w ? 0 : (unit(r * w + q, input.x[r * w + q]) + 1) / 2;
    for (let c = 0; c < GRID * GRID; c++) {
      const q = ((2 * (c % GRID + 0.5) / GRID - 1) / PLATE * side + w) / 2 - 0.5, r = ((2 * (Math.floor(c / GRID) + 0.5) / GRID - 1) / PLATE * side + h) / 2 - 0.5;
      const i = Math.floor(q), j = Math.floor(r), u = q - i, v = r - j;
      field.margin[c] = ((at(j, i) * (1 - u) + at(j, i + 1) * u) * (1 - v) + (at(j + 1, i) * (1 - u) + at(j + 1, i + 1) * u) * v - 0.35) * 12;
    }
    legend();
  }
  const shade = (v, out, o) => {                     // −1 teal, 0 near black, +1 lime
    const to = v > 0 ? LIME : TEAL, t = Math.abs(v) ** 0.8 * 0.4;
    for (let k = 0; k < 3; k++) out[o + k] = DARK[k] + (to[k] - DARK[k]) * t;
    out[o + 3] = 255;
  };
  const cell = document.createElement('canvas'); cell.width = cell.height = GRID;
  const cellG = cell.getContext('2d'), image = cellG.createImageData(GRID, GRID);
  function pixels(g, size, w, h, at) {               // a picture, from a function of the pixel to −1..1 or a colour
    const s = size / Math.max(w, h), x = (size - w * s) / 2, y = (size - h * s) / 2, c = [0, 0, 0, 0];
    g.fillStyle = '#050805'; g.fillRect(0, 0, size, size);
    for (let k = 0; k < w * h; k++) { shade(at(k), c, 0); g.fillStyle = `rgb(${c[0]} ${c[1]} ${c[2]})`; g.fillRect(x + k % w * s, y + Math.floor(k / w) * s, s + 0.3, s + 0.3); }
  }
  const peak = (l, i) => {                           // how far a neuron's response goes, for its colours
    if (l === last ? certain() : ['tanh', 'sigmoid'].includes(net.act) && l > 0) return 1;
    let top = 1e-9; const from = (offsets[l] + i) * GRID * GRID;
    for (let c = 0; c < GRID * GRID; c++) top = Math.max(top, Math.abs(field.cells[from + c]));
    return top;
  };
  // Draws a neuron's response, or the decision when l is null. Over a picture there
  // is no plane of inputs, so there the weights of the first layer speak instead.
  function paint(g, size, l, i) {
    if (tree.picture) {
      const { w, h } = tree.picture;
      if (l === 1) {
        const from = i * w * h; let top = 1e-9;
        for (let k = 0; k < w * h; k++) top = Math.max(top, Math.abs(net.w[0][from + k]));
        pixels(g, size, w, h, k => net.w[0][from + k] / top * 2);
      } else pixels(g, size, w, h, k => (unit(k, input.x[k]) + 1) * 1.35);
      return true;
    }
    if (l !== null && !field.cells) return false;
    if (l === null && !certain()) for (let c = 0; c < GRID * GRID; c++) shade(clamp(field.margin[c] / 6, -1, 1), image.data, c * 4);
    else {
      const from = l === null ? offsets[last] + shown : offsets[l] + i, share = (l === null || l === last) && certain(), wide = share ? 1 : peak(l, i);
      if (!field.cells) for (let c = 0; c < GRID * GRID; c++) shade(Math.tanh(field.margin[c] / 2), image.data, c * 4);
      else for (let c = 0; c < GRID * GRID; c++) { const v = field.cells[from * GRID * GRID + c]; shade(share ? 2 * v - 1 : clamp(v / wide, -1, 1), image.data, c * 4); }
    }
    cellG.putImageData(image, 0, 0);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(cell, 0, 0, size, size);
    return true;
  }
  function legend() {
    const d = fieldMode === 'decision', p = tree.picture;
    if (p) {
      const first = chosen.l === 1;
      text('low', d || !first ? short(space.lo[0]) : 'against'); text('high', d || !first ? short(space.hi[0]) : 'for');
      text('field-say', d ? 'Draw here, or on the ground around the tree.' : first ? 'The weights of this neuron: lime pixels excite it, teal ones hold it back.' : 'Choose a neuron of the first hidden layer to see which pixels it looks for.');
      return;
    }
    if (d) { const c = guest ? className(shown) : names[shown]; text('low', certain() ? `P(${c}) = 0` : short(field.low)); text('high', certain() ? `P(${c}) = 1` : short(field.high)); } else {
      const top = field.cells ? peak(chosen.l, chosen.i) : 1, one = chosen.l === last && certain();
      text('low', one ? 'a = 0' : `a = −${short(top)}`); text('high', `a = ${one ? '1' : '+' + short(top)}`);
    }
    text('field-say', !guest ? 'Circles train, squares validate, rings mark errors. Click to set an input.'
      : !d && !field.cells ? 'This network is too large to map each neuron over the inputs.'
      : (sizes[0] > 2 ? `The other ${sizes[0] - 2} inputs stay as observed.${data ? ' Points are placed by these two alone.' : ''}` : 'Click to set an input.') + (field.side < GRID ? ` Sampled at ${field.side} × ${field.side} points, because the network is large.` : ''));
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
    const g = c.getContext('2d'), X = u => (u + 1) / 2 * size, Y = v => (1 - v) / 2 * size;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!(fieldMode === 'neuron' ? paint(g, size, chosen.l, chosen.i) : paint(g, size, null))) { g.fillStyle = '#090d09'; g.fillRect(0, 0, size, size); }
    if (tree.picture) return;
    g.strokeStyle = 'rgba(236,238,221,.8)'; g.lineWidth = 1.5;
    if (state === 'alive' && certain()) contour(g, size);
    const r = Math.max(1.3, size / 190), n = sizes[0];
    if (data) for (let p = 0; p < data.count; p++) {
      const s = spot(data.x, p * n), x = X(s[0]), y = Y(s[1]);
      g.fillStyle = !certain() || (sizes[last] === 1 ? data.y[p] : data.y[p] === shown) ? '#d3ea3c' : '#4fd0ae';
      if (data.train[p]) { g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); } else g.fillRect(x - r, y - r, 2 * r, 2 * r);
      if (state === 'alive' && certain() && scores.wrong[p]) { g.strokeStyle = '#ffffff'; g.lineWidth = 1.2; g.beginPath(); g.arc(x, y, r + 3, 0, 7); g.stroke(); }
    }
    const s = spot(input.x), x = X(s[0]), y = Y(s[1]);
    g.lineWidth = 4; g.strokeStyle = '#050805'; g.beginPath(); g.arc(x, y, r + 4.5, 0, 7); g.stroke();
    g.lineWidth = 2; g.strokeStyle = '#fff'; g.beginPath(); g.arc(x, y, r + 4.5, 0, 7); g.stroke();
  }

  // ---- words and numbers -----------------------------------------------------
  function facts(l, i) {
    let moved = 0;
    if (guest) return { a: net.a[l][i], z: net.z[l][i], b: l ? net.b[l - 1][i] : 0 };
    if (l > 0) {
      const n = sizes[l - 1];
      for (let k = 0; k < n; k++) moved += net.dw[l - 1][i * n + k] ** 2;
      moved = Math.sqrt(moved + net.db[l - 1][i] ** 2);
    }
    return { a: net.a[l][i], before: prior[l][i], z: net.z[l][i], b: l ? net.b[l - 1][i] : 0, delta: net.delta[l][i], moved };
  }
  const list = rows => rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
  function refresh() {
    const alive = state === 'alive', { l, i } = chosen, f = facts(l, i);
    if (guest) refreshGuest(); else $('observing').innerHTML = `Observing x<sub>1</sub> ${input.x[0].toFixed(3).replace('-', '−')}, x<sub>2</sub> ${input.x[1].toFixed(3).replace('-', '−')}, class ${names[input.label]}`;
    if (!guest) {
      text('step', alive ? net.step.toLocaleString('en') : '–');
      text('loss', alive ? scores.loss.toFixed(4) : '–');
      text('validation', alive ? `validation ${scores.validation.toFixed(4)}` : '');
      text('norm', alive && lastNorm ? lastNorm.toFixed(4) : '–');
      text('trend', alive && lastNorm && normBefore ? (lastNorm < normBefore ? 'falling' : 'rising') : '');
    }
    text('errors', alive && data ? `${scores.errors}/${data.count}` : '–');

    text('name', neuronName(l, i));
    $('value').children[0].textContent = alive ? signed(f.a, 5) : '–';
    const act = ACT_NAMES[net.act], end = { softmax: 'softmax', sigmoid: 'sigmoid', linear: 'plain value' }[net.out];
    $('value').children[1].textContent = l === 0 ? 'input' : l === last ? end : act;
    $('formula').innerHTML = l === 0 ? 'Read straight from the observed input' : l === last ? net.out === 'softmax' ? 'a = softmax(z), the class probability' : net.out === 'sigmoid' ? 'a = sigmoid(z), a probability' : 'a = Σ w<sub>i</sub> a<sub>i</sub> + b' : `a = ${act}(Σ w<sub>i</sub> a<sub>i</sub> + b)`;
    if (guest) {
      let best = null;                               // the connection that says most, for this input
      if (l) for (let k = 0, n = sizes[l - 1]; k < n; k++) { const v = net.w[l - 1][i * n + k] * net.a[l - 1][k]; if (!best || Math.abs(v) > Math.abs(best[1])) best = [k, v]; }
      $('facts').innerHTML = l ? list([['Preactivation z', signed(f.z, 5)], ['Bias b', signed(f.b, 5)], ['Strongest signal', signed(best[1])], ['It comes from', esc(neuronName(l - 1, best[0]))]]) : '';
      text('meaning', '');
      return;
    }
    $('facts').innerHTML = !alive ? '' : list([
      ['Before, same input', signed(f.before, 5)], ['Change Δa', small(f.a - f.before)],
      ...(l ? [['Preactivation z', signed(f.z, 5)], ['Bias b', signed(f.b, 5)]] : []),
      ['Loss gradient δ', small(f.delta)], ...(l ? [['Parameter change ‖Δθ‖₂', small(f.moved)]] : []),
    ]);
    text('meaning', alive ? 'δ = ∂CE/∂z for the observed input' : 'Nothing to measure without weights.');
    drawSpark(); drawChart();
  }
  function refreshGuest() {
    const out = net.a[last], best = net.answer, outputs = sizes[last];
    text('observing', certain() ? outputs === 1 ? `Says ${value(out[0])}` : `Says ${className(best)}, ${sure(out[best])}` : outputs === 1 ? `Says ${value(out[0])}` : `Largest: ${className(best)}, ${value(out[best])}`);
    text('answer', outputs === 1 ? value(out[0]) : className(best)); text('answer-say', outputs === 1 ? '' : certain() ? sure(out[best]) : value(out[best]));
    const all = net.connections, drawn = tree.edges.length;
    text('count', count(all)); text('drawn', drawn < all ? `strongest ${count(drawn)} drawn` : 'all drawn');
    text('count-neurons', count(neurons)); text('count-layers', `${last - 1} hidden ${last === 2 ? 'layer' : 'layers'}`);
    // The outputs: all of them in order, or the strongest dozen.
    const order = Array.from(out, (_, c) => c), box = $('outputs');
    if (outputs > 12) { order.sort((a, b) => out[b] - out[a]); order.length = 12; }
    const top = certain() ? 1 : Math.max(...order.map(c => Math.abs(out[c]))) || 1;
    if (box.children.length !== order.length) box.innerHTML = order.map(() => '<button type="button"><span></span><i></i><b></b></button>').join('');
    order.forEach((c, k) => {
      const b = box.children[k]; b.dataset.c = c; b.setAttribute('aria-pressed', c === shown);
      b.children[0].textContent = b.title = className(c); b.children[1].style.width = `${100 * Math.abs(out[c]) / top}%`; b.children[2].textContent = value(out[c]);
    });
    if (data) text('point-say', row < 0 ? `${count(data.count)} data points` : `Point ${row + 1} of ${count(data.count)}${data.labelled && certain() ? `: ${outputs === 1 ? data.y[row] : className(data.y[row])}` : ''}`);
    [...$('sliders').children].forEach((label, i) => { if (document.activeElement !== label.children[1]) label.children[1].value = input.x[i]; label.children[2].textContent = short(input.x[i]); });
    if (document.activeElement !== $('paste')) $('paste').value = sizes[0] > 24 && !tree.picture ? Array.from(input.x, v => +v.toPrecision(6)).join(', ') : '';
  }

  function drawSpark() {
    const svg = $('spark'), w = svg.clientWidth, h = 44, at = offsets[chosen.l] + chosen.i;
    if (!w || guest) return;
    const v = history.map(r => r[at]), lo = Math.min(...v), hi = Math.max(...v), room = Math.max(hi - lo, 1e-4);
    svg.innerHTML = v.length < 2 ? '' : `<path fill="none" stroke="#c9cfba" stroke-width="1.5" d="M${v.map((y, k) =>
      `${(k / (v.length - 1) * w).toFixed(1)} ${(h - 5 - (y - lo + (room - hi + lo) / 2) / room * (h - 10)).toFixed(1)}`).join('L')}"/>`;
  }

  let cross = null;                                   // pointer position on the loss chart
  function drawChart() {
    const svg = $('chart'), w = svg.clientWidth, h = 150, L = 38, R = 8, T = 22, B = 20;
    if (!w || guest || !losses.length) return;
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
    const fine = tree.edges.length > 2000 ? 2 : 1;
    for (let e = 0; e < tree.edges.length; e++) {
      if (Math.abs(strength[e]) < 0.05) continue;    // too faint to see is too faint to point at
      const { p } = tree.edges[e];
      for (let k = 1; k < 20; k += fine) consider(camera.project(Tree.point(p, k / 20)), 7 * (0.55 + 0.6 * Math.abs(strength[e])), { edge: e });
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
      const e = tree.edges[hover.edge], w = net.w[e.l][e.k];
      box.innerHTML = `<span>${esc(neuronName(e.l, e.i))} to ${e.l + 1 === last ? esc(guest ? className(e.j) : 'class ' + names[e.j]) : `${layerName(e.l + 1).toLowerCase()}, neuron ${e.j + 1}`}</span><b>w = ${signed(w)}</b>
        <dl class="list">${list([['Signal w · a', signed(w * net.a[e.l][e.i])], ...(guest ? [] : [['Gradient', small(net.gw[e.l][e.k])], ['Last change Δw', small(net.dw[e.l][e.k])]])])}</dl>`;
    } else if (hover.leaf !== undefined) {
      const n = hover.leaf, c = data.y[n], one = sizes[last] === 1, name = one ? `${className(0)} ${c}` : className(c), at = n * sizes[0];
      const where = sizes[0] === 2 ? [[guest ? `${esc(inputName(0))}, ${esc(inputName(1))}` : 'x<sub>1</sub>, x<sub>2</sub>', `${data.x[at].toFixed(2)}, ${data.x[at + 1].toFixed(2)}`.replaceAll('-', '−')]] : [];
      box.innerHTML = `<span>Data point ${n + 1}${guest ? '' : data.train[n] ? ', training' : ', validation'}</span><b>${esc(name)}${scores.wrong[n] ? ', misread' : ''}</b>
        <dl class="list">${list([[`P(${esc(guest ? name : names[c])})`, scores.p[n].toFixed(4)], ...where])}</dl><span>Click to observe it</span>`;
    } else {
      const f = facts(hover.l, hover.i), drawn = tree.picture ? hover.l === 1 : !!field.cells;
      box.innerHTML = `<div>${drawn ? '<canvas width="92" height="92"></canvas>' : ''}<p><span>${esc(neuronName(hover.l, hover.i))}</span><b>${signed(f.a)}</b></p></div>
        <dl class="list">${list(guest ? hover.l ? [['Preactivation z', signed(f.z)], ['Bias b', signed(f.b)]] : [] : [['Change Δa', small(f.a - f.before)], ['Loss gradient δ', small(f.delta)], ...(hover.l ? [['Parameter change', small(f.moved)]] : [])])}</dl>`;
      if (drawn) paint(box.querySelector('canvas').getContext('2d'), 92, hover.l, hover.i);
    }
    placeTip();
  }
  function placeTip() {
    const box = $('tip'), w = box.offsetWidth, h = box.offsetHeight;
    const x = pointer.x + 18 + w > view.w ? pointer.x - w - 14 : pointer.x + 18, y = clamp(pointer.y + 14, 8, view.h - h - 8);
    box.style.transform = `translate(${clamp(x, 8, Math.max(8, view.w - w - 8))}px,${y}px)`;
  }
  function choose(l, i) { chosen = { l, i }; if (guest && l === last) show(i); dirty = true; legend(); drawField(); }
  function show(c) {                                 // the output that the ground stands for
    if (c === shown || tree.picture) return;
    shown = c; field.stale = true; field.from = 0; dirty = true; $('shown').value = c;
  }
  // Draws on the picture with a soft brush, at a pixel position.
  let eraser = false;
  function erasing(on) { eraser = on; $('erase').setAttribute('aria-pressed', on); }
  function dab(q, r, other) {                        // Shift or the right button swaps pen and eraser
    const erase = eraser !== other;
    const { w, h } = tree.picture, reach = Math.max(0.75, Math.max(w, h) / 17), x = Array.from(input.x);
    for (let j = Math.max(0, Math.floor(r - 2 * reach)); j < Math.min(h, r + 2 * reach + 1); j++) for (let i = Math.max(0, Math.floor(q - 2 * reach)); i < Math.min(w, q + 2 * reach + 1); i++) {
      const k = j * w + i, ink = clamp(1.6 - Math.hypot(i + 0.5 - q, j + 0.5 - r) / reach, 0, 1), was = (unit(k, x[k]) + 1) / 2;
      x[k] = real(k, (erase ? Math.min(was, 1 - ink) : Math.max(was, ink)) * 2 - 1);
    }
    setInput(x); drawField();
  }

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
        if (g && tree.picture) {
          const { w, h } = tree.picture, side = Math.max(w, h), at = (v, n) => (v / FIELD / PLATE * side + n) / 2, q = at(g[0], w), r = at(g[2], h);
          if (q >= 0 && r >= 0 && q < w && r < h) dab(q, r, e.shiftKey);
        } else if (g && Math.hypot(g[0], g[2]) < FIELD) { lookAt(g[0] / FIELD, -g[2] / FIELD); drawField(); }
      } else if (target.leaf !== undefined) takeRow(target.leaf); else if (target.l !== undefined) choose(target.l, target.i);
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
    const at = e => {
      const r = c.getBoundingClientRect(), u = (e.clientX - r.left) / r.width * 2 - 1, v = 1 - (e.clientY - r.top) / r.height * 2;
      if (!tree.picture) { lookAt(u, v); drawField(); return; }
      if (fieldMode === 'neuron') return;
      const { w, h } = tree.picture, side = Math.max(w, h); dab((u * side + w) / 2, (-v * side + h) / 2, e.shiftKey || (e.buttons & 2) > 0);
    };
    let held = false;
    c.addEventListener('contextmenu', e => { if (tree.picture) e.preventDefault(); });
    c.addEventListener('pointerdown', e => { held = e.pointerType === 'mouse' || !!tree.picture; at(e); });
    addEventListener('pointermove', e => { if (held) at(e); });
    addEventListener('pointercancel', () => { held = false; });
    addEventListener('pointerup', () => { held = false; });
    c.addEventListener('keydown', e => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
      if (!d || tree.picture) return;
      const [u, v] = spot(input.x);
      e.preventDefault(); lookAt(u + d[0] * 0.028, v + d[1] * 0.028); drawField();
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
    if (guest) return;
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
  const mark = (selector, key, on) => document.querySelectorAll(selector).forEach(b => b.setAttribute('aria-pressed', b.dataset[key] === on));
  function setMode(m) { mode = m; mark('[data-mode]', 'mode', m); }
  function setFieldMode(m) {
    fieldMode = m; mark('[data-field]', 'field', m);
    document.querySelector('[data-field=decision]').textContent = guest ? guest.picture ? 'Picture' : 'Output' : 'Decision';
    document.querySelector('[data-field=neuron]').textContent = 'Neuron';
    if (!guest) { $('axes').hidden = $('draw').hidden = true; document.body.classList.remove('picture'); $('errors-row').hidden = false; text('field-title', 'Decision field'); document.querySelector('.scale').classList.remove('ink'); }
  }
  press('[data-field]', 'field', m => { fieldMode = m; document.querySelector('.scale').classList.toggle('ink', !!tree.picture && m === 'decision'); legend(); drawField(); });
  click('bring', () => opener.show()); click('another', () => opener.show());
  click('back', () => {
    point(null);
    if (resting) restore(resting); else $('plant').click();
    resting = null;
  });
  click('clear', () => { setInput(space.lo); erasing(false); drawField(); });
  click('erase', () => erasing(!eraser));
  for (const [id, k] of [['axis-x', 0], ['axis-y', 1]]) $(id).addEventListener('change', e => {
    const i = Number(e.target.value);
    if (space.axes[1 - k] === i) space.axes.reverse(); else space.axes[k] = i; // the same input twice would be a line
    $('axis-x').value = space.axes[0]; $('axis-y').value = space.axes[1];
    field.stale = true; field.from = 0; scatter(); dirty = true;
  });
  $('shown').addEventListener('change', e => show(Number(e.target.value)));
  $('outputs').addEventListener('click', e => { const b = e.target.closest('button'); if (b) choose(last, Number(b.dataset.c)); });
  const nextPoint = by => takeRow(((row < 0 ? (by > 0 ? -1 : 0) : row) + by + data.count) % data.count);
  click('point-back', () => nextPoint(-1)); click('point-on', () => nextPoint(1));
  $('paste').addEventListener('change', e => {
    const v = e.target.value.trim().split(/[\s,;[\]]+/).filter(Boolean).map(Number);
    if (v.length !== sizes[0] || !v.every(Number.isFinite)) { note(`That is ${v.filter(Number.isFinite).length} numbers. This network takes ${sizes[0]}.`); return; }
    setInput(v); drawField();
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
    const seed = clamp(Math.round(Number($('seed').value)) || 1, 1, 999999), hidden = ($('hidden').value.match(/\d+/g) || []).map(Number), shape = [2, ...hidden, 2];
    try { Net.checkSizes(shape); } catch (e) { note(e.message); return; }
    $('seed').value = seed; $('hidden').value = hidden.join(', '); atFelling = null; plant($('set').value, seed, Number($('noise').value), shape); controls();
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
  const step = by => { const n = (offsets[chosen.l] + chosen.i + by + neurons) % neurons, l = offsets.findLastIndex(o => o <= n); choose(l, n - offsets[l]); };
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
  const opener = Opener({ async grow(g) {
    if (g.checkpoint) { restore(JSON.stringify(g.checkpoint)); atFelling = null; save(); controls(); return; } // one of our own
    welcome(g);
  } });
  self.yggdrasil = {
    get net() { return net; }, get state() { return state; }, get tree() { return tree; }, get input() { return input; }, get guest() { return guest; }, get space() { return space; }, get field() { return field; },
    camera, turn, renderer, train, welcome, example: opener.example, sharp: false,
  };
  const stageSize = new ResizeObserver(() => {
    const s = $('stage');
    view.w = s.clientWidth; view.h = s.clientHeight; resize();
  });
  stageSize.observe($('stage'));
  const fieldSize = new ResizeObserver(() => { if (tree) drawField(); dirty = true; });
  let stored = null;
  try { stored = localStorage.getItem(KEY); } catch { /* storage is blocked */ }
  try {
    if (!stored) throw null;
    checkpoint = stored; restore(stored); note('Grown back from the weights saved in this browser.');
  } catch { checkpoint = null; plant('moons', 1, 0.08, SIZES); }
  fieldSize.observe($('field'));
  turn(turning);
  document.fonts?.ready.then(() => { dirty = true; });
  requestAnimationFrame(t => { lastFrame = t; frame(t); });
}
