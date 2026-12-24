/* The dialog in which people bring their own network. Hands a finished
   description to the page; knows nothing about the tree. */
(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const n = v => v.toLocaleString('en');

  self.Opener = function ({ grow }) {
    const box = $('open');
    let file = null, plan = null, order = [], table = null, table0 = null, turnstile = 0;

    const wrong = e => { $('open-error').textContent = e ? e.message : ''; };
    function reset() { file = plan = table = table0 = null; order = []; $('found').hidden = $('grow').hidden = true; $('points').value = ''; text(''); wrong(); }
    const text = s => { $('points-say').textContent = s; };
    const picked = () => order.filter(l => l.on);

    async function take(chosen) {                     // a file has been dropped or chosen
      const turn = ++turnstile;
      reset();
      try {
        const content = await Weights.open(chosen);
        if (turn !== turnstile) return;              // another file was chosen meanwhile
        if (content.format === 'checkpoint') { box.close(); await grow({ checkpoint: content.value }); return; }
        plan = Weights.plan(content); file = { name: chosen.name || 'network', ...content };
        order = [...plan.picked, ...plan.layers.filter(l => !plan.picked.includes(l))].map(l => Object.assign(l, { on: plan.picked.includes(l) }));
        const sizes = Weights.shape(picked()), inputs = sizes[0], outputs = sizes[sizes.length - 1];
        const g = Weights.guess(content, outputs), side = Math.sqrt(inputs), square = Number.isInteger(side) && side >= 7;
        $('act').value = g.act; $('out').value = g.out; $('act-say').hidden = g.sure;
        $('sort').value = square ? 'picture' : 'numbers';
        $('names').value = content.classes || '';
        $('wide').value = square ? side : inputs; $('high-px').value = square ? side : 1;
        ranges();
        $('file-name').textContent = file.name;
        $('found').hidden = $('grow').hidden = false;
        show(); $('grow').focus({ preventScroll: true });
      } catch (e) { if (turn === turnstile) wrong(e); }
    }
    function ranges() { const p = $('sort').value === 'picture'; $('from').value = p ? 0 : -3; $('to').value = p ? 1 : 3; }

    function show() {                                 // the layers, and whether they make a network
      const list = $('layers');
      list.replaceChildren(...order.map((l, k) => {
        const row = document.createElement('li'), label = document.createElement('label'), tick = document.createElement('input'), name = document.createElement('span'), size = document.createElement('span');
        tick.type = 'checkbox'; tick.checked = l.on; tick.addEventListener('change', () => { l.on = tick.checked; show(); });
        name.textContent = l.name; size.textContent = `${n(l.inputs)} → ${n(l.outputs)}`;
        label.append(tick, name, size); row.append(label);
        if (k) {
          const up = document.createElement('button'); up.type = 'button'; up.textContent = '↑'; up.setAttribute('aria-label', `Move ${l.name} up`);
          up.addEventListener('click', () => { order.splice(k - 1, 0, ...order.splice(k, 1)); show(); });
          row.append(up);
        }
        return row;
      }));
      const picture = $('sort').value === 'picture';
      $('pixels').hidden = !picture;
      let error = null, sizes = null, unused = '';
      try { sizes = Weights.shape(picked()); } catch (e) { error = e; }
      table = null;
      if (table0 && sizes) try { {
        const load = sizes.slice(1).reduce((s, m, l) => s + m * sizes[l], 0); // a slow network gets fewer rows
        table = Weights.table(table0, sizes[0], sizes[sizes.length - 1], Math.min(1500, Math.max(100, Math.round(3e8 / load))));
      } } catch (e) { unused = `Not used. ${e.message}`; }
      if (!error && picture && $('wide').value * $('high-px').value !== sizes[0]) error = new Error(`Width times height has to be ${n(sizes[0])}, the number of inputs.`);
      if (!error && !(Number($('from').value) < Number($('to').value))) error = new Error('The range has to go from a lower to a higher number.');
      $('shape-say').textContent = sizes ? sizes.map(n).join(' → ') : '';
      $('before').hidden = !plan.before;
      if (sizes) $('before').textContent = `Only the last ${picked().length} layers can be drawn. Before them come ${plan.before}, so the ${n(sizes[0])} inputs here are what those layers pass on, not the original data.`;
      text(table ? `${n(table.count)}${table.total > table.count ? ` of ${n(table.total)}` : ''} points${table.labelled ? ', with classes' : ', without classes'}.` : unused);
      const fromData = !!table && !picture; $('from').disabled = $('to').disabled = fromData;
      $('range-say').textContent = fromData ? 'Each input takes its range from the data points.' : picture ? 'The values of a black and a white pixel, as the network was trained.' : 'The lowest and highest values that the network was trained on.';
      $('grow').disabled = !!error; wrong(error);
      return error ? null : sizes;
    }

    async function finish() {
      const sizes = show(); if (!sizes) return;
      try {
        const net = await Weights.network(picked(), $('act').value, $('out').value);
        const inputs = sizes[0], outputs = sizes[sizes.length - 1], picture = $('sort').value === 'picture' ? { w: Number($('wide').value), h: Number($('high-px').value) } : null;
        const lo = Array(inputs).fill(Number($('from').value)), hi = Array(inputs).fill(Number($('to').value));
        if (table && !picture) for (let i = 0; i < inputs; i++) { // each input gets the range of its data
          let a = Infinity, b = -Infinity;
          for (let p = 0; p < table.count; p++) { a = Math.min(a, table.x[p * inputs + i]); b = Math.max(b, table.x[p * inputs + i]); }
          const room = (b - a) * 0.08 || 1; lo[i] = a - room; hi[i] = b + room;
        }
        const typed = $('names').value.split(',').map(s => s.trim()).filter(Boolean);
        if (typed.length && typed.length !== outputs) throw new Error(`You gave ${typed.length} names for ${outputs} outputs.`);
        const classes = typed.length ? typed : table?.classes?.length === outputs ? table.classes : null;
        box.close();
        await grow({ net, title: file.name, picture, lo, hi, classes, inputs: table?.inputs || null, data: table });
      } catch (e) { wrong(e); }
    }

    async function example() {
      const raw = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)), images = raw(Example.images), count = Example.labels.length;
      const content = await Weights.open(new File([raw(Example.weights)], 'digits.safetensors')), { picked: layers } = Weights.plan(content);
      const g = Weights.guess(content, 10), net = await Weights.network(layers, g.act, g.out);
      const data = { x: Float64Array.from(images, v => v / 16), y: Uint8Array.from(Example.labels, Number), count, total: count, train: new Uint8Array(count).fill(1), labelled: true };
      box.close();
      await grow({ net, title: 'digits.safetensors', picture: { w: 8, h: 8 }, lo: Array(64).fill(0), hi: Array(64).fill(1), classes: content.classes.split(',').map(s => s.trim()), inputs: null, data });
    }

    $('weights').addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) take(f); });
    $('points').addEventListener('change', async e => {
      const f = e.target.files[0]; table0 = null;
      if (f && f.size > 60e6) { show(); text('Not used. That data file is too large; a few hundred rows are plenty.'); return; }
      if (f) table0 = await f.text();
      show();
      if (table && $('sort').value === 'picture') { $('from').value = Math.min(0, table.x.reduce((a, v) => Math.min(a, v), Infinity)); $('to').value = table.x.reduce((a, v) => Math.max(a, v), -Infinity); show(); }
    });
    $('sort').addEventListener('change', () => { ranges(); show(); });
    for (const id of ['wide', 'high-px', 'from', 'to']) $(id).addEventListener('input', show);
    $('grow').addEventListener('click', finish);
    $('example').addEventListener('click', () => example().catch(wrong));
    $('open-close').addEventListener('click', () => box.close());
    box.addEventListener('click', e => { if (e.target === box) box.close(); });
    box.querySelectorAll('[data-copy]').forEach(b => b.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(b.closest('section').querySelector('pre').textContent); b.textContent = 'Copied'; } catch { b.textContent = 'Select the text to copy it'; }
      setTimeout(() => { b.textContent = 'Copy'; }, 1800);
    }));
    // A file may be dropped anywhere on the page.
    addEventListener('dragover', e => { if ([...e.dataTransfer.types].includes('Files')) { e.preventDefault(); $('drop').classList.add('over'); } });
    addEventListener('dragleave', e => { if (!e.relatedTarget) $('drop').classList.remove('over'); });
    addEventListener('drop', e => {
      $('drop').classList.remove('over');
      const f = e.dataTransfer.files[0]; if (!f) return;
      e.preventDefault(); if (!box.open) box.showModal(); take(f);
    });

    return { show() { turnstile++; reset(); if (!box.open) box.showModal(); }, example };
  };
})();
