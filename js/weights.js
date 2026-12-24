/* Reads the weights that other people trained: safetensors first of all, and
   PyTorch, NumPy and JSON files. Nothing in a file is ever run: a pickle is only read for its
   tensors. No DOM. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./net.js'));
  else root.Weights = factory(root.Net);
})(typeof self !== 'undefined' ? self : this, function (Net) {
  'use strict';

  const MAX = { connections: 4e6, hidden: 16, wide: 4096, outputs: 64, json: 80e6 };
  const fail = message => { throw new Error(message); };
  const bytes = async (file, from, to) => new Uint8Array(await file.slice(from, to).arrayBuffer());
  // A file read whole. Many small reads from disk would each wait for the next frame.
  class Memory {
    constructor(u8, name) { this.u8 = u8; this.name = name; this.size = u8.length; }
    slice(from, to) { return new Memory(this.u8.subarray(from, to)); }
    async arrayBuffer() { return this.u8.slice().buffer; }
    stream() { return new Blob([this.u8]).stream(); }
    async text() { return new TextDecoder().decode(this.u8); }
  }
  const view = u8 => new DataView(u8.buffer, u8.byteOffset, u8.byteLength);

  // ---- numbers ---------------------------------------------------------------
  const WIDTH = { F64: 8, F32: 4, F16: 2, BF16: 2 };
  function numbers(u8, type) {                        // raw little-endian bytes to floats
    const d = view(u8), n = Math.floor(u8.length / WIDTH[type]), out = type === 'F64' ? new Float64Array(n) : new Float32Array(n);
    if (type === 'F64') for (let k = 0; k < n; k++) out[k] = d.getFloat64(k * 8, true);
    if (type === 'F32') for (let k = 0; k < n; k++) out[k] = d.getFloat32(k * 4, true);
    if (type === 'F16') for (let k = 0; k < n; k++) {
      const h = d.getUint16(k * 2, true), e = h >> 10 & 31, m = h & 1023, s = h >> 15 ? -1 : 1;
      out[k] = s * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15));
    }
    if (type === 'BF16') { const wide = new DataView(new ArrayBuffer(4)); for (let k = 0; k < n; k++) { wide.setUint16(0, d.getUint16(k * 2, true)); out[k] = wide.getFloat32(0); } }
    return out;
  }
  const product = shape => shape.reduce((p, n) => p * n, 1);

  // ---- zip, the wrapping of PyTorch and NumPy files ------------------------------
  async function unzip(file) {
    const from = Math.max(0, file.size - 65558), tail = await bytes(file, from, file.size), d = view(tail);
    let end = tail.length - 22;
    while (end >= 0 && d.getUint32(end, true) !== 0x06054b50) end--;
    if (end < 0) fail('This file is cut short: its table of contents is missing.');
    const count = d.getUint16(end + 10, true), size = d.getUint32(end + 12, true), start = d.getUint32(end + 16, true);
    if (start === 0xffffffff) fail('This file is larger than the tree can hold.');
    const list = await bytes(file, start, start + size), L = view(list), entries = new Map();
    for (let k = 0, p = 0; k < count && p + 46 <= list.length; k++) {
      const name = L.getUint16(p + 28, true), extra = L.getUint16(p + 30, true), more = L.getUint16(p + 32, true);
      const entry = { method: L.getUint16(p + 10, true), packed: L.getUint32(p + 20, true), size: L.getUint32(p + 24, true), at: L.getUint32(p + 42, true) };
      entries.set(new TextDecoder().decode(list.subarray(p + 46, p + 46 + name)), entry);
      p += 46 + name + extra + more;
    }
    const read = async name => {
      const e = entries.get(name); if (!e) fail(`This file is damaged: ${name} is missing.`);
      const head = view(await bytes(file, e.at, e.at + 30)), at = e.at + 30 + head.getUint16(26, true) + head.getUint16(28, true);
      const raw = file.slice(at, at + e.packed);
      if (e.method === 0) return new Uint8Array(await raw.arrayBuffer());
      if (e.method !== 8) fail('This file is compressed in a way that cannot be read here.');
      return new Uint8Array(await new Response(raw.stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer());
    };
    return { names: [...entries.keys()], read };
  }

  // ---- pickle, read for its data only ---------------------------------------------
  class Global { constructor(name) { this.name = name; } }
  class Thing { constructor(kind, args) { this.kind = kind; this.args = args; this.state = null; this.items = new Map(); } }
  class Tensor { constructor(storage, offset, shape, stride, type) { Object.assign(this, { storage, offset, shape, stride, type: type || storage.type }); } }
  const TYPES = { Float: 'F32', Double: 'F64', Half: 'F16', BFloat16: 'BF16', float32: 'F32', float64: 'F64', float16: 'F16', bfloat16: 'BF16' };

  function call(fn, args) {                           // the few constructors that weights are made of
    const name = fn instanceof Global ? fn.name : '';
    if (/\._rebuild_tensor(_v2)?$/.test(name)) return new Tensor(args[0], args[1], args[2], args[3]);
    if (name.endsWith('._rebuild_tensor_v3')) return new Tensor(args[0], args[1], args[2], args[3], TYPES[(args[6]?.name || '').split('.').pop()]);
    if (/\._rebuild_parameter(_with_state)?$/.test(name)) return args[0];
    if (name.endsWith('._rebuild_from_type_v2')) return call(args[0], args[2]);
    if (/^collections\.(OrderedDict|defaultdict)$/.test(name)) return new Map(Array.isArray(args[0]) ? args[0] : []);
    return new Thing(name, args);
  }
  function unpickle(u8, start, storage) {
    const d = view(u8), words = new TextDecoder(), memo = new Map(), marks = [];
    let stack = [], p = start;
    const take = n => { const s = u8.subarray(p, p + n); if (s.length < n) fail('This file is cut short.'); p += n; return s; };
    const line = () => { const from = p; while (u8[p] !== 10) if (p++ > u8.length) fail('This file is cut short.'); return words.decode(u8.subarray(from, p++)); };
    const u32 = () => { p += 4; return d.getUint32(p - 4, true); }, u64 = () => { p += 8; return Number(d.getBigUint64(p - 8, true)); };
    const long = n => { let v = 0n; take(n).forEach((b, k) => { v |= BigInt(b) << BigInt(8 * k); }); if (n && u8[p - 1] > 127) v -= 1n << BigInt(8 * n); return Number.isSafeInteger(Number(v)) ? Number(v) : v; };
    const since = () => { const items = stack; stack = marks.pop() || fail('This file is damaged.'); return items; };
    const top = () => stack[stack.length - 1], push = v => stack.push(v);
    const put = (into, pairs) => {
      const m = into instanceof Map ? into : into instanceof Thing ? into.items : new Map();
      for (let k = 0; k < pairs.length; k += 2) m.set(pairs[k], pairs[k + 1]);
    };
    const add = (into, items) => { if (Array.isArray(into)) for (const v of items) into.push(v); };
    for (;;) {
      if (p >= u8.length) fail('This file is cut short.');
      const op = u8[p++];
      switch (op) {
        case 0x80: p++; break;                                            // PROTO
        case 0x95: p += 8; break;                                         // FRAME
        case 0x2e: return { value: stack.pop(), end: p };                 // STOP
        case 0x28: marks.push(stack); stack = []; break;                  // MARK
        case 0x30: stack.pop(); break;                                    // POP
        case 0x31: since(); break;                                        // POP_MARK
        case 0x32: push(top()); break;                                    // DUP
        case 0x4e: push(null); break;                                     // NONE
        case 0x88: push(true); break; case 0x89: push(false); break;
        case 0x4b: push(u8[p++]); break;                                  // BININT1
        case 0x4d: push(d.getUint16(p, true)); p += 2; break;             // BININT2
        case 0x4a: push(d.getInt32(p, true)); p += 4; break;              // BININT
        case 0x8a: push(long(u8[p++])); break; case 0x8b: push(long(u32())); break;
        case 0x47: push(d.getFloat64(p)); p += 8; break;                  // BINFLOAT
        case 0x8c: case 0x55: case 0x43: { const s = take(u8[p++]); push(op === 0x43 ? s : words.decode(s)); break; }
        case 0x58: case 0x54: case 0x42: { const s = take(u32()); push(op === 0x42 ? s : words.decode(s)); break; }
        case 0x8d: push(words.decode(take(u64()))); break; case 0x8e: case 0x96: push(take(u64())); break;
        case 0x7d: push(new Map()); break; case 0x5d: case 0x29: case 0x8f: push([]); break;
        case 0x74: case 0x6c: case 0x91: { const items = since(); push(items); break; }  // TUPLE, LIST, FROZENSET
        case 0x64: { const pairs = since(), m = new Map(); put(m, pairs); push(m); break; }
        case 0x85: push([stack.pop()]); break;
        case 0x86: push(stack.splice(-2)); break; case 0x87: push(stack.splice(-3)); break;
        case 0x71: memo.set(u8[p++], top()); break; case 0x72: memo.set(u32(), top()); break; case 0x94: memo.set(memo.size, top()); break;
        case 0x68: push(memo.get(u8[p++])); break; case 0x6a: push(memo.get(u32())); break;
        case 0x63: { const m = line(); push(new Global(`${m}.${line()}`)); break; }       // GLOBAL
        case 0x93: { const [m, n] = stack.splice(-2); push(new Global(`${m}.${n}`)); break; }
        case 0x52: case 0x81: { const [f, a] = stack.splice(-2); push(call(f, a || [])); break; } // REDUCE, NEWOBJ
        case 0x92: { const [f, a] = stack.splice(-3); push(call(f, a || [])); break; }
        case 0x62: { const s = stack.pop(); if (top() instanceof Thing) top().state = s; break; } // BUILD
        case 0x73: { const pair = stack.splice(-2); put(top(), pair); break; } case 0x75: { const pairs = since(); put(top(), pairs); break; }
        case 0x61: { const v = stack.pop(); add(top(), [v]); break; } case 0x65: case 0x90: { const items = since(); add(top(), items); break; }
        case 0x51: push(storage(stack.pop())); break;                     // BINPERSID
        default: fail('This file holds something other than weights, so it cannot be read here.');
      }
    }
  }

  // ---- the formats -------------------------------------------------------------------
  const storageOf = id => {                           // ('storage', FloatStorage, key, device, count, …)
    if (!Array.isArray(id) || id[0] !== 'storage') return null;
    const kind = (id[1]?.name || '').split('.').pop().replace('Storage', '');
    return { type: TYPES[kind] || (kind === 'Untyped' ? 'untyped' : null), key: String(id[2]), read: null };
  };
  // Walks everything in the file and keeps the tensors, with their paths.
  function gather(value, isTensor) {
    const found = [], acts = [], seen = new Set();
    const go = (v, path) => {
      if (isTensor(v)) { found.push([path.join('.'), v]); return; }
      if (v === null || typeof v !== 'object' || seen.has(v) || ArrayBuffer.isView(v)) return;
      seen.add(v);
      if (v instanceof Thing) {
        const act = /activation\.(\w+)$/.exec(v.kind); if (act) acts.push(act[1]);
        go(v.state, path); go(v.items, path); return;
      }
      for (const [k, item] of v instanceof Map ? v : Object.entries(v)) {
        const name = String(k);
        if (/optim|sched|exp_avg|^_metadata$|^_buffers$|hooks/i.test(name)) { if (name !== '_buffers') continue; }
        go(item, /^_(parameters|modules|buffers)$/.test(name) ? path : [...path, name]);
      }
    };
    go(value, []);
    return { found, acts };
  }
  function fromTorch({ value }, readStorage) {
    const { found, acts } = gather(value, v => v instanceof Tensor), cache = new Map();
    const tensors = found.map(([name, t]) => ({
      name, shape: t.shape, type: t.type, async read() {
        const { key } = t.storage, id = key + t.type;
        if (!cache.has(id)) cache.set(id, numbers(await readStorage(key), t.type));
        const from = cache.get(id), [rows, cols] = t.shape.length === 2 ? t.shape : [1, t.shape[0]];
        const [down, across] = t.shape.length === 2 ? t.stride : [0, t.stride[0]], out = new from.constructor(rows * cols);
        for (let r = 0, k = 0; r < rows; r++) for (let c = 0; c < cols; c++, k++) out[k] = from[t.offset + r * down + c * across];
        return out;
      },
    }));
    return { tensors, acts };
  }
  async function torchZip(zip) {
    const main = zip.names.find(n => n.endsWith('data.pkl')), base = main.slice(0, -8);
    if (zip.names.includes(base + 'byteorder') && new TextDecoder().decode(await zip.read(base + 'byteorder')) === 'big') fail('This file was written on a big-endian machine, which cannot be read here.');
    return fromTorch(unpickle(await zip.read(main), 0, storageOf), key => zip.read(`${base}data/${key}`));
  }
  async function torchLegacy(file) {                  // torch.save before version 1.6
    if (file.size > 400e6) fail('This file is larger than the tree can hold.');
    const all = await bytes(file, 0, file.size);
    let at = 0; const next = () => { const r = unpickle(all, at, storageOf); at = r.end; return r; };
    next(); next(); next();                           // magic number, version, machine
    const main = next(), keys = next().value, where = new Map(), width = new Map();
    gather(main.value, v => { if (v instanceof Tensor) width.set(v.storage.key, v.storage); return v instanceof Tensor; });
    const ANY = { Long: 8, Int: 4, Short: 2, Char: 1, Byte: 1, Bool: 1 };
    // Integer tensors (counters) also take room, so every storage needs its width.
    const widths = new Map(); { let p = 0; unpickle(all, (() => { for (let k = 0; k < 3; k++) p = unpickle(all, p, storageOf).end; return p; })(), id => { const kind = (id[1]?.name || '').split('.').pop().replace('Storage', ''); widths.set(String(id[2]), WIDTH[TYPES[kind]] || ANY[kind]); return storageOf(id); }); }
    for (const key of keys) {
      const n = Number(view(all).getBigInt64(at, true)), size = n * (widths.get(String(key)) || fail('This file holds numbers of a kind that cannot be read here.'));
      where.set(String(key), all.subarray(at + 8, at + 8 + size)); at += 8 + size;
    }
    return fromTorch(main, async key => where.get(key));
  }
  async function safetensors(file) {
    const size = file.size > 8 ? Number(view(await bytes(file, 0, 8)).getBigUint64(0, true)) : Infinity;
    if (size > 30e6 || size + 8 > file.size) fail('This file is cut short or is not a safetensors file.');
    let head; try { head = JSON.parse(new TextDecoder().decode(await bytes(file, 8, 8 + size))); } catch { fail('This is not a safetensors file, or it is damaged.'); }
    if (Object.values(head).some(t => t.data_offsets && 8 + size + t.data_offsets[1] > file.size)) fail('This file is cut short: some weights are missing.');
    // Optional notes: metadata={"activation": "relu", "output": "softmax", "classes": "cat, dog"}
    const said = head.__metadata__ || {}, word = k => typeof said[k] === 'string' ? said[k] : null;
    const tensors = Object.entries(head).filter(([name]) => name !== '__metadata__').map(([name, t]) => ({
      name, shape: t.shape, type: WIDTH[t.dtype] ? t.dtype : null, read: async () => numbers(await bytes(file, 8 + size + t.data_offsets[0], 8 + size + t.data_offsets[1]), t.dtype),
    }));
    // The file sorts by name as text; people count.
    return { tensors: tensors.sort((a, b) => a.name.localeCompare(b.name, 'en', { numeric: true })), acts: [], sorted: true, act: word('activation'), out: word('output'), classes: word('classes') };
  }
  async function numpy(zip) {
    const tensors = [];
    for (const name of zip.names.filter(n => n.endsWith('.npy'))) {
      const u8 = await zip.read(name), v1 = u8[6] === 1, from = v1 ? 10 : 12, size = v1 ? view(u8).getUint16(8, true) : view(u8).getUint32(8, true);
      const head = new TextDecoder().decode(u8.subarray(from, from + size));
      const type = { '<f8': 'F64', '<f4': 'F32', '<f2': 'F16' }[/'descr': '([^']+)'/.exec(head)?.[1]] || null;
      if (/'descr': '\|O'/.test(head)) fail('This file holds Python objects. Save one array per matrix: np.savez("tree.npz", *arrays).');
      const shape = /'shape': \(([^)]*)\)/.exec(head)[1].split(',').filter(s => s.trim()).map(Number), byColumn = /'fortran_order': True/.test(head);
      tensors.push({ name: name.slice(0, -4), shape, type, read: async () => {
        const v = numbers(u8.subarray(from + size), type); if (!byColumn || shape.length < 2) return v;
        const out = new v.constructor(v.length); for (let r = 0, k = 0; r < shape[0]; r++) for (let c = 0; c < shape[1]; c++, k++) out[k] = v[c * shape[0] + r]; return out;
      } });
    }
    tensors.sort((a, b) => /^arr_\d+$/.test(a.name) && /^arr_\d+$/.test(b.name) ? a.name.slice(4) - b.name.slice(4) : 0);
    return { tensors, acts: [] };
  }
  function json(value) {
    const flat = v => Array.isArray(v) && v.length > 0 && v.every(n => typeof n === 'number');
    const grid = v => Array.isArray(v) && v.length > 0 && v.every(flat) && v.every(r => r.length === v[0].length);
    // Two rows of equal length could also be two biases; a grid is only a grid.
    const { found } = gather(value, v => flat(v) || grid(v)), acts = [];
    JSON.stringify(value, (k, v) => { if (k === 'activation' && typeof v === 'string') acts.push(v); return flat(v) ? undefined : v; });
    return { acts, tensors: found.map(([name, v]) => ({ name, type: 'F64', shape: grid(v) ? [v.length, v[0].length] : [v.length], read: async () => Float64Array.from(grid(v) ? v.flat() : v) })) };
  }

  // Opens a file (a Blob with a name) and lists what is in it.
  async function open(file) {
    if (file.size <= 64e6) file = new Memory(new Uint8Array(await file.arrayBuffer()), file.name);
    const head = await bytes(file, 0, 16), name = (file.name || '').toLowerCase(), starts = (...b) => b.every((v, k) => head[k] === v);
    if (!file.size) fail('This file is empty.');
    if (starts(0x50, 0x4b)) {
      const zip = await unzip(file);
      if (zip.names.some(n => n.endsWith('.npy'))) return { format: 'NumPy', ...await numpy(zip) };
      if (zip.names.some(n => n.endsWith('data.pkl'))) return { format: 'PyTorch', ...await torchZip(zip) };
      if (zip.names.some(n => n.endsWith('.h5'))) fail('Keras files cannot be read directly. Use the Keras line under “How do I get a file?”.');
      fail('This zip file holds no weights that can be read here.');
    }
    if (starts(0x89, 0x48, 0x44, 0x46)) fail('Keras and other HDF5 files cannot be read directly. Use the Keras line under “How do I get a file?”.');
    if (/\.(onnx|pb|tflite|gguf)$/.test(name)) fail('This format cannot be read here. Save the weights from Python instead: see “How do I get a file?”.');
    if (starts(0x80)) {
      // PyTorch's own mark at the front tells its old files from any other pickle.
      const mark = [0x8a, 0x0a, 0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];
      if (mark.every((b, k) => head[k + 2] === b)) return { format: 'PyTorch', ...await torchLegacy(file) };
      fail('This is a Python pickle, not a weights file. For scikit-learn, use its line under “How do I get a file?”.');
    }
    if (name.endsWith('.safetensors') || (head[8] === 0x7b && Number(view(head).getBigUint64(0, true)) < file.size)) return { format: 'safetensors', ...await safetensors(file) };
    if (file.size > MAX.json) fail('This file is too large for JSON. Save it as .safetensors or .npz instead.');
    let value;
    try { value = JSON.parse(await file.text()); } catch { fail('This is not a file that the tree can read. It takes .pt, .pth, .safetensors, .npz and .json.'); }
    if (value && value.weight_map) fail('This is only the index of a model split over several files. Such models are far too large for the tree.');
    if (value && value.format === 'yggdrasil-checkpoint-1') return { format: 'checkpoint', value };
    return { format: 'JSON', ...json(value) };
  }

  // ---- from tensors to layers ------------------------------------------------------------
  const base = name => name.replace(/(^|[._/])(coefs?_?|intercepts?_?|weights?|kernel|bias(es)?|w|b)(:0)?(?=$|\.\d+$)/i, '');
  const KINDS = [[/attn|attention|[qkv]_proj|in_proj|query|_key/i, 'attention'], [/_[ih]h_l\d|lstm|gru|rnn/i, 'recurrent'], [/embed/i, 'embedding']];
  const NAMES = { attention: 'attention', recurrent: 'recurrent layers', embedding: 'embeddings', convolution: 'convolutions', scale: 'normalization or another per-neuron scale' };

  // Finds the fully connected layers, and the run of them that ends the network.
  function plan({ format, tensors, sorted }) {
    const real = tensors.filter(t => t.type && t.shape.length && product(t.shape)), layers = [], others = [];
    const used = new Set(), claim = t => { used.add(t); return t; };
    real.forEach((t, at) => {
      if (used.has(t)) return;
      const kind = KINDS.find(([r]) => r.test(t.name))?.[1] || (t.shape.length > 2 ? 'convolution' : null);
      if (kind) {
        others.push({ name: t.name, kind, at, size: t.shape[0] });
        const own = real.find(o => o !== t && !used.has(o) && o.shape.length === 1 && base(o.name) === base(t.name)); if (own) used.add(own);
        return;
      }
      if (t.shape.length !== 2) return;
      const named = /weight|kernel|coef|(^|[._/])w$/i.test(t.name), key = base(t.name);
      const bias = real.find(o => o !== t && !used.has(o) && o.shape.length === 1 && named && base(o.name) === key)
        || (!named && real[at + 1]?.shape.length === 1 && !used.has(real[at + 1]) ? real[at + 1] : null);
      const [r, c] = t.shape, n = bias ? bias.shape[0] : null;
      // PyTorch stores outputs by inputs; Keras, scikit-learn and plain lists the reverse.
      const usual = /kernel|coef/i.test(t.name) || (!/weight/i.test(t.name) && (format === 'NumPy' || format === 'JSON'));
      const flip = n === null || (n === r && n === c) ? usual : n === c ? true : n === r ? false : fail(`The bias of ${key || t.name} does not fit its weights.`);
      claim(t); if (bias) claim(bias);
      layers.push({ name: key || t.name, weight: t, bias, flip, sure: n !== null && r !== c, at });
    });
    real.forEach((t, at) => { if (!used.has(t) && t.shape.length === 1 && !others.some(o => o.at === at)) others.push({ name: t.name, kind: 'scale', at, size: t.shape[0] }); });
    const size = l => { const [r, c] = l.weight.shape; l.inputs = l.flip ? r : c; l.outputs = l.flip ? c : r; };
    layers.forEach(size);
    const fits = run => run.every((l, k) => !k || run[k - 1].outputs === l.inputs);
    if (layers.length > 1 && !fits(layers)) {         // without a bias, the other way round may be the right one
      const turn = () => layers.forEach(l => { if (!l.sure) { l.flip = !l.flip; size(l); } });
      turn(); if (!fits(layers)) turn();
    }
    const what = [...new Set(others.map(o => NAMES[o.kind]))].join(', ');
    if (!layers.length) fail(others.length ? `This network has no fully connected layers to draw, only ${what}.` : 'There are no weights in this file.');
    if (others.some(o => o.kind === 'attention' || o.kind === 'recurrent')) fail(`This network contains ${what}. The tree can only draw plain fully connected networks.`);
    const after = Math.max(-1, ...others.map(o => o.at));
    // Sorted by name, the order in the file means nothing: take every layer that fits.
    let picked = sorted ? layers : layers.filter(l => l.at > after);
    if (!fits(picked)) picked = path(picked) || longest(picked, fits);
    // Normalization between the drawn layers would make every number wrong. A file
    // sorted by name does not say where it sits, so there its length has to tell:
    // more scales of a hidden layer's length than convolutions could account for.
    const scales = others.filter(o => o.kind === 'scale'), first = picked[0]?.at ?? layers[0].at;
    const inside = scales.find(o => !sorted ? layers.length > 1 && o.at > layers[0].at && !others.some(c => c.kind === 'convolution' && c.at > o.at)
      : picked.slice(0, -1).some(l => l.outputs === o.size) && new Set(scales.filter(p => p.size === o.size).map(p => base(p.name.replace(/running_(mean|var)$/, 'weight')))).size > others.filter(c => c.kind === 'convolution' && c.size === o.size).length)
      || (first === undefined ? scales[0] : null);
    if (inside) fail(`This network has normalization, or another per-neuron scale, between its fully connected layers (${inside.name}). Drawn without it, the tree would show wrong numbers.`);
    if (picked.length < 2) fail(others.length ? `After its ${what}, this network has ${picked.length ? 'only one fully connected layer' : 'no fully connected layers'}. A tree needs at least two.` : layers.length < 2 ? 'This file has only one fully connected layer. A tree needs at least two.' : 'The layers in this file do not follow on from one another.');
    return { layers, picked, before: others.length ? what : '' };
  }
  function path(layers) {                             // an order in which every layer fits the next
    let steps = 0;
    const go = (run, left) => {
      if (!left.length) return run;
      for (const l of left) {
        if (++steps > 20000) return null;
        if (run.length && run[run.length - 1].outputs !== l.inputs) continue;
        const r = go([...run, l], left.filter(o => o !== l)); if (r) return r;
      }
      return null;
    };
    return layers.length <= 24 ? go([], layers) : null;
  }
  function longest(layers, fits) {
    let best = [];
    for (let a = 0; a < layers.length; a++) for (let b = a + 1; b <= layers.length; b++) if (b - a >= best.length && fits(layers.slice(a, b))) best = layers.slice(a, b);
    return best;
  }

  // Says what is wrong with a choice of layers, or returns the sizes.
  function shape(picked) {
    if (picked.length < 2) fail('Choose at least two layers.');
    picked.forEach((l, k) => { if (k && picked[k - 1].outputs !== l.inputs) fail(`${picked[k - 1].name} gives ${picked[k - 1].outputs} numbers but ${l.name} takes ${l.inputs}.`); });
    const sizes = [picked[0].inputs, ...picked.map(l => l.outputs)], n = v => v.toLocaleString('en');
    const count = picked.reduce((s, l) => s + l.inputs * l.outputs, 0);
    if (count > MAX.connections) fail(`This network has ${n(count)} connections. The tree can hold ${n(MAX.connections)}.`);
    if (sizes.length - 2 > MAX.hidden) fail(`This network has ${sizes.length - 2} hidden layers. The tree can hold ${MAX.hidden}.`);
    if (Math.max(...sizes) > MAX.wide) fail(`This network has a layer of ${n(Math.max(...sizes))} neurons. The tree can hold ${n(MAX.wide)}.`);
    if (sizes[sizes.length - 1] > MAX.outputs) fail(`This network has ${sizes[sizes.length - 1]} outputs. The tree can hold ${MAX.outputs}.`);
    return sizes;
  }
  async function network(picked, act, out) {
    const sizes = shape(picked), w = [], b = [];
    for (const l of picked) {
      const raw = await l.weight.read(), { inputs: n, outputs: m } = l;
      if (raw.length < n * m) fail(`${l.name} is cut short.`);
      const W = l.flip ? new raw.constructor(n * m) : raw;
      if (l.flip) for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) W[j * n + i] = raw[i * m + j];
      const B = l.bias ? await l.bias.read() : new Float32Array(m);
      if (!W.every(Number.isFinite) || !B.every(Number.isFinite)) fail(`${l.name} holds values that are not numbers (NaN or infinity).`);
      w.push(W); b.push(B);
    }
    return new Net.Network(sizes, w, b, act, out);
  }

  // What the activation modules in a whole saved model suggest.
  function guess({ acts, act, out: end }, outputs) {
    const KNOWN = { relu: 'relu', relu6: null, tanh: 'tanh', sigmoid: 'sigmoid', gelu: 'gelu', silu: 'silu', leakyrelu: 'leaky', elu: 'elu', softmax: 'softmax', logsoftmax: 'softmax', logistic: 'sigmoid', swish: 'silu', linear: 'linear', identity: 'linear' };
    const read = a => KNOWN[String(a || '').toLowerCase().replace(/[^a-z0-9]/g, '')], known = acts.map(read).filter(Boolean), tail = known[known.length - 1];
    const usual = outputs > 1 ? 'softmax' : 'linear', said = read(end), ENDS = ['softmax', 'sigmoid', 'linear'];
    return {
      act: read(act) || known.find(a => a !== 'softmax' && a !== 'linear') || 'relu', sure: !!read(act) || known.length > 0,
      out: ENDS.includes(said) ? said : known.length > 1 && (tail === 'softmax' || tail === 'sigmoid') ? tail : usual,
    };
  }

  // ---- data points ---------------------------------------------------------------------------
  // Rows of numbers, with a header and a column of classes if there are any.
  function table(source, inputs, outputs, most = 1500) {
    const split = line => (line.match(/("([^"]|"")*"|[^,;\t]*)([,;\t]|$)/g) || []).slice(0, inputs + 3).map(c => c.replace(/[,;\t]$/, '').trim().replace(/^"|"$/g, '').replaceAll('""', '"'));
    let rows = source.split(/\r?\n/).filter(l => l.trim()).map(split).map(r => r.length > 1 && r[r.length - 1] === '' ? r.slice(0, -1) : r);
    if (!rows.length) fail('The data file is empty.');
    const number = s => s !== '' && Number.isFinite(Number(s)), width = rows[0].length;
    const header = rows.length > 1 && rows[0].filter(number).length < rows[1].filter(number).length ? rows.shift() : null;
    if (width !== inputs && width !== inputs + 1) fail(`The data file has ${width} columns. This network takes ${inputs} inputs, so it needs ${inputs}, or ${inputs + 1} with a column of classes.`);
    let label = -1;
    if (width === inputs + 1) {
      const said = header ? header.findIndex(h => /^(label|class|target|species|digit|y|outcome|category)$/i.test(h)) : -1;
      const whole = c => rows.every(r => /^\d+$/.test(r[c]) && Number(r[c]) < Math.max(2, outputs));
      label = said >= 0 ? said : whole(0) && !whole(width - 1) ? 0 : width - 1;
    }
    const total = rows.length;
    if (total > most) rows = Array.from({ length: most }, (_, k) => rows[Math.floor(k * total / most)]);
    const x = new Float64Array(rows.length * inputs), y = new Uint8Array(rows.length), kinds = Math.max(2, outputs);
    rows.forEach((r, p) => {
      if (r.length !== width) fail(`Row ${p + 1} of the data has ${r.length} columns instead of ${width}.`);
      let i = 0;
      r.forEach((c, k) => { if (k === label) return; if (!number(c)) fail(`“${c.slice(0, 20)}” in row ${p + 1} of the data is not a number.`); x[p * inputs + i++] = Number(c); });
    });
    let names = null;
    if (label >= 0) {
      const seen = [...new Set(rows.map(r => r[label]))], plain = seen.every(v => number(v) && Number.isInteger(Number(v)) && Number(v) >= 0 && Number(v) < kinds);
      if (!plain) {                                   // names, or numbers that do not start at 0: in sorted order
        seen.sort((a, b) => number(a) && number(b) ? a - b : a < b ? -1 : 1);
        if (seen.length > kinds) fail(`The data has ${seen.length} classes, but the network has ${outputs} outputs.`);
        if (seen.length === kinds) names = seen;
        else fail(`The data names ${seen.length} classes and the network has ${outputs}, so it is not clear which is which. Use the numbers 0 to ${kinds - 1}.`);
      }
      rows.forEach((r, p) => { y[p] = plain ? Number(r[label]) : seen.indexOf(r[label]); });
    }
    return { x, y, count: rows.length, total, train: new Uint8Array(rows.length).fill(1), labelled: label >= 0, classes: names, inputs: header ? header.filter((_, k) => k !== label) : null };
  }

  return { open, plan, shape, network, guess, table, MAX };
});
