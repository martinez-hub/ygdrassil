const test = require('node:test');
const assert = require('node:assert/strict');
const { Network, moons } = require('../js/net.js');

const data = moons(7);

test('backpropagation agrees with finite differences', () => {
  const net = new Network(3);
  net.gradient(data);
  const loss = () => net.evaluate(data).loss, h = 1e-5;
  for (let l = 0; l < net.w.length; l++) {
    for (const [P, G] of [[net.w[l], net.gw[l].slice()], [net.b[l], net.gb[l].slice()]]) {
      for (const k of [0, P.length >> 1, P.length - 1]) {
        const keep = P[k];
        P[k] = keep + h; const up = loss();
        P[k] = keep - h; const down = loss();
        P[k] = keep;
        assert.ok(Math.abs((up - down) / (2 * h) - G[k]) < 1e-7, `gap ${l}, parameter ${k}`);
      }
    }
  }
});

test('training separates the moons', () => {
  const net = new Network(1);
  for (let i = 0; i < 350; i++) net.update(data, 0.01);
  const e = net.evaluate(data);
  assert.ok(e.loss < 0.01, `training loss ${e.loss}`);
  assert.ok(e.errors <= 7, `${e.errors} misclassified`);
});

test('the same seed grows the same tree', () => {
  const a = new Network(5), b = new Network(5);
  for (let i = 0; i < 10; i++) { a.update(data, 0.01); b.update(data, 0.01); }
  assert.deepEqual(a.w, b.w);
  assert.notDeepEqual(a.w, new Network(6).w);
});

test('a felled tree grows back bit for bit, and keeps training identically', () => {
  const net = new Network(2);
  for (let i = 0; i < 40; i++) net.update(data, 0.01);
  const before = net.evaluate(data).p;
  const saved = JSON.stringify(net.checkpoint());

  const twin = Network.restore(JSON.parse(saved));
  for (let i = 0; i < 5; i++) twin.update(data, 0.01);

  net.wipe();
  assert.ok(net.evaluate(data).p.every(p => p === 0.5), 'without weights every answer is a coin toss');

  const again = Network.restore(JSON.parse(saved));
  assert.deepEqual(again.evaluate(data).p, before);
  for (let i = 0; i < 5; i++) again.update(data, 0.01);
  assert.deepEqual(again.w, twin.w);
});

test('restore refuses damaged or foreign files', () => {
  const c = new Network(1).checkpoint();
  assert.throws(() => Network.restore({}), /not a Yggdrasil/);
  assert.throws(() => Network.restore({ ...c, sizes: [2, 4, 2] }), /another shape/);
  assert.throws(() => Network.restore({ ...c, w: c.w.slice(1) }), /damaged/);
  assert.throws(() => Network.restore({ ...c, b: c.b.map(b => b.map(() => null)) }), /damaged/);
});
