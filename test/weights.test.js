const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Weights = require('../js/weights.js');

const here = path.join(__dirname, 'files'), answers = JSON.parse(fs.readFileSync(path.join(here, 'answers.json')));
const file = (name, change = b => b) => new File([change(fs.readFileSync(path.join(here, name)))], name);
const read = async f => { const content = await Weights.open(f); return { content, plan: Weights.plan(content) }; };

for (const [name, { act, out, x, y }] of Object.entries(answers)) {
  test(`${name} answers as it does in Python`, async () => {
    const { plan } = await read(file(name)), net = await Weights.network(plan.picked, act, out);
    x.forEach((input, k) => net.forward(input).forEach((v, c) => assert.ok(Math.abs(v - y[k][c]) < 1e-6, `${v} is not ${y[k][c]}`)));
  });
}

test('the file says what it can about the activation', async () => {
  const deep = await read(file('deep.safetensors')), whole = await read(file('whole.pt')), plain = await read(file('state.pt'));
  assert.deepEqual(Weights.guess(deep.content, 2), { act: 'gelu', sure: true, out: 'softmax' });
  assert.equal(deep.content.classes, 'no, yes');
  assert.deepEqual(Weights.guess(whole.content, 3), { act: 'tanh', sure: true, out: 'softmax' });
  assert.equal(Weights.guess(plain.content, 3).sure, false);
});

test('only the dense end of a convolutional network is drawn, and that is said', async () => {
  const { plan } = await read(file('conv.safetensors'));
  assert.deepEqual(Weights.shape(plan.picked), [16, 6, 2]);
  assert.match(plan.before, /convolutions/);
});

test('networks that would show wrong numbers are refused', async () => {
  await assert.rejects(read(file('norm.safetensors')), /normalization/);
  await assert.rejects(read(file('attention.safetensors')), /attention/);
});

test('damaged and foreign files are refused with a reason', async () => {
  await assert.rejects(read(file('deep.safetensors', b => b.subarray(0, 700))), /cut short/);
  await assert.rejects(read(file('state.pt', b => b.subarray(0, 900))), /cut short/);
  await assert.rejects(read(new File(['hello'], 'x.txt')), /not a file/);
  await assert.rejects(read(new File([], 'x.pt')), /empty/);
  await assert.rejects(read(new File([Buffer.from('\x89HDF\r\n\x1a\n', 'latin1')], 'm.h5')), /Keras/);
  await assert.rejects(read(new File([Buffer.from([0x80, 4, 0x8c, 2, 0x6f, 0x73, 0x8c, 6, 0x73, 0x79, 0x73, 0x74, 0x65, 0x6d, 0x93, 0x2e])], 'evil.pkl')), /pickle/);
  await assert.rejects(read(new File(['{"weight_map":{}}'], 'model.safetensors.index.json')), /several files/);
});

test('data points are read with their classes', () => {
  const t = Weights.table('a,b,species\n1,2,owl\n3,4,cat\n5,6,owl\n', 2, 2);
  assert.deepEqual([...t.x], [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(t.classes, ['cat', 'owl']);
  assert.deepEqual([...t.y], [1, 0, 1]);
  assert.deepEqual(t.inputs, ['a', 'b']);
  const first = Weights.table('7,0.5,0.25\n2,0.1,0.9\n', 2, 10);   // like MNIST: the class comes first
  assert.deepEqual([...first.y], [7, 2]);
  assert.equal(Weights.table('1,2\n3,4', 2, 3).labelled, false);
  assert.throws(() => Weights.table('1,2,3,4', 2, 2), /4 columns/);
  assert.throws(() => Weights.table('1,x\n2,y', 2, 2), /not a number/);
});
