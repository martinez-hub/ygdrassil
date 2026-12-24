const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

// Graphics cards round differently, so this cannot be seen on every machine: a power of
// a number just below zero, a unit vector of no length and tanh of a large number are
// all "not a number" on some, and the glow spreads one such pixel into a black square.
test('the shaders only use the guarded forms of functions that can fail', () => {
  const source = fs.readFileSync(path.join(__dirname, '../js/render.js'), 'utf8').replace(/\/\/.*$/gm, '');
  const uses = name => (source.match(new RegExp(`(?<![\\w.])${name}\\(`, 'g')) || []).length;
  assert.equal(uses('pow'), 1, 'use raise()');
  assert.equal(uses('normalize'), 0, 'use dir()');
  assert.equal(uses('tanh'), 1, 'use bend()');
});
