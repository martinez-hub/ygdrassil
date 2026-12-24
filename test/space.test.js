const test = require('node:test');
const assert = require('node:assert/strict');
const { SIZES, moons } = require('../js/net.js');
const Tree = require('../js/tree.js');
const Camera = require('../js/camera.js');

const near = (a, b, e = 1e-3) => a.forEach((v, k) => assert.ok(Math.abs(v - b[k]) < e, `${a} is not ${b}`));

test('every connection, neuron and data point has a place', () => {
  const tree = Tree.build(SIZES, 11, { labels: Array.from(moons(7).y) });
  assert.equal(tree.edges.length, 1040);
  assert.equal(tree.nodes.flat().length, 88);
  assert.equal(tree.leaves.length, 720);
  assert.ok(tree.strands.every(Number.isFinite) && tree.leaves.flat().every(Number.isFinite));
  for (const { l, i, j, p } of tree.edges) { near(Tree.point(p, 0), tree.nodes[l][i]); near(Tree.point(p, 1), tree.nodes[l + 1][j]); }
});

test('networks of other shapes get a tree too', () => {
  const { Learner } = require('../js/net.js');
  for (const [sizes, options] of [[[1, 30, 1], {}], [[784, 128, 64, 10], { picture: { w: 28, h: 28 } }], [[200, 300, 40], {}], [[3, ...Array(16).fill(20), 64], {}]]) {
    const { w } = new Learner(1, sizes), tree = Tree.build(sizes, 11, { ...options, w });
    assert.ok(tree.strands.every(Number.isFinite));
    assert.ok(tree.edges.length <= Tree.ROOM && tree.count < 9000, `${tree.count} strands`);
    const total = sizes.slice(1).reduce((s, n, l) => s + n * sizes[l], 0);
    if (total <= Tree.ROOM) assert.equal(tree.edges.length, total);
    tree.layers.forEach(([from, to], l) => {               // every neuron keeps its strongest input
      const seen = new Set(tree.edges.slice(from, to).map(e => e.j));
      assert.equal(seen.size, sizes[l + 1]);
    });
  }
});

test('the wood is a sound mesh', () => {
  const { vertex, index } = Tree.wood(5);
  assert.ok(vertex.every(Number.isFinite));
  assert.ok(index.every(i => i < vertex.length / 7) && index.length % 3 === 0);
});

test('a click on the ground lands where the camera drew it', () => {
  const camera = new Camera();
  camera.resize(1300, 900, { top: 20, bottom: 90 });
  for (const [yaw, pitch] of [[0, 0.3], [2, 0.9], [-1.2, 1.4]]) {
    camera.look(yaw, pitch, 1500, [20, 300, -40]); while (camera.ease(0.5));
    const spot = [180, Tree.GROUND, -240], s = camera.project(spot);
    near(camera.ground(s.x, s.y, Tree.GROUND), spot, 0.05);
  }
});

test('zooming keeps the spot under the pointer, and the eye stays above the ground', () => {
  const camera = new Camera();
  camera.resize(1300, 900, { top: 0, bottom: 0 }); camera.home(); while (camera.ease(0.5));
  const { target } = camera.now, spot = target.map((v, k) => v + camera.right[k] * 200 + camera.up[k] * 60);
  const before = camera.project(spot);
  camera.dolly(3, before.x, before.y); while (camera.ease(0.5));
  const after = camera.project(spot);
  assert.ok(Math.hypot(after.x - before.x, after.y - before.y) < 0.5);
  camera.orbit(0, -9); while (camera.ease(0.5));
  assert.ok(camera.eye[1] > 13);
});
