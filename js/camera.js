/* A camera that orbits a target. World units, y up. No DOM. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Camera = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const NEAR = 6, FAR = 9000, clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const TREE = { wide: 1010, high: 1040, middle: [0, 445, 0] }; // what "Fit" has to show

  return class Camera {
    constructor() {
      this.slope = Math.tan(17 * Math.PI / 180);       // half the vertical field of view
      this.now = { yaw: -0.42, pitch: 0.25, dist: 1800, target: TREE.middle.slice() };
      this.goal = { yaw: -0.42, pitch: 0.25, dist: 1800, target: TREE.middle.slice() };
      this.w = this.h = 1; this.shift = [0, 0]; this.fit = 1800;
      this.matrix = new Float32Array(16);
      this.compute();
    }

    // pad: how much of the top and bottom is covered by text and buttons.
    resize(w, h, pad) {
      const was = this.goal.dist / this.fit;
      this.w = Math.max(1, w); this.h = Math.max(1, h);
      const free = Math.max(120, this.h - pad.top - pad.bottom);
      this.shift = [0, (pad.bottom - pad.top) / this.h];
      this.fit = 1.07 * this.h / (2 * this.slope) * Math.max(TREE.high / free, TREE.wide / this.w);
      this.goal.dist = this.now.dist = was * this.fit;
      this.compute();
    }

    get zoom() { return this.fit / this.goal.dist; }

    look(yaw, pitch, dist, target) {                    // where to go; ease() gets there
      const g = this.goal;
      const turn = 2 * Math.PI;                         // the short way round
      g.yaw = this.now.yaw + ((yaw - this.now.yaw + Math.PI) % turn + turn) % turn - Math.PI;
      g.pitch = pitch; g.dist = dist; g.target = target.slice();
      this.settle();
    }
    home() { this.look(-0.42, 0.25, this.fit, TREE.middle); }

    orbit(yaw, pitch) { this.goal.yaw += yaw; this.goal.pitch += pitch; this.settle(); }
    pan(px, py) {
      const s = this.goal.dist * this.slope * 2 / this.h;
      for (let k = 0; k < 3; k++) this.goal.target[k] -= (this.right[k] * px - this.up[k] * py) * s;
      this.settle();
    }
    // Zooms by a factor, towards a spot on the screen.
    dolly(factor, px = this.w / 2, py = this.h / 2) {
      const from = this.goal.dist;
      this.goal.dist = clamp(from / factor, this.fit / 16, this.fit * 1.7);
      const t = 1 - this.goal.dist / from, d = this.ray(px, py);
      for (let k = 0; k < 3; k++) this.goal.target[k] += (d[k] + this.back[k]) * from * t;
      this.settle();
    }
    settle() {                                          // stay near the tree and above the ground
      const g = this.goal;
      g.target[0] = clamp(g.target[0], -620, 620); g.target[2] = clamp(g.target[2], -620, 620);
      g.target[1] = clamp(g.target[1], 0, 980);
      const lowest = Math.asin(clamp((14 - g.target[1]) / g.dist, -0.995, 0.9));
      g.pitch = clamp(g.pitch, lowest, 1.5);
    }

    ease(share) {                                       // returns whether anything still moves
      const { now, goal } = this;
      let moving = false;
      const go = (a, b, tiny) => { if (Math.abs(b - a) < tiny) return b; moving = true; return a + (b - a) * share; };
      now.yaw = go(now.yaw, goal.yaw, 1e-4); now.pitch = go(now.pitch, goal.pitch, 1e-4);
      now.dist = go(now.dist, goal.dist, 0.05);
      for (let k = 0; k < 3; k++) now.target[k] = go(now.target[k], goal.target[k], 0.02);
      this.compute();
      return moving;
    }

    compute() {
      const { yaw, pitch, dist, target } = this.now;
      const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
      const back = this.back = [sy * cp, sp, cy * cp], right = this.right = [cy, 0, -sy], up = this.up = [-sp * sy, cp, -sp * cy];
      const eye = this.eye = back.map((v, k) => target[k] + v * dist);
      const f = 1 / this.slope, fx = f * this.h / this.w, [sx, sh] = this.shift;
      const A = (FAR + NEAR) / (NEAR - FAR), B = 2 * FAR * NEAR / (NEAR - FAR);
      const rows = [right.map((v, k) => v * fx - back[k] * sx), up.map((v, k) => v * f - back[k] * sh), back.map(v => v * A), back.map(v => -v)];
      rows.forEach((r, i) => {
        for (let k = 0; k < 3; k++) this.matrix[k * 4 + i] = r[k];
        this.matrix[12 + i] = -(r[0] * eye[0] + r[1] * eye[1] + r[2] * eye[2]) + (i === 2 ? B : 0);
      });
      this.focal = this.h / (2 * this.slope);           // CSS pixels per unit at distance 1
    }

    project(p) {                                        // to CSS pixels, plus the distance ahead
      const m = this.matrix, x = p[0], y = p[1], z = p[2];
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      return {
        x: ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) / 2 * this.w,
        y: (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) / 2 * this.h, depth: w,
      };
    }
    ray(px, py) {                                       // direction through a pixel, one unit ahead
      const nx = px / this.w * 2 - 1 - this.shift[0], ny = 1 - py / this.h * 2 - this.shift[1];
      return [0, 1, 2].map(k => -this.back[k] + this.right[k] * nx * this.slope * this.w / this.h + this.up[k] * ny * this.slope);
    }
    ground(px, py, level) {                             // where that ray meets the ground, or null
      const d = this.ray(px, py), t = (level - this.eye[1]) / d[1];
      return t > 0 && Number.isFinite(t) ? [this.eye[0] + d[0] * t, level, this.eye[2] + d[2] * t] : null;
    }
  };
});
