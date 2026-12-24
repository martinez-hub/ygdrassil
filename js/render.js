/* Draws the tree with WebGL 2: smoke, then strands as additive ribbons in a
   high-range buffer, then bloom, then tone mapping. */
(function () {
  'use strict';

  const SEGMENTS = 30, VALUES_WIDTH = 64, BLOOM = 5;
  const QUAD = `#version 300 es
    out vec2 uv; void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); uv=p; gl_Position=vec4(p*2.-1.,0,1); }`;

  const STRAND_VS = `#version 300 es
    layout(location=0) in vec2 strip;   // along the strand 0..1, across it -1..1
    layout(location=1) in vec4 ab;      // Bézier points 0 and 1
    layout(location=2) in vec4 cd;      // Bézier points 2 and 3
    layout(location=3) in vec4 look;    // slot, seed, spread, width
    layout(location=4) in vec4 path;    // phase at start, phase at end, overshoot, taper
    uniform highp sampler2D values;     // per slot: signed strength -1..1, focus
    uniform vec4 view; uniform vec2 res; uniform float time, grow, fell, px;
    out float side; out vec3 colour;
    vec2 curve(float t){
      float s=min(t,1.), u=1.-s;
      vec2 p=u*u*u*ab.xy+3.*u*u*s*ab.zw+3.*u*s*s*cd.xy+s*s*s*cd.zw;
      if(t>1.){ vec2 d=normalize(cd.zw-cd.xy+vec2(.01)); float e=(t-1.)*150.; p+=d*e+vec2(sign(d.x),-1.)*e*e*.0016; }
      return p;
    }
    void main(){
      int slot=int(look.x); vec4 v=texelFetch(values,ivec2(slot%${VALUES_WIDTH},slot/${VALUES_WIDTH}),0);
      float seed=look.y, taper=path.w, t=strip.x*(1.+path.z), s=min(t,1.);
      vec2 p=curve(t), d=curve(t+.012)-p, n=normalize(vec2(-d.y,d.x)+1e-5);
      float phase=mix(path.x,path.y,s);
      float open=taper>.5 ? s : sin(3.14159*s)+max(t-1.,0.);
      p+=n*look.z*open*((seed-.5)*2.+.45*sin(t*6.+seed*43.+time*.55));
      // Tips sway; the trunk hardly moves.
      float loose=smoothstep(.62,1.,phase);
      p+=vec2(sin(time*.7+p.y*.011+seed*1.7),.5*cos(time*.56+p.x*.012+seed*2.3))*13.*loose*loose;
      // Felled: strands come loose at different moments and drop.
      float gone=clamp(fell*1.9-seed*.9,0.,1.);
      p+=vec2(sin(seed*91.)*70.,(120.+260.*fract(seed*7.3)))*gone*gone;

      float m=abs(v.x), bright=taper>.5 ? .02+.30*pow(m,1.2) : .006+.35*pow(m,1.6);
      float wave=pow(.5+.5*cos(6.28318*(phase*1.25-time*.3)+seed*1.1),4.);
      bright*=.55+.95*wave;
      bright*=v.y*smoothstep(grow,grow-.07,phase)*(1.-gone);
      bright*=1.+2.5*smoothstep(.09,0.,abs(grow-.05-phase))*step(grow,1.05);
      if(t>1.) bright*=1.5*pow(max(1.-(t-1.)/path.z,0.),1.2);
      if(taper>.5) bright*=mix(1.2,0.,smoothstep(.3,1.,s))*mix(.45,1.,smoothstep(0.,.16,s));

      vec3 lit=v.x>0. ? vec3(.62,.93,.03) : vec3(.05,.80,.55);
      colour=mix(vec3(.30,.42,.27),lit,smoothstep(.0,.3,m))*bright;
      colour=mix(colour,vec3(dot(colour,vec3(.4))),gone*.8);

      float w=look.w*mix(1.,mix(1.5,.4,s),taper)*view.x, thin=1.15*px;
      colour*=min(w/thin,1.); w=max(w,thin);
      p=p*view.x+view.yz+n*strip.y*w*1.9; side=strip.y;
      gl_Position=vec4(p.x/res.x*2.-1.,1.-p.y/res.y*2.,0,1);
    }`;
  const STRAND_FS = `#version 300 es
    precision highp float; in float side; in vec3 colour; out vec4 o;
    void main(){ o=vec4(colour*(exp(-side*side*4.6)-.01),0); }`;

  const NODE_VS = `#version 300 es
    layout(location=0) in vec4 node;    // x, y, |activation|, focus
    uniform vec4 view; uniform vec2 res; uniform float grow, fell, px; out vec2 k;
    void main(){ vec2 p=node.xy*view.x+view.yz; float phase=.12+.5*(300.-node.y)/500.;
      k=vec2(node.z,node.w*smoothstep(grow,grow-.05,phase)*(1.-smoothstep(0.,.35,fell)));
      gl_PointSize=(3.+4.*node.z)*px*clamp(pow(view.x/px,.6),.75,2.2)*2.4;
      gl_Position=vec4(p.x/res.x*2.-1.,1.-p.y/res.y*2.,0,1); }`;
  const NODE_FS = `#version 300 es
    precision highp float; in vec2 k; out vec4 o;
    void main(){ float d=length(gl_PointCoord-.5)*2.; float a=smoothstep(.42,.28,d)+.35*exp(-d*d*7.);
      o=vec4(mix(vec3(.45,.62,.36),vec3(1.1,1.3,.85),k.x)*max(a,0.)*k.y,0); }`;

  const SMOKE_FS = `#version 300 es
    precision highp float; in vec2 uv; out vec4 o; uniform vec4 view; uniform vec2 res; uniform float time;
    float h(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
    float n(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
      return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+1.),f.x),f.y); }
    float fbm(vec2 p){ float s=0.,a=.5; for(int i=0;i<5;i++){ s+=a*n(p); p=mat2(1.6,1.2,-1.2,1.6)*p; a*=.5; } return s; }
    float blob(vec2 p,vec2 c,vec2 r){ vec2 d=(p-c)/r; return smoothstep(1.,.1,length(d)); }
    void main(){
      vec2 p=(vec2(uv.x,1.-uv.y)*res-view.yz)/view.x;
      vec2 q=p*.0052+vec2(0,time*.012); float w=fbm(q+vec2(time*.02,3.)), f=fbm(q*1.4+w*1.9);
      float crown=max(max(blob(p,vec2(-300,-60),vec2(390,330)),blob(p,vec2(290,-85),vec2(430,360))),blob(p,vec2(-10,-230),vec2(330,250)));
      float body=blob(p,vec2(10,80),vec2(260,330));
      vec3 c=mix(vec3(.105,.165,.062),vec3(.008,.135,.098),smoothstep(-190.,170.,p.x));
      o=vec4(c*crown*smoothstep(.22,.78,f)*1.75+vec3(.016,.095,.016)*body*(.4+f),1);
    }`;
  const DOWN_FS = `#version 300 es
    precision highp float; in vec2 uv; out vec4 o; uniform sampler2D img; uniform vec2 texel;
    void main(){ vec3 s=texture(img,uv).rgb*4.;
      for(int i=0;i<4;i++) s+=texture(img,uv+texel*vec2(i<2?-1:1,(i&1)==0?-1:1)).rgb;
      o=vec4(s/8.,1); }`;
  const UP_FS = `#version 300 es
    precision highp float; in vec2 uv; out vec4 o; uniform sampler2D img; uniform vec2 texel; uniform float gain;
    void main(){ vec3 s=vec3(0);
      for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++) s+=texture(img,uv+texel*vec2(x,y)).rgb*float((2-abs(x))*(2-abs(y)));
      o=vec4(s/16.*gain,1); }`;
  const FINAL_FS = `#version 300 es
    precision highp float; in vec2 uv; out vec4 o; uniform sampler2D scene, bloom, smoke, wood;
    uniform vec4 view, woodBox; uniform vec2 res; uniform float alive, time;
    void main(){
      vec2 p=(vec2(uv.x,1.-uv.y)*res-view.yz)/view.x, w=(p-woodBox.xy)/woodBox.zw;
      float inside=step(0.,w.x)*step(w.x,1.)*step(0.,w.y)*step(w.y,1.);
      float dark=texture(wood,w).r*inside;
      vec3 c=texture(smoke,uv).rgb*(1.-.96*dark)*mix(.22,1.,alive);
      c+=texture(scene,uv).rgb*1.5+texture(bloom,uv).rgb*.42;
      c+=vec3(.75,1.,.55)*pow(max(c.g-1.,0.),1.3)*.35;          // the hottest cores go pale
      c=1.-exp(-c*1.35); c+=vec3(.012,.016,.011);
      float g=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453);
      o=vec4(c+(g-.5)/255.,1);
    }`;

  class Renderer {
    constructor(canvas, tree, woodCanvas) {
      const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' });
      if (!gl) throw new Error('WebGL 2 is not available');
      this.canvas = canvas; this.gl = gl; this.tree = tree; this.quality = 1; this.targets = null;
      this.hdr = !!(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'));
      const program = (vs, fs) => {
        const p = gl.createProgram();
        for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
          const s = gl.createShader(type);
          gl.shaderSource(s, source); gl.compileShader(s);
          if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader failed');
          gl.attachShader(p, s);
        }
        gl.linkProgram(p);
        if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'link failed');
        const at = {};
        for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
          const { name } = gl.getActiveUniform(p, i); at[name] = gl.getUniformLocation(p, name);
        }
        return { p, at };
      };
      this.strandP = program(STRAND_VS, STRAND_FS); this.nodeP = program(NODE_VS, NODE_FS);
      this.smokeP = program(QUAD, SMOKE_FS); this.downP = program(QUAD, DOWN_FS);
      this.upP = program(QUAD, UP_FS); this.finalP = program(QUAD, FINAL_FS);

      const buffer = (data, usage) => {
        const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, usage); return b;
      };
      this.empty = gl.createVertexArray();
      this.strandVao = gl.createVertexArray(); gl.bindVertexArray(this.strandVao);
      const strip = [];
      for (let i = 0; i <= SEGMENTS; i++) strip.push(i / SEGMENTS, -1, i / SEGMENTS, 1);
      buffer(new Float32Array(strip), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      buffer(tree.strands, gl.STATIC_DRAW);
      for (let i = 0; i < 4; i++) {
        gl.enableVertexAttribArray(i + 1);
        gl.vertexAttribPointer(i + 1, 4, gl.FLOAT, false, Tree.FLOATS * 4, i * 16);
        gl.vertexAttribDivisor(i + 1, 1);
      }
      const neurons = tree.nodes.flat();
      this.nodeData = new Float32Array(neurons.length * 4);
      neurons.forEach((n, i) => this.nodeData.set([n.x, n.y, 0, 1], i * 4));
      this.nodeVao = gl.createVertexArray(); gl.bindVertexArray(this.nodeVao);
      this.nodeBuffer = buffer(this.nodeData, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);

      this.valuesHeight = Math.ceil(tree.slots / VALUES_WIDTH);
      this.values = new Float32Array(VALUES_WIDTH * this.valuesHeight * 4);
      this.valuesTex = this.texture(gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, VALUES_WIDTH, this.valuesHeight, 0, gl.RGBA, gl.FLOAT, this.values);
      this.woodTex = this.texture(gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, woodCanvas);
    }

    texture(filter) {
      const { gl } = this, t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    }

    target(w, h) {
      const { gl } = this, tex = this.texture(gl.LINEAR), fb = gl.createFramebuffer();
      w = Math.max(1, w | 0); h = Math.max(1, h | 0);
      if (this.hdr) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      return { tex, fb, w, h };
    }

    resize(cssWidth, cssHeight) {
      // Never draw more than about four million pixels, whatever the screen.
      const wanted = Math.min(self.devicePixelRatio || 1, 2) * this.quality;
      const px = Math.min(wanted, Math.sqrt(4e6 / Math.max(1, cssWidth * cssHeight)));
      const w = Math.max(1, Math.round(cssWidth * px)), h = Math.max(1, Math.round(cssHeight * px));
      if (this.targets && w === this.canvas.width && h === this.canvas.height) return;
      this.canvas.width = w; this.canvas.height = h; this.px = w / Math.max(1, cssWidth);
      const { gl } = this;
      if (this.targets) for (const t of this.targets.all) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fb); }
      const scene = this.target(w, h), smoke = this.target(w / 4, h / 4), bloom = [];
      for (let i = 1; i <= BLOOM; i++) bloom.push(this.target(w / 2 ** i, h / 2 ** i));
      this.targets = { scene, smoke, bloom, all: [scene, smoke, ...bloom] };
    }

    // view: { k, x, y } in CSS pixels. o: { time, grow, fell }.
    draw(view, o) {
      const { gl, targets, px } = this, { scene, smoke, bloom } = targets;
      const v = [view.k * px, view.x * px, view.y * px, 0];
      const into = t => { gl.bindFramebuffer(gl.FRAMEBUFFER, t ? t.fb : null); gl.viewport(0, 0, t ? t.w : this.canvas.width, t ? t.h : this.canvas.height); };
      const use = ({ p, at }, textures = {}) => {
        gl.useProgram(p);
        if (at.view) gl.uniform4fv(at.view, v);
        if (at.res) gl.uniform2f(at.res, this.canvas.width, this.canvas.height);
        if (at.px) gl.uniform1f(at.px, px);
        for (const k of ['time', 'grow', 'fell']) if (at[k]) gl.uniform1f(at[k], o[k]);
        Object.entries(textures).forEach(([name, tex], i) => {
          gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(at[name], i);
        });
        return at;
      };
      const quad = () => { gl.bindVertexArray(this.empty); gl.drawArrays(gl.TRIANGLES, 0, 3); };

      gl.disable(gl.BLEND);
      into(smoke); use(this.smokeP); quad();

      into(scene); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
      use(this.strandP, { values: this.valuesTex });
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, VALUES_WIDTH, this.valuesHeight, gl.RGBA, gl.FLOAT, this.values);
      gl.bindVertexArray(this.strandVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (SEGMENTS + 1) * 2, this.tree.count);
      use(this.nodeP);
      gl.bindVertexArray(this.nodeVao); gl.bindBuffer(gl.ARRAY_BUFFER, this.nodeBuffer);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.nodeData);
      gl.drawArrays(gl.POINTS, 0, this.nodeData.length / 4);

      gl.disable(gl.BLEND);
      let from = scene;
      for (const t of bloom) {
        into(t); const at = use(this.downP, { img: from.tex }); gl.uniform2f(at.texel, 1 / from.w, 1 / from.h); quad(); from = t;
      }
      gl.enable(gl.BLEND);
      for (let i = BLOOM - 1; i > 0; i--) {
        into(bloom[i - 1]); const at = use(this.upP, { img: bloom[i].tex });
        gl.uniform2f(at.texel, 1 / bloom[i].w, 1 / bloom[i].h); gl.uniform1f(at.gain, 0.85); quad();
      }
      gl.disable(gl.BLEND);
      into(null);
      const at = use(this.finalP, { scene: scene.tex, bloom: bloom[0].tex, smoke: smoke.tex, wood: this.woodTex });
      const box = Tree.WOOD; gl.uniform4f(at.woodBox, box.x, box.y, box.w, box.h);
      gl.uniform1f(at.alive, Math.min(1, Math.max(0, o.grow)) * (1 - o.fell)); quad();
    }

    // strength -1..1 and focus (1 is normal) for one connection, limb or root.
    set(slot, strength, focus) { this.values[slot * 4] = strength; this.values[slot * 4 + 1] = focus; }
  }

  self.Renderer = Renderer;
})();
