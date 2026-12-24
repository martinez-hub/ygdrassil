/* Draws the world with WebGL 2. Smoke goes into a small buffer; the dead wood
   is solid and hides what is behind it; everything alive is added as light in a
   high-range buffer, which then blooms and is tone mapped. */
(function () {
  'use strict';

  const SEGMENTS = 30, VALUES_WIDTH = 64, BLOOM = 5, PUFFS = 40, MOTES = 620;
  const { GROUND, FIELD } = Tree;
  const HEAD = `#version 300 es
    precision highp float; precision highp sampler2D;
    // Graphics cards round differently: a cosine or a unit vector may come out a hair
    // too long, and then a power of a negative number is not a number at all. One such
    // pixel would grow into a square in the glow. So: only these, never the bare ones.
    float raise(float x,float y){ return pow(max(x,0.),y); }
    vec3 dir(vec3 v){ return v/max(length(v),1e-6); }
    vec2 dir(vec2 v){ return v/max(length(v),1e-6); }
    float bend(float x){ return tanh(clamp(x,-9.,9.)); }              // tanh of large numbers overflows
    vec3 sound(vec3 c){ return vec3(c.r<1e3?max(c.r,0.):0.,c.g<1e3?max(c.g,0.):0.,c.b<1e3?max(c.b,0.):0.); }`;
  const QUAD = `${HEAD} out vec2 uv; void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); uv=p; gl_Position=vec4(p*2.-1.,0,1); }`;
  // Shared by everything that stands in the world.
  const WORLD = `${HEAD}
    uniform mat4 camera; uniform vec3 eye; uniform vec2 res; uniform float time, grow, fell, focal, dist, top;
    const float GROUND=${GROUND.toFixed(1)}, FIELD=${FIELD.toFixed(1)};
    // Near things are brighter than far ones: most of the sense of depth comes from here.
    float depthLight(float w){ return clamp(1.12-(w-dist)/1050.,.26,1.5)*smoothstep(8.,70.,w); }
    // Tips sway in the wind; the trunk hardly moves.
    vec3 wind(vec3 p,float phase,float seed){ float k=smoothstep(.6,1.,phase); k*=k;
      return vec3(sin(time*.7+p.y*.011+seed*1.7),.45*cos(time*.56+p.x*.012+seed*2.3),sin(time*.61+p.z*.012+seed*2.9))*12.*k; }`;
  const LAND = `
    uniform sampler2D field;            // log-odds of class B over the input space
    float odds(vec2 xz){ return texture(field,xz/FIELD*.5+.5).r; }
    float land(vec2 xz){ return GROUND+34.*bend(odds(xz)*.22); }`;
  const NOISE = `
    float h(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
    float n(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
      return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+1.),f.x),f.y); }
    float fbm(vec2 p){ float s=0.,a=.5; for(int i=0;i<4;i++){ s+=a*n(p); p=mat2(1.6,1.2,-1.2,1.6)*p; a*=.5; } return s; }`;

  const STRAND_VS = `${WORLD}
    layout(location=0) in vec2 strip;   // along the strand 0..1, across it -1..1
    layout(location=1) in vec4 a;       // Bézier point 0, slot
    layout(location=2) in vec4 b;       // point 1, seed
    layout(location=3) in vec4 c;       // point 2, spread
    layout(location=4) in vec4 d;       // point 3, width
    layout(location=5) in vec4 path;    // phase at start, phase at end, overshoot, taper
    uniform sampler2D values;           // per slot: signed strength -1..1, focus
    out float side; out vec3 colour;
    vec3 curve(float t){
      float s=min(t,1.), u=1.-s;
      vec3 p=u*u*u*a.xyz+3.*u*u*s*b.xyz+3.*u*s*s*c.xyz+s*s*s*d.xyz;
      if(t>1.){ vec3 e=dir(d.xyz-c.xyz+vec3(.01)); float k=(t-1.)*140.; p+=e*k+vec3(0,k*k*.0018,0); }
      return p;
    }
    void main(){
      int slot=int(a.w); vec4 v=texelFetch(values,ivec2(slot%${VALUES_WIDTH},slot/${VALUES_WIDTH}),0);
      float seed=b.w, taper=path.w, t=strip.x*(1.+path.z), s=min(t,1.), phase=mix(path.x,path.y,s);
      vec3 p=curve(t), q=curve(t+.015), along=dir(q-p+1e-4);
      vec3 n1=dir(cross(along,vec3(.31,.2,.93))), n2=cross(along,n1);
      float open=taper>.5 ? s : sin(3.14159*s)+max(t-1.,0.), turn=seed*44.+t*2.6;
      vec3 off=(n1*cos(turn)+n2*sin(turn))*c.w*open*(.55+.6*fract(seed*17.)+.25*sin(t*6.+seed*43.+time*.55));
      vec3 blow=wind(p,phase,seed); p+=off+blow; q+=off+blow;
      // Felled: strands come loose at different moments and fall to the ground.
      float gone=clamp(fell*1.7-seed*.7,0.,1.), drop=gone*gone;
      vec3 rest=vec3(1.+.5*fract(seed*7.3)*drop,1,1.+.5*fract(seed*5.1)*drop);
      p=mix(p*rest,vec3(p.x*rest.x,GROUND+5.+8.*seed,p.z*rest.z),drop); q=mix(q*rest,vec3(q.x*rest.x,GROUND+5.+8.*seed,q.z*rest.z),drop);

      float m=abs(v.x), bright=taper>.5 ? .02+.34*raise(m,1.2) : .006+.36*raise(m,1.6);
      float wave=raise(.5+.5*cos(6.28318*(phase*1.25-time*.3)+seed*1.1),4.);
      bright*=(.55+.95*wave)*v.y*smoothstep(grow,grow-.07,phase)*(1.-smoothstep(.45,1.,gone));
      bright*=1.+2.5*smoothstep(.09,0.,abs(grow-.05-phase))*step(grow,1.05);
      if(t>1.) bright*=1.5*raise(max(1.-(t-1.)/path.z,0.),1.2);
      if(taper>.5) bright*=mix(1.2,0.,smoothstep(.35,1.,s))*mix(.45,1.,smoothstep(0.,.16,s));
      vec3 lit=v.x>0. ? vec3(.62,.93,.03) : vec3(.05,.80,.55);
      colour=mix(vec3(.30,.42,.27),lit,smoothstep(.0,.3,m))*bright;
      colour=mix(colour,vec3(dot(colour,vec3(.4))),gone*.8);

      vec4 P=camera*vec4(p,1), Q=camera*vec4(q,1);
      vec2 way=(Q.xy/max(Q.w,1.)-P.xy/max(P.w,1.))*res, across=dir(vec2(-way.y,way.x)+1e-5);
      float w=d.w*mix(1.,mix(1.5,.4,s),taper)*focal/max(P.w,1.), thin=1.1*max(res.y/900.,1.);
      colour*=min(w/thin,1.)*depthLight(P.w)*(1.-.62*top);  // seen from above, the tree makes way for the ground
      w=clamp(w,thin,60.);
      P.xy+=across*strip.y*w*1.9*2./res*P.w; side=strip.y; gl_Position=P;
    }`;
  const STRAND_FS = `${HEAD} in float side; in vec3 colour; out vec4 o;
    void main(){ o=vec4(colour*(exp(-side*side*4.6)-.01),0); }`;

  const NODE_VS = `${WORLD}
    layout(location=0) in vec4 at; layout(location=1) in vec2 state; out vec2 k; // position and size; |activation|, focus
    void main(){ gl_Position=camera*vec4(at.xyz,1); float w=max(gl_Position.w,1.), phase=.12+.5*at.y/590.;
      k=vec2(state.x,state.y*smoothstep(grow,grow-.05,phase)*(1.-smoothstep(0.,.3,fell))*depthLight(w));
      gl_PointSize=clamp((6.5+7.5*state.x)*at.w*focal/w,5.*min(at.w*1.3,1.),90.); }`;
  const NODE_FS = `${HEAD} in vec2 k; out vec4 o;
    void main(){ float d=length(gl_PointCoord-.5)*2.; float a=smoothstep(.42,.28,d)+.35*exp(-d*d*7.);
      o=vec4(mix(vec3(.45,.62,.36),vec3(1.1,1.3,.85),k.x)*a*k.y*smoothstep(1.,.85,d),0); }`;

  // state of a data point: probability of its true class (negative for class A), wrong, training, singled out
  const LEAF_VS = `${WORLD} ${LAND}
    layout(location=0) in vec4 at; layout(location=1) in vec4 state; out vec4 c; out vec2 turn;
    void main(){
      float seed=at.w, sure=abs(state.x); vec3 p=at.xyz+wind(at.xyz,.96,seed);
      // Felled leaves rock their way down to the landscape.
      float f=clamp(fell*1.75-seed*.75,0.,1.);
      p.xz+=vec2(sin(f*9.+seed*40.),cos(f*8.+seed*31.))*34.*f; p.y=mix(p.y,land(p.xz)+5.,f*f*(3.-2.*f));
      gl_Position=camera*vec4(p,1); float w=max(gl_Position.w,1.);
      vec3 lit=state.x>0. ? vec3(.70,1.,.06) : vec3(.07,.95,.68);
      float twinkle=.78+.22*sin(time*(1.+seed)+seed*50.);
      vec3 colour=mix(lit*(.10+.62*sure*sure)*twinkle,vec3(2.,1.75,1.3),state.y);
      colour*=smoothstep(.98,1.1,grow+.05*seed)*(1.-smoothstep(.86,1.,f))*depthLight(w)*state.w;
      c=vec4(colour,1); float spin=seed*6.28+sin(time*.8+seed*20.)*.5+f*7.; turn=vec2(cos(spin),sin(spin));
      gl_PointSize=clamp((8.5+3.*state.y)*min(state.w,1.7)*focal/w,2.5,120.); }`;
  const LEAF_FS = `${HEAD} in vec4 c; in vec2 turn; out vec4 o;
    void main(){ vec2 p=(gl_PointCoord-.5)*2.; p=vec2(p.x*turn.x-p.y*turn.y,p.x*turn.y+p.y*turn.x);
      float edge=abs(p.y)-.42*(1.-p.x*p.x), a=smoothstep(.1,-.12,edge)*step(abs(p.x),1.);
      o=vec4(c.rgb*a*(.65+.5*smoothstep(.12,0.,abs(p.y))),0); }`;

  const EMBER_VS = `${WORLD} ${LAND}
    layout(location=0) in vec2 at; layout(location=1) in vec4 state; out vec3 c; out vec2 kind;
    void main(){ vec3 p=vec3(at.x,land(at)+4.,at.y); gl_Position=camera*vec4(p,1); float w=max(gl_Position.w,1.);
      vec3 lit=state.x>0. ? vec3(.62,.86,.05) : vec3(.06,.78,.56);
      c=mix(lit*.62,vec3(1.5,1.4,1.15),max(state.y,step(1.5,state.w)))*depthLight(w)*(.35+.65*(1.-fell))*smoothstep(0.,.25,grow); kind=state.yz;
      gl_PointSize=clamp((state.y>.5?17.:7.5)*focal/w,2.5,60.); }`;
  const EMBER_FS = `${HEAD} in vec3 c; in vec2 kind; out vec4 o;
    void main(){ vec2 p=abs(gl_PointCoord-.5)*2.; float d=length(p), dotted=kind.y>.5 ? smoothstep(.8,.5,d) : smoothstep(.72,.6,max(p.x,p.y));
      float ring=smoothstep(.16,.04,abs(d-.8))+smoothstep(.3,.15,d); o=vec4(c*(kind.x>.5 ? ring : dotted),0); }`;

  const LAND_VS = `${WORLD} ${LAND} out vec2 xz; out float m, w;
    void main(){ int cell=gl_VertexID/6, k=gl_VertexID%6; ivec2 q=ivec2(cell%95,cell/95)+ivec2(k==1||k==3||k==4,k==2||k==4||k==5);
      xz=(vec2(q)/95.*2.-1.)*FIELD; m=odds(xz); gl_Position=camera*vec4(xz.x,land(xz),xz.y,1); w=gl_Position.w; }`;
  const LAND_FS = `${WORLD} in vec2 xz; in float m, w; out vec4 o; uniform float alive;
    float line(float v,float width){ float f=max(fwidth(v),1e-4); return smoothstep(width+1.,width,abs(fract(v-.5)-.5)/f)*smoothstep(1.4,.5,f); }
    void main(){
      float r=length(xz)/FIELD, fade=smoothstep(1.02,.45,r)*depthLight(w)*smoothstep(0.,.3,grow);
      vec3 side=mix(vec3(.02,.36,.26),vec3(.27,.38,.02),smoothstep(-1.2,1.2,m));
      float grid=max(line(xz.x/62.,0.),line(xz.y/62.,0.)), level=line(m/3.,.2);
      vec3 c=side*(.13+.20*grid+.5*level*alive);
      float edge=abs(m)/max(fwidth(m),1e-4);                    // the boundary, where P(B) is one half
      c+=vec3(.85,.86,.66)*smoothstep(2.2,.6,edge)*alive*.75;
      c*=1.+.9*exp(-r*r*14.)*alive;                             // light spilling from the roots
      o=vec4(c*fade*(1.+.9*top),0); }`;

  const WOOD_VS = `${WORLD} layout(location=0) in vec3 at; layout(location=1) in vec4 normal; out vec3 p, face;
    void main(){ p=at; face=normal.xyz; float w=max((camera*vec4(p,1)).w,1.);
      p+=face*max(.8*w/focal-normal.w,0.); gl_Position=camera*vec4(p,1); }`;                 // twigs never get thinner than a pixel or so
  const WOOD_FS = `${WORLD} ${NOISE} ${LAND} in vec3 p, face; out vec4 o; uniform float alive;
    void main(){
      if(p.y<land(p.xz)) discard;             // roots go into the ground
      vec3 N=dir(face), V=dir(eye-p); float bark=.55+.9*n1(p);
      vec3 side=mix(vec3(.34,.50,.10),vec3(.04,.46,.34),smoothstep(-170.,170.,p.x));
      float rim=raise(1.-max(dot(N,V),0.),2.6);
      vec3 core=vec3(0,p.y,0)-p; float near=dot(core,core); core=dir(core+vec3(0,1.,0));
      float glow=max(dot(N,core)*.75+.25,0.)/(1.+near/16000.);
      vec3 c=vec3(.006,.009,.006)+side*rim*(.035+.10*alive)*bark+side*glow*.20*alive*bark;
      c*=clamp(1.2-(length(eye-p)-dist)/1300.,.3,1.3);
      o=vec4(c,1); }`.replace('n1(p)', 'n(vec2(atan(p.x,p.z)*26.,p.y*.045))');

  const PUFF_VS = `${WORLD} layout(location=0) in vec4 at; layout(location=1) in vec2 look; out vec2 q; out vec3 tint; out float seed;
    void main(){ vec2 c=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.; q=c; seed=look.x;
      vec4 P=camera*vec4(at.xyz+vec3(sin(time*.05+seed*9.),0,cos(time*.04+seed*7.))*16.,1);
      P.xy+=c*at.w*focal/res*2.; gl_Position=P;
      tint=mix(vec3(.105,.165,.055),vec3(.010,.150,.108),smoothstep(-150.,150.,at.x))*look.y*smoothstep(40.,320.,P.w)*mix(.35,1.,smoothstep(300.,1500.,dist)); }`;
  const PUFF_FS = `${HEAD} ${NOISE} in vec2 q; in vec3 tint; in float seed; out vec4 o; uniform float time, alive;
    void main(){ float r=length(q); if(r>1.) discard; vec2 p=q*1.7+seed*31.; float w=fbm(p+time*.018);
      o=vec4(tint*raise(1.-r*r,1.6)*smoothstep(.28,.82,fbm(p*1.25+w*1.8-time*.01))*mix(.3,1.,alive),1); }`;
  const MOTE_VS = `${WORLD} layout(location=0) in vec4 at; out float k;
    void main(){ bool star=at.w<0.; float s=abs(at.w); vec3 p=at.xyz;
      if(!star){ p.y=GROUND+mod(p.y+time*(5.+9.*s),1000.); p.x+=sin(time*.2+s*60.)*24.; p.z+=cos(time*.17+s*47.)*24.; }
      gl_Position=camera*vec4(p,1); float w=max(gl_Position.w,1.);
      k=star ? .10+.25*s*s : (.10+.30*s)*(.6+.4*sin(time*1.3+s*80.))*smoothstep(20.,160.,w)*smoothstep(970.,700.,p.y);
      gl_PointSize=star ? 1.+1.6*s : clamp((1.6+2.4*s)*focal/w,1.,14.); }`;
  const MOTE_FS = `${HEAD} in float k; out vec4 o;
    void main(){ float d=length(gl_PointCoord-.5)*2.; o=vec4(vec3(.62,.80,.52)*k*smoothstep(1.,.2,d),0); }`;

  const COPY_FS = `${HEAD} in vec2 uv; out vec4 o; uniform sampler2D img; void main(){ o=texture(img,uv); }`;
  const DOWN_FS = `${HEAD} in vec2 uv; out vec4 o; uniform sampler2D img; uniform vec2 texel;
    void main(){ vec3 s=sound(texture(img,uv).rgb)*4.;
      for(int i=0;i<4;i++) s+=sound(texture(img,uv+texel*vec2(i<2?-1:1,(i&1)==0?-1:1)).rgb);
      o=vec4(s/8.,1); }`;
  const UP_FS = `${HEAD} in vec2 uv; out vec4 o; uniform sampler2D img; uniform vec2 texel; uniform float gain;
    void main(){ vec3 s=vec3(0);
      for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++) s+=texture(img,uv+texel*vec2(x,y)).rgb*float((2-abs(x))*(2-abs(y)));
      o=vec4(s/16.*gain,1); }`;
  const FINAL_FS = `${HEAD} in vec2 uv; out vec4 o; uniform sampler2D scene, bloom;
    void main(){
      vec3 b=texture(bloom,uv).rgb; float around=dot(b,vec3(.3,.6,.1));
      // Like an eye, less sensitive where the surroundings are bright: colours survive the glare.
      vec3 c=sound(texture(scene,uv).rgb)*1.5/(1.+.19*around)+b*.42/(1.+.34*around);
      c+=vec3(.75,1.,.55)*raise(max(c.g-1.,0.),1.3)*.35;          // the hottest cores go pale
      vec2 v=uv-.5; c*=1.-.5*dot(v,v);
      c=1.-exp(-c*1.35); c+=vec3(.012,.016,.011);
      float g=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453);
      o=vec4(c+(g-.5)/255.,1); }`;

  class Renderer {
    constructor(canvas, wood, grid) {
      const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' });
      if (!gl) throw new Error('WebGL 2 is not available');
      Object.assign(this, { canvas, gl, grid, quality: 1, targets: null });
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
      this.programs = {
        strand: program(STRAND_VS, STRAND_FS), node: program(NODE_VS, NODE_FS), leaf: program(LEAF_VS, LEAF_FS),
        ember: program(EMBER_VS, EMBER_FS), land: program(LAND_VS, LAND_FS), wood: program(WOOD_VS, WOOD_FS),
        puff: program(PUFF_VS, PUFF_FS), mote: program(MOTE_VS, MOTE_FS), copy: program(QUAD, COPY_FS),
        down: program(QUAD, DOWN_FS), up: program(QUAD, UP_FS), final: program(QUAD, FINAL_FS),
      };

      const buffer = this.buffer = (data, usage = gl.STATIC_DRAW, kind = gl.ARRAY_BUFFER) => {
        const b = gl.createBuffer(); gl.bindBuffer(kind, b); gl.bufferData(kind, data, usage); return b;
      };
      // vao(): each entry is [buffer, floats per vertex, then [location, size, offset, per instance]…]
      const vao = this.vao = (...sources) => {
        const v = gl.createVertexArray(); gl.bindVertexArray(v);
        for (const [b, stride, ...fields] of sources) {
          gl.bindBuffer(gl.ARRAY_BUFFER, b);
          for (const [where, size, offset, each] of fields) {
            gl.enableVertexAttribArray(where); gl.vertexAttribPointer(where, size, gl.FLOAT, false, stride * 4, offset * 4);
            if (each) gl.vertexAttribDivisor(where, 1);
          }
        }
        return v;
      };
      const strip = [];
      for (let i = 0; i <= SEGMENTS; i++) strip.push(i / SEGMENTS, -1, i / SEGMENTS, 1);
      const stripBuffer = buffer(new Float32Array(strip));
      this.ribbons = b => vao([stripBuffer, 2, [0, 2, 0]], [b, Tree.FLOATS, ...[0, 1, 2, 3, 4].map(i => [i + 1, 4, i * 4, true])]);
      this.empty = gl.createVertexArray();
      this.feedBuffer = buffer(new Float32Array(0), gl.DYNAMIC_DRAW); this.feedVao = this.ribbons(this.feedBuffer); this.feedCount = 0;
      const rand = Net.rng(8);
      this.woodVao = vao([buffer(wood.vertex), 7, [0, 3, 0], [1, 4, 3]]);
      buffer(wood.index, gl.STATIC_DRAW, gl.ELEMENT_ARRAY_BUFFER); this.woodCount = wood.index.length;

      const puffs = [], motes = [];
      for (let i = 0; i < PUFFS; i++) {                 // a hollow cloud around the crown and trunk
        const a = 2 * Math.PI * (i * 0.618034), low = i % 3 === 0, r = low ? 150 + 150 * rand() : 210 + 250 * rand();
        puffs.push(Math.sin(a) * r, low ? 90 + 230 * rand() : 370 + 420 * rand(), Math.cos(a) * r, 170 + 150 * rand(), rand(), 0.55 + 0.6 * rand());
      }
      for (let i = 0; i < MOTES; i++) {
        const a = 2 * Math.PI * rand(), h = 2 * rand() - 1, s = Math.sqrt(1 - h * h);
        if (i < 420) motes.push(5200 * s * Math.sin(a), 5200 * h, 5200 * s * Math.cos(a), -0.05 - 0.95 * rand());
        else { const r = 620 * Math.sqrt(rand()); motes.push(r * Math.sin(a), 1000 * rand(), r * Math.cos(a), 0.05 + 0.95 * rand()); }
      }
      this.puffVao = vao([buffer(new Float32Array(puffs)), 6, [0, 4, 0, true], [1, 2, 4, true]]);
      this.moteVao = vao([buffer(new Float32Array(motes)), 4, [0, 4, 0]]);
      gl.bindVertexArray(null);

      this.field = new Float32Array(grid * grid);
      this.fieldTex = this.texture(gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, grid, grid, 0, gl.RED, gl.FLOAT, this.field);
    }

    // Takes a new tree in place of the old one. points: how many data points it has.
    plant(tree, points) {
      const { gl, buffer, vao } = this, rand = Net.rng(8);
      if (this.grown) { for (const b of this.grown.buffers) gl.deleteBuffer(b); for (const v of this.grown.vaos) gl.deleteVertexArray(v); gl.deleteTexture(this.valuesTex); }
      const strands = buffer(tree.strands), leaves = tree.leaves.length;
      this.tree = tree; this.points = points; this.leaves = leaves; this.embers = 0;
      const size = tree.nodes.map((row, l) => l === 0 && tree.picture ? Math.min(2.6, 34 / Math.max(tree.picture.w, tree.picture.h)) : Math.max(0.42, Math.min(1, Math.sqrt(48 / row.length))));
      const at = buffer(new Float32Array(tree.nodes.flatMap((row, l) => row.flatMap(p => [...p, size[l]])))), leafAt = buffer(new Float32Array(tree.leaves.flatMap(p => [...p, rand()])));
      this.nodeState = new Float32Array(tree.nodes.flat().length * 2).fill(1); this.nodeBuffer = buffer(this.nodeState, gl.DYNAMIC_DRAW);
      this.pointState = new Float32Array(Math.max(1, points) * 4); this.pointBuffer = buffer(this.pointState, gl.DYNAMIC_DRAW);
      this.emberBuffer = buffer(new Float32Array(Math.max(1, points) * 2), gl.DYNAMIC_DRAW);
      this.strandVao = this.ribbons(strands);
      this.nodeVao = vao([at, 4, [0, 4, 0]], [this.nodeBuffer, 2, [1, 2, 0]]);
      this.leafVao = vao([leafAt, 4, [0, 4, 0]], [this.pointBuffer, 4, [1, 4, 0]]);
      this.emberVao = vao([this.emberBuffer, 2, [0, 2, 0]], [this.pointBuffer, 4, [1, 4, 0]]);
      gl.bindVertexArray(null);
      this.grown = { buffers: [strands, at, leafAt, this.nodeBuffer, this.pointBuffer, this.emberBuffer], vaos: [this.strandVao, this.nodeVao, this.leafVao, this.emberVao] };
      this.valuesHeight = Math.ceil(tree.slots / VALUES_WIDTH);
      this.values = new Float32Array(VALUES_WIDTH * this.valuesHeight * 4);
      this.valuesTex = this.texture(gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, VALUES_WIDTH, this.valuesHeight, 0, gl.RGBA, gl.FLOAT, this.values);
      this.setFeed(new Float32Array(0));
    }

    texture(filter) {
      const { gl } = this, t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    }

    target(w, h, deep) {
      const { gl } = this, tex = this.texture(gl.LINEAR), fb = gl.createFramebuffer();
      w = Math.max(1, w | 0); h = Math.max(1, h | 0);
      if (this.hdr) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      let depth = null;
      if (deep) {
        depth = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
      }
      return { tex, fb, w, h, depth };
    }

    resize(cssWidth, cssHeight) {
      // Never draw more than about four million pixels, whatever the screen.
      const wanted = Math.min(self.devicePixelRatio || 1, 2) * this.quality;
      const px = Math.min(wanted, Math.sqrt(4e6 / Math.max(1, cssWidth * cssHeight)));
      const w = Math.max(1, Math.round(cssWidth * px)), h = Math.max(1, Math.round(cssHeight * px));
      if (this.targets && w === this.canvas.width && h === this.canvas.height) return;
      this.canvas.width = w; this.canvas.height = h;
      const { gl } = this;
      if (this.targets) for (const t of this.targets.all) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fb); if (t.depth) gl.deleteRenderbuffer(t.depth); }
      const scene = this.target(w, h, true), smoke = this.target(w / 4, h / 4), bloom = [];
      for (let i = 1; i <= BLOOM; i++) bloom.push(this.target(w / 2 ** i, h / 2 ** i));
      this.targets = { scene, smoke, bloom, all: [scene, smoke, ...bloom] };
    }

    // Where the data points lie on the ground, and the threads from the observed one.
    setEmbers(xz) { const { gl } = this; this.embers = xz.length / 2; gl.bindBuffer(gl.ARRAY_BUFFER, this.emberBuffer); gl.bufferData(gl.ARRAY_BUFFER, xz, gl.DYNAMIC_DRAW); }
    setFeed(strands) {
      const { gl } = this; this.feedCount = strands.length / Tree.FLOATS;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.feedBuffer); gl.bufferData(gl.ARRAY_BUFFER, strands, gl.DYNAMIC_DRAW);
    }

    // o: { time, grow, fell }
    draw(camera, o) {
      const { gl, targets, programs: P, canvas } = this, { scene, smoke, bloom } = targets;
      const alive = Math.min(1, Math.max(0, o.grow)) * (1 - o.fell);
      const numbers = { ...o, alive, focal: camera.focal * canvas.height / camera.h, dist: camera.now.dist, top: Math.min(1, Math.max(0, (camera.now.pitch - 0.9) / 0.3)) };
      const into = t => { gl.bindFramebuffer(gl.FRAMEBUFFER, t ? t.fb : null); gl.viewport(0, 0, t ? t.w : canvas.width, t ? t.h : canvas.height); };
      const use = ({ p, at }, textures = {}) => {
        gl.useProgram(p);
        if (at.camera) gl.uniformMatrix4fv(at.camera, false, camera.matrix);
        if (at.eye) gl.uniform3fv(at.eye, camera.eye);
        if (at.res) gl.uniform2f(at.res, canvas.width, canvas.height);
        for (const k in numbers) if (at[k]) gl.uniform1f(at[k], numbers[k]);
        Object.entries(textures).forEach(([name, tex], i) => {
          gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(at[name], i);
        });
        return at;
      };
      const quad = () => { gl.bindVertexArray(this.empty); gl.drawArrays(gl.TRIANGLES, 0, 3); };

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.valuesTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, VALUES_WIDTH, this.valuesHeight, gl.RGBA, gl.FLOAT, this.values);
      gl.bindTexture(gl.TEXTURE_2D, this.fieldTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.grid, this.grid, gl.RED, gl.FLOAT, this.field);
      for (const [b, data] of [[this.nodeBuffer, this.nodeState], [this.pointBuffer, this.pointState]]) {
        gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
      }

      gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.clearColor(0, 0, 0, 1);
      into(smoke); gl.clear(gl.COLOR_BUFFER_BIT);
      use(P.puff); gl.bindVertexArray(this.puffVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, PUFFS);

      into(scene); gl.depthMask(true); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.disable(gl.BLEND); use(P.copy, { img: smoke.tex }); quad();
      gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE);
      use(P.wood, { field: this.fieldTex }); gl.bindVertexArray(this.woodVao); gl.drawElements(gl.TRIANGLES, this.woodCount, gl.UNSIGNED_INT, 0);

      // Light only ever adds, so it needs no sorting: it just stays behind the wood.
      gl.disable(gl.CULL_FACE); gl.depthMask(false); gl.enable(gl.BLEND);
      const points = (name, v, n) => { if (!n) return; use(P[name], P[name].at.field ? { field: this.fieldTex } : {}); gl.bindVertexArray(v); gl.drawArrays(gl.POINTS, 0, n); };
      points('mote', this.moteVao, MOTES);
      use(P.land, { field: this.fieldTex }); gl.bindVertexArray(this.empty); gl.drawArrays(gl.TRIANGLES, 0, 95 * 95 * 6);
      points('ember', this.emberVao, this.embers);
      use(P.strand, { values: this.valuesTex });
      for (const [v, n] of [[this.strandVao, this.tree.count], [this.feedVao, this.feedCount]]) {
        if (n) { gl.bindVertexArray(v); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (SEGMENTS + 1) * 2, n); }
      }
      points('leaf', this.leafVao, this.leaves);
      points('node', this.nodeVao, this.nodeState.length / 2);
      gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);

      let from = scene;
      for (const t of bloom) {
        into(t); const at = use(P.down, { img: from.tex }); gl.uniform2f(at.texel, 1 / from.w, 1 / from.h); quad(); from = t;
      }
      gl.enable(gl.BLEND);
      for (let i = BLOOM - 1; i > 0; i--) {
        into(bloom[i - 1]); const at = use(P.up, { img: bloom[i].tex });
        gl.uniform2f(at.texel, 1 / bloom[i].w, 1 / bloom[i].h); gl.uniform1f(at.gain, 0.85); quad();
      }
      gl.disable(gl.BLEND);
      into(null); use(P.final, { scene: scene.tex, bloom: bloom[0].tex }); quad();
    }

    // strength -1..1 and focus (1 is normal) for one connection, limb or root.
    set(slot, strength, focus) { this.values[slot * 4] = strength; this.values[slot * 4 + 1] = focus; }
  }

  self.Renderer = Renderer;
})();
