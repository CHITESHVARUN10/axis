/* The Axis hand: a posable 3D hand (and the mouse it lets go of), drawn with
   signed distance fields in WebGL2. Shadows are a halftone of tiny cursors.
   No dependencies. Exposes window.AxisHand. */
(() => {
'use strict';

const rad = d => d * Math.PI / 180;
const mix = (a, b, t) => a + (b - a) * t;

/* ================= skeleton =================
   Units are palm lengths. Wrist at the origin, x right, y up, z toward you,
   palm facing you, thumb on the left. Order follows MediaPipe's 21 landmarks. */
const BASE = [[-.285, .95, 0], [-.045, 1, .03], [.19, .945, .015], [.4, .83, -.03]];
const LEN = [[.47, .29, .23], [.53, .33, .24], [.49, .31, .235], [.38, .24, .205]];
const CMC = [-.17, .2, .07], TLEN = [.42, .33, .27];
const RADIUS = [.2, .185, .158, .138, .122, .15, .134, .124, .112, .152, .138, .127, .115, .148, .133, .123, .111, .138, .121, .112, .101];

/* A pose is 25 angles: for each finger, sideways lean then three bends; for
   the thumb, (lean, lift) for each of its three bones; then the wrist. */
const finger = (lean, a, b, c) => [lean, a, b, c];
const UP = [finger(-9, 6, 8, 5), finger(-1, 4, 7, 5), finger(8, 6, 8, 5), finger(19, 9, 9, 6)];
const DOWN = [finger(-3, 78, 98, 58), finger(0, 80, 100, 58), finger(3, 80, 100, 58), finger(8, 78, 98, 56)];
const pose = (thumb, i, m, r, p) => [...i, ...m, ...r, ...p, ...thumb];

const POSES = {
  open: pose([52, 12, 42, 8, 32, 4], ...UP),
  rest: pose([44, 22, 30, 20, 18, 16], finger(-6, 20, 26, 16), finger(0, 24, 30, 18), finger(6, 28, 33, 20), finger(14, 30, 34, 22)),
  pinch: pose([41, 45, 20, 48, 0, 34], finger(-6, 53, 55, 27), finger(0, 20, 22, 14), finger(8, 14, 16, 10), finger(18, 12, 14, 9)),
  rclick: pose([30, 52, 3, 51, -20, 36], finger(-11, 8, 12, 7), finger(1, 60, 61, 31), finger(7, 18, 20, 12), finger(18, 13, 14, 9)),
  v: pose([30, 50, -34, 52, -62, 20], finger(-15, 4, 5, 3), finger(9, 3, 5, 3), finger(4, 76, 96, 56), finger(9, 74, 94, 54)),
  three: pose([26, 52, -44, 50, -70, 16], finger(-13, 4, 6, 3), finger(0, 3, 5, 3), finger(13, 5, 7, 4), finger(12, 74, 94, 54)),
  one: pose([28, 54, -40, 50, -72, 12], finger(-6, 3, 5, 3), ...DOWN.slice(1)),
  fist: pose([30, 56, -40, 46, -76, 6], ...DOWN),
};

function lerpPose(a, b, t) {
  const A = typeof a === 'string' ? POSES[a] : a, B = typeof b === 'string' ? POSES[b] : b;
  return A.map((v, i) => mix(v, B[i], t));
}

/* Angles to 21 joint positions. */
function joints(q) {
  const J = [[0, 0, 0]];
  let [x, y, z] = CMC;
  J.push([x, y, z]);
  for (let b = 0; b < 3; b++) {
    const az = rad(q[16 + b * 2]), el = rad(q[17 + b * 2]);
    x -= Math.sin(az) * Math.cos(el) * TLEN[b];
    y += Math.cos(az) * Math.cos(el) * TLEN[b];
    z += Math.sin(el) * TLEN[b];
    J.push([x, y, z]);
  }
  for (let f = 0; f < 4; f++) {
    [x, y, z] = BASE[f];
    J.push([x, y, z]);
    const lean = rad(q[f * 4]);
    let bend = 0;
    for (let b = 0; b < 3; b++) {
      bend += rad(q[f * 4 + 1 + b]);
      x += Math.cos(bend) * Math.sin(lean) * LEN[f][b];
      y += Math.cos(bend) * Math.cos(lean) * LEN[f][b];
      z += Math.sin(bend) * LEN[f][b];
      J.push([x, y, z]);
    }
  }
  return J;
}

/* Place a posed hand on screen. `at` is where the palm centre goes, in CSS px.
   rx tips the fingers toward you, ry turns the hand, rz spins it on screen. */
const PALM = [0, .62, 0], EYE = 7;
function place(q, { x, y, s, rx = 0, ry = 0, rz = 0, bend = 0 }) {
  const [cx, sx, cy, sy, cz, sz] = [Math.cos(rad(rx)), Math.sin(rad(rx)), Math.cos(rad(ry)), Math.sin(rad(ry)), Math.cos(rad(rz)), Math.sin(rad(rz))];
  const put = ([a, b, c], r) => {
    a -= PALM[0]; b -= PALM[1]; c -= PALM[2];
    let X = a * cy + c * sy, Z = -a * sy + c * cy;           // turn
    let Y = b * cx - Z * sx; Z = b * sx + Z * cx;            // tip
    [X, Y] = [X * cz + Y * sz, -X * sz + Y * cz];            // spin, clockwise on screen
    const k = EYE / (EYE - Z) * s;
    return [x + X * k, y - Y * k, Z * k, r * k];
  };
  const J = joints(q).map((p, i) => put(p, RADIUS[i]));
  const a = rad(bend);
  const arm = [put([0, -.06, 0], .24), put([Math.sin(a) * 7, -7 * Math.cos(a), 0], .46)];
  return { J, arm, s };
}

const between = (J, a, b) => [(J[a][0] + J[b][0]) / 2, (J[a][1] + J[b][1]) / 2];

/* ================= shaders ================= */
const VERT = `#version 300 es
uniform vec4 uBox; uniform vec2 uView;
void main(){
  vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  vec2 p = mix(uBox.xy, uBox.zw, c) / uView;
  gl_Position = vec4(p.x*2.-1., 1.-p.y*2., 0., 1.);
}`;

const COMMON = `#version 300 es
precision highp float;
uniform vec2 uView; uniform float uRes, uLine, uCell;
uniform vec3 uInk, uTone;
out vec4 frag;

float cap(vec3 p, vec4 a, vec4 b){
  vec3 ba = b.xyz-a.xyz, pa = p-a.xyz;
  float t = clamp(dot(pa,ba)/max(dot(ba,ba),1e-4),0.,1.);
  return length(pa-ba*t)-mix(a.w,b.w,t);
}
float cap2(vec2 p, vec4 a, vec4 b){
  vec2 ba = b.xy-a.xy, pa = p-a.xy;
  float t = clamp(dot(pa,ba)/max(dot(ba,ba),1e-4),0.,1.);
  return length(pa-ba*t)-max(a.w,b.w);
}
float smin(float a, float b, float k){ float h = max(k-abs(a-b),0.)/k; return min(a,b)-h*h*k*.25; }

const vec2 AR[7] = vec2[7](vec2(5.,2.5),vec2(5.,19.3),vec2(9.1,15.4),vec2(12.,22.),vec2(14.7,20.8),vec2(11.8,14.3),vec2(17.5,14.3));
float arrow(vec2 p){
  float d = dot(p-AR[0],p-AR[0]), s = 1.;
  for(int i=0,j=6;i<7;j=i,i++){
    vec2 e = AR[j]-AR[i], w = p-AR[i];
    vec2 b = w-e*clamp(dot(w,e)/dot(e,e),0.,1.);
    d = min(d,dot(b,b));
    bvec3 c = bvec3(p.y>=AR[i].y, p.y<AR[j].y, e.x*w.y>e.y*w.x);
    if(all(c)||all(not(c))) s = -s;
  }
  return s*sqrt(d);
}
/* 0 = no ink, 1 = ink: a halftone screen whose dots are cursors. */
float halftone(vec2 p, float dark){
  vec2 q = p/uCell; float row = floor(q.y);
  q.x += mod(row,2.)*.5;
  q = fract(q);
  float d = arrow(vec2(10.6,12.)+(q-.5)*25.)/25.;
  float grow = mix(-.13,.085,dark);
  return (1.-smoothstep(-.6,.6,(d-grow)*uCell*uRes))*step(.02,dark);
}
const vec3 L = vec3(-.52,-.62,.587);
vec3 shade(vec3 n, vec2 p, vec3 base, vec3 tone, float shadow){
  float lum = dot(n,L)*.5+.5;
  lum = min(lum, mix(.36,1.,shadow));
  float dark = 1.-smoothstep(.2,.74,lum);
  return mix(base, tone, halftone(p,dark));
}
`;

const HAND = COMMON + `
uniform vec4 J[21], A[2];
uniform float uS, uFill, uAlpha;
uniform vec3 uSkin, uSleeve, uSleeveTone;
bool on[6];
float gPalm, gArm;

float palm(vec3 p){
  float d = cap(p, vec4(mix(J[0].xyz,J[5].xyz,.2),J[0].w*1.0), vec4(J[5].xyz,J[5].w*1.12));
  d = smin(d, cap(p, J[0], vec4(J[9].xyz,J[9].w*1.12)), uS*.16);
  d = smin(d, cap(p, J[0], vec4(J[13].xyz,J[13].w*1.12)), uS*.16);
  d = smin(d, cap(p, vec4(mix(J[0].xyz,J[17].xyz,.15),J[0].w), vec4(J[17].xyz,J[17].w*1.15)), uS*.16);
  d = smin(d, cap(p, J[1], J[2]), uS*.2);
  return d;
}
float arm(vec3 p){
  vec3 ax = A[1].xyz-A[0].xyz; float len = length(ax); ax /= len;
  vec3 q = p-A[0].xyz; float t = dot(q,ax); float r = length(q-ax*t);
  float cuff = uS*.07;
  vec2 c = vec2(r-A[0].w*1.32, abs(t-uS*.14)-uS*.13)+cuff;
  float d = length(max(c,0.))+min(max(c.x,c.y),0.)-cuff;
  vec2 b = vec2(r-mix(A[0].w*1.08,A[1].w,clamp(t/len,0.,1.)), uS*.2-t);
  return min(d, length(max(b,0.))+min(max(b.x,b.y),0.));
}
float gNear;
float map(vec3 p){
  float d = 1e5, f1 = 1e5, f2 = 1e5;
  gPalm = on[5] ? palm(p) : 1e5;
  d = gPalm;
  for(int f=0; f<5; f++){
    if(!on[f]) continue;
    int o = f*4+1;
    float a = f==0 ? 1e5 : cap(p,J[o],J[o+1]);
    float b = min(cap(p,J[o+1],J[o+2]), cap(p,J[o+2],J[o+3]));
    float body = f==0 ? smin(gPalm, cap(p,J[2],J[3]), uS*.05) : smin(gPalm, a, uS*.09);
    d = min(d, min(body,b));
    float raw = min(a,b);
    if(raw<f1){ f2=f1; f1=raw; } else if(raw<f2) f2=raw;
  }
  gNear = f2;
  gArm = arm(p);
  return min(d,gArm);
}
void main(){
  vec2 p = vec2(gl_FragCoord.x, uView.y*uRes-gl_FragCoord.y)/uRes;
  float w = uLine, near = 1e5, top = -1e5;
  /* The rays are parallel, so a finger this pixel can't reach can be skipped. */
  for(int f=0; f<5; f++){
    int o = f*4+1; float d = 1e5;
    for(int b=(f==0?1:0); b<3; b++) d = min(d, cap2(p,J[o+b],J[o+b+1]));
    on[f] = d < w+2.;
    if(on[f]) for(int b=0;b<4;b++) top = max(top, J[o+b].z+J[o+b].w);
    near = min(near,d);
  }
  float dp = 1e5;
  dp = min(dp, cap2(p,J[0],J[5])); dp = min(dp, cap2(p,J[0],J[9]));
  dp = min(dp, cap2(p,J[0],J[13])); dp = min(dp, cap2(p,J[0],J[17])); dp = min(dp, cap2(p,J[1],J[2]));
  on[5] = dp < uS*.12+w+2.;
  if(on[5]){ top = max(top, max(max(J[0].z+J[0].w,J[1].z+J[1].w),max(J[2].z+J[2].w,J[5].z+J[5].w))); top = max(top, max(J[9].z,J[17].z)+J[9].w*1.2); }
  float da = cap2(p,vec4(A[0].xyz,A[0].w*1.35),A[1]);
  if(da<w+2.) top = max(top, max(A[0].z+A[0].w*1.4, A[1].z+A[1].w));
  if(near>w+2. && !on[5] && da>w+2.) discard;
  if(da>uS*.4 && !on[5] && near>w+2.) discard;

  float z = top+w+uS*.12, bottom = -uS*2.2-w, edge = 0., prev = 1e5, low = 1e5;
  bool hit = false;
  vec3 q;
  for(int i=0;i<90;i++){
    q = vec3(p,z);
    float d = map(q);
    if(d<-.35){ z -= d*.8; prev = 0.; low = 1e5; continue; }
    if(d<.35){ hit = true; break; }
    if(d>prev && low<w+1.) edge = max(edge, 1.-smoothstep(w-.7/uRes,w+.7/uRes,low));
    if(d>prev) low = 1e5; else low = d;
    prev = d;
    z -= max(d*.86,uS*.018);
    if(z<bottom) break;
  }
  if(!hit && low<w+1.) edge = max(edge, 1.-smoothstep(w-.7/uRes,w+.7/uRes,low));
  if(!hit){ frag = vec4(uInk,1.)*edge*uAlpha; return; }

  float armD = gArm, crease = gNear;
  bool sleeve = armD<.6;
  const vec2 e = vec2(1.,-1.);
  vec3 n = normalize(e.xyy*map(q+e.xyy)+e.yyx*map(q+e.yyx)+e.yxy*map(q+e.yxy)+e.xxx*map(q+e.xxx));
  float lit = 1.;
  if(!sleeve){
    float t = uS*.07;
    for(int i=0;i<7;i++){ float d = map(q+L*t); lit = min(lit, .5+d/(t*.35)); if(lit<.02) break; t += max(d,uS*.05); }
    lit = clamp(lit,0.,1.);
  }
  vec3 col = sleeve ? shade(n,p,uSleeve,uSleeveTone,1.) : shade(n,p,uSkin,uTone,lit);
  float ink = 1.-smoothstep(.1,.16,n.z);
  if(!sleeve) ink = max(ink, 1.-smoothstep(w*.3,w*.3+1.,crease));
  ink = max(ink, edge);
  frag = vec4(mix(col,uInk,ink),1.)*mix(ink,1.,uFill)*uAlpha;
}`;

const MOUSE = COMMON + `
uniform vec4 uMouse;      /* x, y, half width, spin */
uniform vec2 uTilt;
uniform vec4 C[20];       /* cable: x, y, -, radius */
uniform vec3 uBody, uWheel, uCable;
mat3 R;
float body(vec3 p){
  p = R*(p-vec3(uMouse.xy,0.))/uMouse.z;
  vec2 o = abs(p.xy)/vec2(1.-.05*p.y,1.6);
  float r = pow(pow(o.x,2.7)+pow(o.y,2.7),1./2.7);
  float d = max(length(vec2(max(r-.62,0.)/.38, p.z/.62))-1., 0.)*.38;
  if(d<=0.) d = (length(vec2(max(r-.62,0.)/.38, p.z/.62))-1.)*.3;
  return d*uMouse.z*.9;
}
float wheel(vec3 p){
  p = R*(p-vec3(uMouse.xy,0.))/uMouse.z;
  p -= vec3(0.,-.86,.52);
  p.y -= clamp(p.y,-.17,.17);
  return (length(p)-.17)*uMouse.z;
}
float map(vec3 p){ return min(body(p),wheel(p)); }
void main(){
  vec2 p = vec2(gl_FragCoord.x, uView.y*uRes-gl_FragCoord.y)/uRes;
  float w = uLine;
  float cs = cos(uMouse.w), sn = sin(uMouse.w), ct = cos(uTilt.x), st = sin(uTilt.x), cu = cos(uTilt.y), su = sin(uTilt.y);
  R = mat3(cu,0.,su, 0.,1.,0., -su,0.,cu)*mat3(1.,0.,0., 0.,ct,st, 0.,-st,ct)*mat3(cs,-sn,0., sn,cs,0., 0.,0.,1.);
  vec4 col = vec4(0.);
  float dc = 1e5; for(int i=0;i<19;i++){ if(C[i+1].w<=0.) break;
    vec2 ba = C[i+1].xy-C[i].xy, pa = p-C[i].xy; float t = clamp(dot(pa,ba)/max(dot(ba,ba),1e-4),0.,1.);
    dc = min(dc, length(pa-ba*t)-mix(C[i].w,C[i+1].w,step(.5,t)));
  }
  float ca = 1.-smoothstep(w-.6,w+.6,dc);
  col = vec4(mix(uInk,uCable,1.-smoothstep(-.6,.6,dc)),1.)*ca;
  if(length(p-uMouse.xy) < uMouse.z*2.1+w){
    float z = uMouse.z*1.9, low = 1e5; bool hit = false; vec3 q, nearest;
    for(int i=0;i<60;i++){
      q = vec3(p,z); float d = map(q);
      if(d<.3){ hit = true; break; }
      if(d<low){ low = d; nearest = q; } z -= max(d*.85,.6);
      if(z<-uMouse.z*2.) break;
    }
    float edge = 0.;
    if(!hit && low<w*2.){                 /* true distance: the body is not a perfect distance field */
      vec2 g = vec2(map(nearest+vec3(1.,0.,0.))-map(nearest-vec3(1.,0.,0.)), map(nearest+vec3(0.,1.,0.))-map(nearest-vec3(0.,1.,0.)))*.5;
      low /= max(length(g),.2);
      edge = 1.-smoothstep(w-.7/uRes,w+.7/uRes,low);
    }
    if(hit){
      const vec2 e = vec2(1.,-1.);
      vec3 n = normalize(e.xyy*map(q+e.xyy)+e.yyx*map(q+e.yyx)+e.yxy*map(q+e.yxy)+e.xxx*map(q+e.xxx));
      bool wh = wheel(q)<.6;
      vec3 c = shade(n,p,wh?uWheel:uBody,wh?uInk:uTone,1.);
      vec3 l = R*(q-vec3(uMouse.xy,0.));
      float a = w*.42/uMouse.z; l /= uMouse.z;
      float line = 1e5;
      if(l.z>0.){
        float bar = -.28+.16*l.x*l.x;
        line = abs(l.y-bar);
        if(l.y<bar) line = min(line,abs(l.x));
      }
      float ink = 1.-smoothstep(.1,.16,n.z);
      if(!wh){ ink = max(ink, 1.-smoothstep(a,a+1.2/uMouse.z,line)); ink = max(ink, 1.-smoothstep(w*.7,w*.7+1.,wheel(q))); }
      col = vec4(mix(c,uInk,ink),1.);
    } else col = mix(col, vec4(uInk,1.), edge);
  }
  frag = col;
}`;

/* ================= renderer ================= */
const rgb = c => typeof c === 'string' ? [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16) / 255) : c;

function create(canvas) {
  const gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, powerPreference: 'high-performance' });
  if (!gl) return null;
  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    return sh;
  };
  const program = frag => {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, VERT)); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, frag));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const cache = {};
    return { p, u: name => name in cache ? cache[name] : (cache[name] = gl.getUniformLocation(p, name)) };
  };
  const handP = program(HAND), mouseP = program(MOUSE);
  gl.bindVertexArray(gl.createVertexArray());
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  let w = 0, h = 0, res = 1;

  const begin = (prog, box, c) => {
    gl.useProgram(prog.p);
    const u = prog.u;
    gl.uniform4f(u('uBox'), Math.max(0, box[0]), Math.max(0, box[1]), Math.min(w, box[2]), Math.min(h, box[3]));
    gl.uniform2f(u('uView'), w, h);
    gl.uniform1f(u('uRes'), res);
    gl.uniform1f(u('uLine'), c.line); gl.uniform1f(u('uCell'), c.cell);
    gl.uniform3fv(u('uInk'), rgb(c.ink)); gl.uniform3fv(u('uTone'), rgb(c.tone));
    return u;
  };
  const visible = b => b[2] > 0 && b[3] > 0 && b[0] < w && b[1] < h;

  return {
    resize(width, height, scale) {
      w = width; h = height; res = scale;
      canvas.width = Math.round(w * res); canvas.height = Math.round(h * res);
      gl.viewport(0, 0, canvas.width, canvas.height);
    },
    clear() { gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); },
    /* Draw only below `y` until called again without it. */
    below(y) {
      if (y === undefined) { gl.disable(gl.SCISSOR_TEST); return; }
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, canvas.width, Math.max(0, Math.round((h - y) * res)));
    },
    hand(placed, c) {
      const { J, arm, s } = placed, all = [...J, arm[0], arm[1]], m = c.line + s * .3;
      const box = [Math.min(...all.map(p => p[0])) - m, Math.min(...all.map(p => p[1])) - m, Math.max(...all.map(p => p[0])) + m, Math.max(...all.map(p => p[1])) + m];
      if (!visible(box)) return;
      const u = begin(handP, box, c);
      gl.uniform4fv(u('J'), J.flat()); gl.uniform4fv(u('A'), arm.flat());
      gl.uniform1f(u('uS'), s); gl.uniform1f(u('uFill'), c.fill ?? 1); gl.uniform1f(u('uAlpha'), c.alpha ?? 1);
      gl.uniform3fv(u('uSkin'), rgb(c.skin)); gl.uniform3fv(u('uSleeve'), rgb(c.sleeve)); gl.uniform3fv(u('uSleeveTone'), rgb(c.sleeveTone));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
    /* cable: up to 20 points [x, y, radius] */
    mouse(m, cable, c) {
      const pts = cable.slice(0, 20), pad = c.line + 30, r = m.size * 2.1;
      const xs = [...pts.map(p => p[0]), m.x - r, m.x + r], ys = [...pts.map(p => p[1]), m.y - r, m.y + r];
      const box = [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad];
      if (!visible(box)) return;
      const u = begin(mouseP, box, c), flat = new Float32Array(80);
      pts.forEach((p, i) => flat.set([p[0], p[1], 0, p[2]], i * 4));
      gl.uniform4fv(u('C'), flat);
      gl.uniform4f(u('uMouse'), m.x, m.y, m.size, rad(m.spin)); gl.uniform2f(u('uTilt'), rad(m.tip || 0), rad(m.turn || 0));
      gl.uniform3fv(u('uBody'), rgb(c.body)); gl.uniform3fv(u('uWheel'), rgb(c.wheel)); gl.uniform3fv(u('uCable'), rgb(c.cable));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
  };
}

window.AxisHand = { create, rgb, place, joints, lerpPose, between, POSES, RADIUS };
})();
