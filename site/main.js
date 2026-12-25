/* Axis landing page. Scrolling operates one hand; the hand operates the page.
   Every transition is the gesture it teaches. No dependencies. */
(() => {
'use strict';

const H = window.AxisHand;
const $ = (s, p = document) => p.querySelector(s);
const $$ = (s, p = document) => [...p.querySelectorAll(s)];
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = t => t * t * t * (t * (t * 6 - 15) + 10);
const out = t => 1 - Math.pow(1 - t, 3);
const TAU = Math.PI * 2;
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

const TOMATO = '#ff5631', COBALT = '#2b3df0', SUN = '#ffc91f', PINK = '#ffabd9',
      LEAF = '#0a7d55', PAPER = '#f3f4fa', ICE = '#bfd6ff', INK = '#14122b', WALL = '#37346b';

/* ================= the script =================
   P is how many screens you have scrolled. */
const SCENES = [
  // name, where it rests, text colour, background, hand shading, sleeve
  ['hero',   0,     INK,   TOMATO, TOMATO, COBALT],
  ['move',   1.5,   PAPER, COBALT, COBALT, SUN],
  ['click',  2.8,   INK,   SUN,    TOMATO, COBALT],
  ['drag',   4.0,   INK,   PINK,   TOMATO, COBALT],
  ['rclick', 5.2,   PAPER, LEAF,   LEAF,   SUN],
  ['scroll', 6.5,   INK,   PAPER,  COBALT, TOMATO],
  ['swipe',  7.9,   PAPER, INK,    COBALT, TOMATO],
  ['freeze', 10.15, INK,   ICE,    COBALT, TOMATO],
  ['steady', 11.45, PAPER, INK,    COBALT, SUN],
  ['how',    12.75, INK,   PAPER,  TOMATO, COBALT],
].map(([name, rest, fg, bg, tone, sleeve], k) => ({ name, rest, fg, bg, tone, sleeve, k, el: $(`[data-scene="${name}"]`) }));
const K = Object.fromEntries(SCENES.map(s => [s.name, s]));
const RELEASE = .22, FALL = .42, FLOOD = .57;

/* Hand keyframes: P, pose, [x, y, size] wide, [x, y, size] tall, [tip, turn, spin, wrist].
   x and y are fractions of the screen; size is a fraction of its height. */
const KEYS = [
  [0,     'pinch',  'hang',  [.66, .345, .13], [0, -40, -180, 0]],
  [.2,    'pinch',  'hang',  [.66, .345, .13], [0, -40, -180, 0]],
  [.34,   'open',   'hang',   [.66, .33, .13], [0, -30, -180, 0]],
  [.5,    'open',   'hang',   [.66, .33, .13], [0, -30, -178, 0]],
  [1.08,  'open',   [.80, .55, .235],   [.70, .52, .14],  [6, -14, 0, 8]],
  [1.95,  'open',   [.80, .55, .235],   [.70, .52, .14],  [6, -14, 0, 8]],
  [2.17,  'pinch',  [.79, .56, .24],    [.62, .47, .155], [4, -36, 0, 8]],
  [2.3,   'pinch',  [.79, .56, .24],    [.62, .47, .155], [4, -36, 0, 8]],
  [2.5,   'loose',  [.80, .55, .235],   [.62, .47, .15],  [4, -34, 0, 8]],
  [3.12,  'loose',  [.80, .55, .235],   [.62, .47, .15],  [4, -34, 0, 8]],
  [3.32,  'pinch',  [.82, 1.10, .235],  [.66, 1.12, .15], [0, -36, 0, 8]],
  [3.4,   'pinch',  [.82, 1.08, .235],  [.66, 1.10, .15], [0, -36, 0, 8]],
  [3.82,  'pinch',  [.80, .42, .235],   [.70, .42, .15],  [0, -36, 0, 8]],
  [4.14,  'pinch',  'grab',             'grab',           [0, -36, -4, 8]],
  [4.2,   'loose',  'grab',             'grab',           [0, -36, -4, 8]],
  [4.44,  'open',   [.82, .52, .235],   [.62, .47, .15],  [4, -30, 0, 8]],
  [4.56,  'rclick', [.82, .54, .235],   [.64, .57, .15],  [4, -34, 0, 8]],
  [5.4,   'rclick', [.82, .54, .235],   [.64, .57, .15],  [4, -34, 0, 8]],
  [5.58,  'v',      [.81, .74, .235],   [.68, .60, .15],  [4, -8, 0, 8]],
  [6.02,  'v',      [.81, .44, .235],   [.68, .36, .15],  [4, -8, 0, 8]],
  [6.2,   'v',      [.81, .56, .235],   [.68, .46, .15],  [4, -8, 0, 8]],
  [7.05,  'v',      [.81, .56, .235],   [.68, .46, .15],  [4, -8, 0, 8]],
  [7.22,  'three',  [.90, .56, .235],   [.78, .47, .15],  [4, -8, 14, 8]],
  [7.58,  'three',  [.50, .56, .235],   [.30, .47, .15],  [4, -8, -16, 8]],
  [7.78,  'three',  [.80, .56, .235],   [.62, .47, .15],  [4, -8, 0, 8]],
  [8.2,   'three',  [.80, .66, .235],   [.62, .60, .15],  [4, -8, 0, 8]],
  [8.62,  'three',  [.80, .34, .235],   [.62, .30, .15],  [-16, -8, 0, 8]],
  [8.92,  'three',  [.80, 1.42, .235],  [.62, 1.3, .15],  [4, -8, 0, 8]],
  [9.3,   'open',   [.80, 1.42, .235],  [.62, 1.3, .15],  [4, -14, 0, 8]],
  [9.68,  'open',   [.80, .55, .235],   [.62, .47, .15],  [6, -14, 0, 8]],
  [9.92,  'fist',   [.80, .56, .25],    [.62, .48, .16],  [4, -14, 0, 8]],
  [10.4,  'fist',   [.80, .56, .25],    [.62, .48, .16],  [4, -14, 0, 8]],
  [10.85, 'point',  [.86, .36, .18],    [.80, .42, .115], [0, 0, -74, 0]],
  [11.95, 'point',  [.86, .36, .18],    [.80, .42, .115], [0, 0, -74, 0]],
  [12.42, 'open',   [.69, .455, .15],    [.5, .5, .084],  [0, 0, 0, 0]],
  [15,    'open',   [.69, .455, .15],    [.5, .5, .084],  [0, 0, 0, 0]],
];
H.POSES.loose = H.lerpPose('pinch', 'open', .5);
H.POSES.point = H.lerpPose('open', 'rest', .35);

/* ================= measurements ================= */
const stage = $('#stage'), handCanvas = $('#hand'), over = $('#over'), pointer = $('#pointer');
let vw = 1, vh = 1, tall = false, unit = 1, dpr = 1, res = 1, pad = 0;
const px = ([x, y, s]) => [x * vw, y * vh, s * unit];
const layout = { grab: [0, 0], tap: [0, 0], key: [0, 0], letters: [], line: 0, reelRow: 100 };

/* Split a word so each letter can move on its own. */
function split(node) {
  const text = node.textContent; node.textContent = '';
  return [...text].map(ch => {
    const c = document.createElement('span');
    c.className = 'c'; c.textContent = ch === ' ' ? '\u00a0' : ch;
    node.appendChild(c);
    return c;
  });
}
const falls = split($('.falls')), ice = $('#ice');
ice.setAttribute('aria-label', 'Freeze');
const iceLetters = split(ice);
const shake = [];
[...$('#shake').childNodes].forEach(n => {
  if (n.nodeType !== 3) return;
  const span = document.createElement('span'); span.textContent = n.textContent.replace(/\s+/g, ' ');
  n.replaceWith(span); shake.push(...split(span));
});
const reel = $('#reel');
reel.textContent = '';
const reelRows = Array.from({ length: 9 }, () => {
  const s = document.createElement('span'); s.textContent = 'Scroll'; reel.appendChild(s); return s;
});

function fit() {
  pad = parseFloat(getComputedStyle($('.scene')).paddingLeft);
  $$('[data-fit]').forEach(node => {
    const [w, h] = (tall ? node.dataset.fitTall : node.dataset.fit).split(' ').map(Number);
    const probe = node === reel ? reelRows[0] : node;
    node.style.fontSize = '100px';
    const wide = probe.offsetWidth;
    let size = Math.min((vw - 2 * pad) * w / wide * 100, vh * h);
    const button = $('.btn', node.parentElement);         // on short windows, leave the button clear
    if (button) {
      const say = button.parentElement, room = vh - say.offsetTop - say.offsetHeight - pad * .55 - 26;
      size = Math.min(size, room / (node.offsetHeight / 100 + .02));
    }
    node.style.fontSize = size + 'px';
    if (node === reel) layout.reelRow = size * .84;
  });
  // Positions inside the pinned stage, unaffected by scroll or transforms.
  const inside = node => {
    let x = 0, y = 0, n = node;
    while (n && n !== stage) { x += n.offsetLeft; y += n.offsetTop; n = n.offsetParent; }
    return { x, y, w: node.offsetWidth, h: node.offsetHeight };
  };
  const g = inside($('#piece')), menu = inside($('#menu')), key = inside($('#key'));
  layout.grab = [g.x + g.w * .5, g.y + g.h * .34];
  layout.tap = [menu.x - arrowScale() * 12.5, menu.y - arrowScale() * 12];   // the cursor sits just off the menu's corner
  layout.key = [key.x + key.w * .53, key.y + key.h * .42];
  layout.letters = falls.map(inside);
  const of = inside($('#of')); layout.line = of.x + of.w;
}

function resize() {
  vw = document.documentElement.clientWidth; vh = innerHeight; tall = vw < vh;
  unit = tall ? Math.min(vh, vw * 2) : Math.min(vh, vw * .66);
  dpr = Math.min(2, devicePixelRatio || 1);
  res = Math.min(res || dpr, dpr);
  if (gfx) gfx.resize(vw, vh, res);
  over.setAttribute('viewBox', `0 0 ${vw} ${vh}`);
  fit();
}

/* ================= the hand ================= */
let gfx = null;
try { gfx = H.create(handCanvas); } catch (e) { console.warn('Axis: the 3D hand is unavailable.', e.message); }

const spot = (pose, xys, r) => H.place(H.POSES[pose], { x: xys[0], y: xys[1], s: xys[2], rx: r[0], ry: r[1], rz: r[2], bend: r[3] });
const pinchOf = placed => H.between(placed.J, 4, 8);

/* Two positions depend on the type: 'hang' dangles the mouse just past the
   first line of the headline, 'grab' puts the pinch on the letter being dragged. */
function resolve(key) {
  const xys = tall ? key[3] : key[2];
  if (xys === 'hang') {
    const s = .18 * unit, ox = pinchOf(spot('pinch', [0, 0, s], KEYS[0][4]))[0];
    return [clamp(layout.line + unit * .1, vw * .6, vw - unit * .16) - ox, (key[0] < .3 ? .08 : .06) * vh, s];
  }
  if (xys !== 'grab') return px(xys);
  const s = (tall ? .15 : .235) * unit, [ox, oy] = pinchOf(spot('pinch', [0, 0, s], key[4]));
  return [layout.grab[0] - ox, layout.grab[1] - oy, s];
}
/* On a tall screen the arm leaves by the side, so it never covers the words. */
const wrist = r => !tall || Math.abs(r[2] + 74) < 10 ? r : r[2] < -90 ? [r[0], r[1], r[2] + 8, -58] : [r[0], r[1], r[2] - 6, 44];

function handAt(P) {
  let i = KEYS.findIndex(k => k[0] > P) - 1;
  if (i < 0) i = KEYS.length - 2;
  const a = KEYS[i], b = KEYS[i + 1], t = ease(clamp((P - a[0]) / (b[0] - a[0])));
  const A = resolve(a), B = resolve(b), ra = wrist(a[4]), rb = wrist(b[4]);
  return { pose: H.lerpPose(a[1], b[1], t), p: A.map((v, n) => lerp(v, B[n], t)), r: ra.map((v, n) => lerp(v, rb[n], t)) };
}
const place = h => H.place(h.pose, { x: h.p[0], y: h.p[1], s: h.p[2], rx: h.r[0], ry: h.r[1], rz: h.r[2], bend: h.r[3] });

/* ================= time and pointer ================= */
let clock = 0;
const mouse = { x: -1e4, y: -1e4, vx: 0, down: 0, held: false };
addEventListener('pointermove', e => { mouse.vx += e.clientX - mouse.x > 500 ? 0 : e.clientX - mouse.x; mouse.x = e.clientX; mouse.y = e.clientY; }, { passive: true });
addEventListener('pointerdown', e => { if (!e.target.closest('a, button, .setup')) mouse.held = true; });
for (const type of ['pointerup', 'pointercancel', 'blur']) addEventListener(type, () => mouse.held = false);

const part = (P, a, b) => clamp((P - a) / (b - a));
const during = (P, a, b, soft = .12) => Math.min(part(P, a - soft, a), 1 - part(P, b, b + soft));
const pulse = (u, a, b, r = .08) => Math.min(part(u, a - r, a), 1 - part(u, b, b + r));

/* The mouse on its cable: a damped pendulum you can bump with your pointer. */
const swing = { a: .16, v: 0, lag: 0 };
function stepSwing(dt, m) {
  let push = Math.sin(clock * 1.3) * .35;
  if (Math.hypot(mouse.x - m.x, mouse.y - m.y) < m.size * 2.6) push += clamp(mouse.vx, -60, 60) * .9;
  mouse.vx *= .6;
  const n = 4;
  for (let i = 0; i < n; i++) {
    swing.v += (-19 * Math.sin(swing.a) - 1.1 * swing.v + push) * dt / n;
    swing.a = clamp(swing.a + swing.v * dt / n, -1.1, 1.1);
  }
  swing.lag = lerp(swing.lag, swing.v, 1 - Math.exp(-dt * 9));
}

function drawMouse(P, placed, dt) {
  const [x0, y0] = pinchOf(placed), L = (tall ? .13 : .33) * unit, size = (tall ? .05 : .07) * unit;
  const t = Math.max(0, P - RELEASE) / FALL, drop = t * t * vh * .8;
  const free = clamp(t * 3), topDrop = Math.max(0, t - .1) ** 2 * vh * .8;
  const hang = L + size * 1.55, a = swing.a;
  const hold = K.hero.pinch || [x0, y0];              // once let go, it ignores the hand
  const [hx, hy] = t > 0 ? hold : (K.hero.pinch = [x0, y0]);
  const m = { x: hx + Math.sin(a) * hang, y: hy + Math.cos(a) * hang + drop, size, spin: -a * 57 + t * 34, tip: -14, turn: 10 + swing.lag * 8 };
  if (reduce) swing.a = 0; else stepSwing(dt, m);
  const spin = -m.spin * Math.PI / 180;
  const plug = [m.x + Math.sin(spin) * -size * 1.5, m.y - Math.cos(spin) * size * 1.5];
  const start = [hx, hy - size * .35 + topDrop], bow = -swing.lag * 22;
  const cable = [];
  for (let i = 0; i < 19; i++) {
    const u = i / 18, c = 4 * u * (1 - u);
    cable.push([lerp(start[0], plug[0], u) + c * bow + free * Math.sin(u * 9 + t * 7) * size * .4 * (1 - u * .8), lerp(start[1], plug[1], u), size * .1]);
  }
  if (m.y < vh + size * 6) gfx.mouse(m, cable, { line: line(), cell: cell(size * 3), ink: INK, tone: TOMATO, body: SUN, wheel: COBALT, cable: INK });
  return m;
}
const line = () => clamp(unit * .0052, 2.6, 5.5);
const cell = s => clamp(s * .085, 9, 22);

/* ================= scene by scene ================= */
const states = new Map();
/* How a scene sits on the stage this frame. `clip` is a CSS clip-path,
   `has` says whether a point is on it (for the header's colour). */
function show(scene, { x = 0, y = 0, k = 1, clip = 'none', z = scene.k, has, round = 0 } = {}) {
  states.set(scene, { has: has || ((a, b) => a >= x && a < x + vw * k && b >= y && b < y + vh * k), z });
  const st = scene.el.style;
  st.visibility = 'visible'; st.zIndex = z; st.clipPath = clip;
  st.transform = x || y || k !== 1 ? `translate(${x}px, ${y}px) scale(${k})` : 'none';
  st.borderRadius = round ? round + 'px' : '';
}
function flood(scene, x, y, t) {
  const far = Math.max(...[[0, 0], [vw, 0], [0, vh], [vw, vh]].map(([a, b]) => Math.hypot(a - x, b - y)));
  const r = ease(t) * far * 1.02;
  show(scene, t >= 1 ? {} : { clip: `circle(${r}px at ${x}px ${y}px)`, has: (a, b) => Math.hypot(a - x, b - y) < r });
}
function grow(scene, from, t, radius) {
  const e = ease(t), l = from[0] * (1 - e), tp = from[1] * (1 - e), r = lerp(from[0] + from[2], vw, e), b = lerp(from[1] + from[3], vh, e);
  show(scene, t >= 1 ? {} : { clip: `inset(${tp}px ${vw - r}px ${vh - b}px ${l}px round ${radius * (1 - e)}px)`, has: (a, c) => a > l && a < r && c > tp && c < b });
}

const trail = $('#trail'), TRAIL = 44;
const trailArrows = Array.from({ length: TRAIL }, () => {
  const u = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  u.setAttribute('href', '#arrow'); trail.appendChild(u); return u;
});
const loop = t => tall
  ? [vw * (.38 + .28 * Math.cos(t * TAU)), vh * (.41 + .13 * Math.sin(t * TAU * 2))]
  : [vw * (.36 + .27 * Math.cos(t * TAU)), vh * (.47 + .17 * Math.sin(t * TAU * 2))];
const loopAt = P => P * 1.35 + clock * .11;
const arrowScale = () => unit * (tall ? .0034 : .0046);
const setArrow = (node, x, y, k) => node.setAttribute('transform', `translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${k.toFixed(3)})`);

const menuItems = $$('#menu li'), menuEl = $('#menu'), keyEl = $('#key'), piece = $('#piece');
const phone = $('#phone'), lens = $('.lens'), bar = $('.bar'), stand = $('.stand'), steps = $$('.step'), signal = $('#signal');
let reelAt = 0, reelV = 0;

const draw = {
  hero(P) {
    const hit = P > FLOOD ? Math.exp(-(P - FLOOD) * 16) * Math.sin((P - FLOOD) * 60) : 0;
    K.hero.el.querySelector('.word').style.transform = hit ? `translateY(${-Math.abs(hit) * vh * .03}px)` : '';
    const mx = K.hero.mouseX || vw * .82;
    falls.forEach((c, i) => {
      const l = layout.letters[i], dx = l.x + l.w / 2 - mx;
      const t = Math.max(0, P - .43 - Math.abs(dx) / vw * .22) / .3;
      c.style.transform = t ? `translate(${Math.sign(dx) * t * vw * .03}px, ${t * t * vh * .9}px) rotate(${Math.sign(dx) * t * (30 + i * 9 % 40)}deg)` : '';
    });
  },
  move(P) {
    const head = loopAt(P), k = arrowScale(), grown = part(P, .75, 1.2);
    trailArrows.forEach((u, i) => {
      const back = (TRAIL - i) * .0105 * grown, [x, y] = loop(head - back);
      setArrow(u, x, y, k);
    });
  },
  click(P, press) {
    const d = keyEl.offsetHeight * .07, up = d * (1 - press), n = 9;
    keyEl.style.transform = `translateY(${-up}px)`;
    keyEl.style.textShadow = up < .6 ? "none" : Array.from({ length: n }, (_, i) => `0 ${(up * (i + 1) / n).toFixed(1)}px 0 ${INK}`).join();
  },
  drag(P, pinch, edge) {
    const held = pinch && P > 3.2 && P < 4.17;
    const x = held ? pinch[0] - layout.grab[0] : 0, y = held ? pinch[1] - layout.grab[1] - edge : 0;
    piece.style.transform = `translate(${x}px, ${y}px) rotate(${held ? clamp(x * .02, -8, 8) : 0}deg)`;
    piece.style.display = 'inline-block';
  },
  rclick(P, open) {
    menuEl.style.transform = `scale(${lerp(.3, 1, out(open))})`;
    menuEl.style.opacity = open > .02 ? 1 : 0;
    const on = open > .9 ? Math.floor(clock * 1.6) % 4 : -1;
    menuItems.forEach((li, i) => li.classList.toggle('on', i === on));
  },
  scroll() {
    const row = layout.reelRow, off = ((reelAt % row) + row) % row, first = Math.floor(reelAt / row);
    reelRows.forEach((s, i) => {
      const y = (i - 1) * row - off + row * .12;
      s.style.transform = `translateY(${y}px)`;
      s.style.color = [COBALT, TOMATO, INK][(((first + i) % 3) + 3) % 3];
    });
  },
  swipe() {},
  freeze(P) {
    const loose = 1 - ease(part(P, 9.72, 9.93));
    iceLetters.forEach((c, i) => {
      const s = clock * (1.1 + i * .13) + i * 2.1;
      c.style.transform = loose ? `translate(${Math.sin(s) * vw * .02 * loose}px, ${Math.cos(s * 1.3) * vh * .07 * loose - vh * .04 * loose}px) rotate(${Math.sin(s * .9) * 14 * loose}deg)` : '';
    });
  },
  steady(P, tip) {
    const jitter = reduce ? 0 : .012;
    shake.forEach((c, i) => c.style.transform = `translate(${Math.sin(clock * 31 + i * 7.3) * jitter}em, ${Math.cos(clock * 27 + i * 4.1) * jitter}em) rotate(${Math.sin(clock * 23 + i) * jitter * 90}deg)`);
    const end = steadyEnd(), from = tip || [vw * .7, vh * .36], reach = tip ? out(part(P, 10.8, 11.3)) : 1, pts = [];
    for (let i = 0; i <= 260; i++) {
      const u = i / 260;
      if (u > reach) break;
      const wild = (1 - ease(part(u, .12, .6))) * vh * .05 * Math.min(1, u * 14);
      const n = Math.sin(u * 150 - clock * 13) * .55 + Math.sin(u * 263 + clock * 19) * .35 + Math.sin(u * 71 - clock * 7) * .5;
      pts.push(`${lerp(from[0], end[0], u).toFixed(1)} ${(lerp(from[1], end[1], ease(u)) + Math.sin(u * Math.PI) * vh * .03 + n * wild).toFixed(1)}`);
    }
    signal.setAttribute('d', 'M' + pts.join('L'));
    return reach;
  },
  how() {},
};
const steadyEnd = () => [vw * (tall ? .12 : .1) + Math.sin(clock * .7) * vw * .012, vh * (tall ? .44 : .42) + Math.cos(clock * .9) * vh * .012];

/* ---------- Mission Control: the page's own scenes as windows ---------- */
function tile(i) {
  const gap = Math.min(vw, vh) * .035, top = 72, bottom = gap;
  const k = Math.min((vw - gap * 4) / 3 / vw, (vh - top - bottom - gap * 2) / 3 / vh), w = vw * k, h = vh * k;
  return {
    x: (vw - 3 * w - 2 * gap) / 2 + (i % 3) * (w + gap),
    y: top + (vh - top - bottom - 3 * h - 2 * gap) / 2 + Math.floor(i / 3) * (h + gap), k,
  };
}
function wall(P) {
  const m = ease(part(P, 8.34, 8.84)), f = ease(part(P, 9.25, 9.68)), last = tile(7);
  // First the windows shrink into place, then the camera flies into Freeze.
  const zoom = Math.pow(1 / last.k, f), pan = (zoom - 1) / (1 / last.k - 1);
  for (let i = 0; i < 9; i++) {
    const t = tile(i);
    show(SCENES[i], f >= 1 && i === 7 ? { z: 21 } : {
      x: t.x * m * zoom - last.x * zoom * pan, y: t.y * m * zoom - last.y * zoom * pan, k: lerp(1, t.k, m) * zoom,
      z: i === 6 ? 20 : i === 7 && f > 0 ? 21 : i,
    });
  }
}

/* ================= points: hand to skeleton to cursor ================= */
const NS = 'http://www.w3.org/2000/svg', group = $('#points');
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const make = (tag, attrs) => { const n = document.createElementNS(NS, tag); for (const a in attrs) n.setAttribute(a, attrs[a]); group.appendChild(n); return n; };
const bones = BONES.map(() => make('line', { stroke: INK, 'stroke-width': 3.5, 'stroke-linecap': 'round' }));
const dots = Array.from({ length: 21 }, () => make('circle', { fill: TOMATO, stroke: INK, 'stroke-width': 3 }));
const ARROW = [[0, 0], [0, 16.8], [4.1, 12.9], [7, 19.5], [9.7, 18.3], [6.8, 11.8], [12.5, 11.8]];
const outline = (() => {                                     // 21 even stops around the cursor
  const len = ARROW.map((a, i) => { const b = ARROW[(i + 1) % 7]; return Math.hypot(b[0] - a[0], b[1] - a[1]); });
  const total = len.reduce((a, b) => a + b);
  return dots.map((_, n) => {
    let d = n / 21 * total, i = 0;
    while (d > len[i]) d -= len[i++];
    const a = ARROW[i], b = ARROW[(i + 1) % 7], t = d / len[i];
    return [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];
  });
})();

function drawHow(P, h, placed) {
  const [hx, hy, s] = h.p, cx = hx, cy = hy - s * .42;
  const found = part(P, 13.1, 13.5), turnInto = ease(part(P, 13.85, 14.2)), solid = part(P, 14.2, 14.28);
  const tallPhone = s * 2.9, w = lerp(Math.min(tallPhone * 2.02, vw - pad * 2), Math.min(tallPhone * 1.78, vw - pad * 2), turnInto);
  const hgt = lerp(w / 2.02, w / 1.6, turnInto);
  Object.assign(phone.style, {
    left: cx - w / 2 + 'px', top: cy - hgt / 2 + 'px', width: w + 'px', height: hgt + 'px',
    borderRadius: lerp(hgt * .15, hgt * .05, turnInto) + 'px', background: turnInto > .5 ? COBALT : SUN,
  });
  // The phone turns into a Mac: no lens, a menu bar and a stand.
  lens.style.opacity = 1 - part(P, 13.85, 13.95);
  bar.style.transform = stand.style.transform = `scaleY(${turnInto})`;
  const at = P < 13.05 ? 0 : P < 13.8 ? 1 : 2;
  const enter = [part(P, 12.1, 12.4), part(P, 13.05, 13.3), part(P, 13.8, 14.05)];
  steps.forEach((st, i) => {
    st.style.visibility = i === at ? 'inherit' : 'hidden';   // inherit, so it hides with its section
    st.lastElementChild.style.transform = `translateY(${(1 - out(enter[i])) * 60}%)`;
  });

  const k = hgt * .62 / 19.5, glide = (P > 14.2 ? 1 : 0) * (reduce ? 0 : 1);
  const ax = cx - 6.2 * k + glide * solid * Math.sin(clock * 1.1) * w * .16, ay = cy - 9.8 * k + glide * solid * Math.sin(clock * 2.2) * hgt * .06;
  group.style.display = found > 0 && solid < 1 ? '' : 'none';
  const at2 = placed.J.map((j, i) => [lerp(j[0], ax + outline[i][0] * k, turnInto), lerp(j[1], ay + outline[i][1] * k, turnInto)]);
  dots.forEach((d, i) => {
    const on = clamp(found * 26 - i) * (1 - solid);
    d.setAttribute('cx', at2[i][0]); d.setAttribute('cy', at2[i][1]); d.setAttribute('r', on * clamp(s * .062, 5, 10));
  });
  bones.forEach((b, i) => {
    const [p, q] = BONES[i];
    b.setAttribute('opacity', clamp(found * 26 - q) * (1 - turnInto * 1.6 > 0 ? 1 - turnInto * 1.6 : 0));
    b.setAttribute('x1', at2[p][0]); b.setAttribute('y1', at2[p][1]); b.setAttribute('x2', at2[q][0]); b.setAttribute('y2', at2[q][1]);
  });
  return { fill: 1 - part(P, 13.08, 13.3), alpha: 1 - part(P, 13.8, 13.95), cursor: solid > 0 ? [ax, ay, k] : null, rect: [cx - w / 2, cy - hgt / 2, w, hgt] };
}

/* ================= one frame of the story ================= */
let live = SCENES[0], tint = null;
function story(P, dt) {
  states.clear();
  // Which scene owns the hand's colours and the header's marker.
  live = SCENES.reduce((a, s) => P >= [0, .8, 2.3, 3.6, 4.7, 5.8, 7.4, 9.5, 10.68, 12.2][s.k] ? s : a, SCENES[0]);

  /* The hand: scripted by scroll, kept alive by the clock. */
  const h = handAt(P), idle = reduce ? 0 : 1, U = unit;
  h.p[0] += Math.sin(clock * .9) * U * .006 * idle; h.p[1] += Math.sin(clock * 1.27) * U * .008 * idle;
  h.r[1] += Math.sin(clock * .7) * 3 * idle;
  let press = 0, menuOpen = 1;
  const inMove = during(P, 1.05, 2.0, .2), inClick = during(P, 2.5, 3.1), inRight = during(P, 4.95, 5.4, .1), inScroll = during(P, 6.15, 7.05), inFreeze = during(P, 9.95, 10.5), inSteady = during(P, 10.85, 11.95);
  if (inMove) {
    const [x, y] = loop(loopAt(P)), c = tall ? [.38, .41] : [.36, .47];
    h.p[0] += (x - c[0] * vw) * (tall ? .12 : .2) * inMove; h.p[1] += (y - c[1] * vh) * .5 * inMove;
    h.r[2] += (x / vw - c[0]) * 26 * inMove;
  }
  if (inClick) {
    const u = reduce ? .6 : clock % 2.8;
    press = Math.max(pulse(u, .5, .72), pulse(u, 1.02, 1.24)) * inClick;
    if (reduce) press = 1;
    h.pose = H.lerpPose(h.pose, 'pinch', press);
  }
  if (inRight && !reduce) {
    const u = clock % 3.6;
    h.pose = H.lerpPose(h.pose, 'open', (1 - pulse(u, .4, .9, .16)) * .55 * inRight);
    menuOpen = lerp(1, part(u, .42, .56) * (1 - part(u, 3.3, 3.4)), inRight);
  }
  /* Scroll works like the app does: distance from the start point sets the speed. */
  let push = 0;
  if (inScroll) push = (reduce ? .5 : Math.sin(clock * .95) * .75 + Math.sin(clock * .4) * .35) * inScroll;
  h.p[1] += push * U * .13;
  const past = Math.max(0, Math.abs(push) - .18);
  reelV = lerp(reelV, Math.sign(push) * past * layout.reelRow * 3.4, 1 - Math.exp(-dt * 10));
  if (!reduce) reelAt += reelV * dt;
  if (inFreeze) { h.p[0] += Math.sin(clock * 1.5) * U * .05 * inFreeze * idle; h.p[1] += Math.sin(clock * 2.3) * U * .035 * inFreeze * idle; }
  if (inSteady) { h.p[0] += Math.sin(clock * 37) * U * .004 * inSteady * idle; h.p[1] += (Math.sin(clock * 29) + Math.sin(clock * 43)) * U * .004 * inSteady * idle; h.r[2] += Math.sin(clock * 33) * 1.4 * inSteady * idle; }
  mouse.down = lerp(mouse.down, mouse.held ? 1 : 0, 1 - Math.exp(-dt * 22));
  if (mouse.down > .01 && ((P > 1 && P < 2.1) || inClick)) { h.pose = H.lerpPose(h.pose, 'pinch', mouse.down); press = Math.max(press, mouse.down * inClick); }
  if (P < .2 && !reduce) h.p[1] -= Math.pow(1 - clamp(clock / 1.1), 3) * vh * .75;   // on load, the hand drops in

  const placed = place(h), pinch = pinchOf(placed);

  /* Scenes and the transitions between them. */
  let cursor = null;                                        // [x, y, scale]
  const big = arrowScale();
  const edgeRaw = pinch[1] + 8, edge = P < 3.32 ? vh : lerp(Math.min(vh, edgeRaw), 0, ease(part(P, 3.6, 3.84)));
  if (P < 1.1) {
    show(K.hero); draw.hero(P);
    if (P > FLOOD) { flood(K.move, K.hero.mouseX || vw * .8, vh, part(P, FLOOD, 1.08)); draw.move(P); }
  } else if (P < 2.55) {
    show(K.move); draw.move(P);
    if (P > 2.17) { flood(K.click, K.click.from[0], K.click.from[1], part(P, 2.17, 2.52)); draw.click(P, press); }
    else K.click.from = pinch;
  } else if (P < 3.86) {
    show(K.click); draw.click(P, press);
    if (P > 3.3) { show(K.drag, { y: edge }); draw.drag(P, pinch, edge); }
  } else if (P < 4.98) {
    show(K.drag); draw.drag(P, pinch, 0);
    if (P > 4.56) { grow(K.rclick, [...layout.tap, 0, 0], part(P, 4.56, 4.95), 0); draw.rclick(P, 1); }
  } else if (P < 6.02) {
    const y = -ease(part(P, 5.6, 6)) * vh;
    show(K.rclick, { y }); draw.rclick(P, menuOpen);
    if (P > 5.6) { show(K.scroll, { y: y + vh }); draw.scroll(); }
  } else if (P < 7.6) {
    const x = -ease(part(P, 7.24, 7.58)) * vw;
    show(K.scroll, { x }); draw.scroll();
    if (P > 7.24) show(K.swipe, { x: x + vw });
  } else if (P < 8.34) show(K.swipe);
  else if (P < 9.7) {
    // Every scene at rest, all at once.
    draw.hero(0); draw.move(1.5); draw.click(P, 0); draw.drag(0, null, 0); draw.rclick(P, 1); draw.scroll(); draw.freeze(P); draw.steady(P);
    wall(P);
  } else if (P < 10.92) {
    const y = -ease(part(P, 10.46, 10.9)) * vh;
    show(K.freeze, { y }); draw.freeze(P);
    if (P > 10.46) show(K.steady, { y: y + vh });
    cursor = [vw * (tall ? .3 : .43), vh * (tall ? .5 : .36) + y, big * 1.1 * out(part(P, 9.7, 9.85))];
  } else show(K.steady);
  if (P > 10.46 && P < 12.46) {
    const y = P < 10.92 ? (1 - ease(part(P, 10.46, 10.9))) * vh : 0;
    const reach = draw.steady(P, [placed.J[8][0], placed.J[8][1] - y]);
    if (reach > .985 && P > 10.92) { const e = steadyEnd(); cursor = [e[0], e[1], big]; }
  }
  let how = { fill: 1, alpha: 1 };
  if (P > 12) {
    how = drawHow(P, h, placed);
    grow(K.how, how.rect, part(P, 12, 12.42), how.rect[3] * .15);
    if (how.cursor) cursor = how.cursor;
  } else group.style.display = 'none';

  // The cursor that the hand steers.
  if (P > .8 && P < 3.3) {
    const [x, y] = loop(loopAt(P)), t = ease(part(P, 2.17, 2.5));
    cursor = [lerp(x, layout.key[0], t), lerp(y, layout.key[1], t) + press * keyEl.offsetHeight * .05, big * out(part(P, .85, 1.1)) * (1 - ease(part(P, 3.12, 3.28)))];
  } else if (P > 4.3 && P < 6.02) {
    cursor = [layout.tap[0], layout.tap[1] - ease(part(P, 5.6, 6)) * vh, big * out(part(P, 4.34, 4.5))];
  }
  pointer.style.display = cursor && cursor[2] > .02 ? '' : 'none';
  if (cursor) setArrow(pointer, ...cursor);
  const night = P > 10.92 && P < 12.42;                     // a yellow cursor on the dark scene
  pointer.style.fill = night ? SUN : INK; pointer.style.stroke = night ? INK : '#fff';

  SCENES.forEach(s => { if (!states.has(s) && s.el.style.visibility !== 'hidden') s.el.style.visibility = 'hidden'; });
  stage.classList.toggle('wall', P > 8.7 && P < 9.3);

  if (gfx) {
    if (P < 1.1) { const m = drawMouse(P, placed, dt); if (P < FLOOD) K.hero.mouseX = m.x; }
    if (how.alpha > .01) gfx.hand(placed, { ...colours(live, dt), fill: how.fill, alpha: how.alpha, line: line(), cell: cell(h.p[2]) });
  }
}

/* Sleeve and shading colours cross-fade as the scenes change. */
function colours(scene, dt) {
  const want = [H.rgb(scene.tone), H.rgb(scene.sleeve)];
  if (!tint || reduce) tint = want;
  const k = 1 - Math.exp(-dt * 9);
  tint = tint.map((c, i) => c.map((v, n) => lerp(v, want[i][n], k)));
  return { ink: INK, skin: '#ffffff', tone: tint[0], sleeve: scene === K.swipe || scene === K.steady ? tint[1] : INK, sleeveTone: tint[1] };
}

/* ================= finale: a raised hand, and the mouse where it fell ================= */
const finale = $('#finale'), shelf = $('#shelf'), SEAT = .3;   // SEAT: top of the lowercase letters
let clap = 0;
finale.addEventListener('pointerdown', e => { if (!e.target.closest('a')) clap = 1; });
function drawFinale(dt) {
  const r = finale.getBoundingClientRect(), rise = reduce ? 1 : out(clamp((vh * 1.05 - r.top) / (vh * .95)));
  clap = Math.max(0, clap - dt * 2.2);
  const s = (tall ? .16 : .25) * unit * (1 + Math.sin(clap * Math.PI) * .12), wave = reduce ? 0 : Math.sin(clock * 4.2) * (tall ? 7 : 9);
  const x = vw * (tall ? .64 : .81), y = r.top + vh * (tall ? .45 : .56) + (1 - rise) * vh * .8;
  gfx.hand(H.place(H.POSES.open, { x, y, s, rx: 4 - clap * 14, ry: -10, rz: wave + 2, bend: (tall ? 58 : 6) + wave * .8 }), { ink: INK, skin: '#ffffff', tone: TOMATO, sleeve: INK, sleeveTone: COBALT, line: line(), cell: cell(s) });
  /* The mouse from the first screen lands on the headline, its cable over the edge. */
  const size = (tall ? .042 : .062) * unit, seat = shelf.getBoundingClientRect();
  const fall = reduce ? 1 : clamp((vh * .62 - r.top) / (vh * .56));
  const up = fall < .7 ? 1 - (fall / .7) ** 2 : Math.sin((fall - .7) / .3 * Math.PI) * .07;   // one small bounce
  const mx = seat.left + seat.width * .5, my = seat.top + seat.height * SEAT - size * .98 - up * vh * .9;
  const nose = mx + size * 1.5, edge = seat.right + size * .5, sway = reduce ? 0 : clock * 1.4;
  const cable = Array.from({ length: 19 }, (_, i) => {
    const u = i / 18, over = clamp((u - .35) / .65), along = Math.sin(Math.min(1, u / .6) * Math.PI / 2), arch = Math.sin(Math.min(1, u / .5) * Math.PI);
    return [lerp(nose, edge, along) + Math.sin(over * 5 + sway) * size * .12 * over, my + size * (.1 - .35 * arch + over * over * 3.1 - up * 2 * over), size * .1];
  });
  gfx.below(r.top);
  gfx.mouse({ x: mx, y: my, size, spin: 90 + up * 60, tip: -10, turn: -10 }, cable, { line: line(), cell: cell(size * 3), ink: INK, tone: TOMATO, body: SUN, wheel: COBALT, cable: INK });
  gfx.below();
}

/* ================= setup: the hand counts the steps ================= */
const setup = $('#setup'), stepItems = $$('#setup li'), COUNT = ['one', 'v', 'three'];
let count = H.POSES.one;
function drawSetup(dt) {
  if (tall || vw < 1000) return;                       // no room beside the text
  const tops = stepItems.map(li => li.getBoundingClientRect().top), end = setup.getBoundingClientRect().bottom;
  const n = tops.reduce((a, y, i) => y < vh * .5 ? i : a, 0);
  count = H.lerpPose(count, COUNT[n], reduce ? 1 : 1 - Math.exp(-dt * 9));
  const rise = reduce ? 1 : out(clamp((vh - tops[0]) / (vh * .5))), leave = clamp((vh * .98 - end) / (vh * .5));
  const s = .25 * unit, bob = reduce ? 0 : Math.sin(clock * 1.2) * s * .03;
  gfx.hand(H.place(count, { x: vw * .835, y: vh * .56 + (1 - rise + leave) * vh * .95 + bob, s, rx: 4, ry: -10 + (reduce ? 0 : Math.sin(clock * .8) * 3), rz: 0, bend: 8 }),
    { ink: INK, skin: '#ffffff', tone: TOMATO, sleeve: INK, sleeveTone: COBALT, line: line(), cell: cell(s) });
}

/* ================= header ================= */
const nav = $('#nav'), mark = $('.mark'), chapters = $('.chapters'), links = $('.links');
const jumps = $$('.nav [data-go]'), solids = $$('[data-bg]');
function header(P, inStory) {
  const y = nav.offsetHeight / 2, solid = solids.find(s => { const r = s.getBoundingClientRect(); return r.top <= y && r.bottom > y; });
  nav.style.background = solid ? solid.dataset.bg : '';
  nav.style.opacity = P > 9.27 && P < 9.64 ? 0 : 1;        // the windows fly past here
  const colourAt = node => {
    if (solid || !inStory) return INK;
    const r = node.getBoundingClientRect(), x = r.left + r.width / 2;
    let top = null;
    states.forEach((st, s) => { if (st.has(x, y) && (!top || st.z >= states.get(top).z)) top = s; });
    return top ? top.fg : PAPER;
  };
  for (const node of [mark, chapters, links]) node.style.color = colourAt(node);
  chapters.classList.toggle('off', !inStory);
  jumps.forEach(a => {
    if (inStory && a.dataset.go === live.name && live !== K.hero) a.setAttribute('aria-current', 'true');
    else a.removeAttribute('aria-current');
  });
}

const goTo = (name, smooth = true) => scrollTo({ top: K[name].rest * innerHeight, behavior: smooth && !reduce ? 'smooth' : 'auto' });
$$('[data-go]').forEach(a => a.addEventListener('click', e => { e.preventDefault(); goTo(a.dataset.go); }));
SCENES.slice(0, 9).forEach(s => s.el.addEventListener('click', () => { if (stage.classList.contains('wall')) goTo(s.name); }));

$('#copy').addEventListener('click', async e => {
  const button = e.currentTarget;
  try {
    await navigator.clipboard.writeText($('#cmds').textContent.trim());
    button.textContent = 'Copied';
  } catch {
    getSelection().selectAllChildren($('#cmds'));
    button.textContent = 'Press ⌘C';
  }
  setTimeout(() => button.textContent = 'Copy', 1800);
});

/* ================= loop ================= */
let last = performance.now(), sy = scrollY, slow = 0;
function frame() {
  const now = performance.now(), raw = now - last, dt = clamp(raw / 1000, 0, .05);
  last = now; clock = reduce ? 2 : clock + dt;
  // Ease the scroll that drives the animation; native scrolling is untouched.
  sy = reduce || Math.abs(scrollY - sy) > vh * 3 ? scrollY : lerp(sy, scrollY, 1 - Math.exp(-dt / .09));

  // If this machine can't keep up, draw the hand at a lower resolution.
  if (raw > 24 && raw < 200) slow++; else slow = Math.max(0, slow - .5);
  if (slow > 24 && res > .8) { res = Math.max(.8, res * .78); slow = 0; if (gfx) gfx.resize(vw, vh, res); }

  let P = sy / vh;
  const inStory = P < 15.7, end = finale.getBoundingClientRect().top < vh;
  if (gfx) gfx.clear();
  if (inStory) {
    if (reduce) P = SCENES.map(s => s.rest).concat(13.6, 14.6, 9).reduce((a, r) => Math.abs(r - P) < Math.abs(a - P) ? r : a);
    story(Math.min(P, 14.95), dt);
  } else { pointer.style.display = group.style.display = 'none'; }
  // The pinned stage slides away under the setup section; the layers above it go too.
  const away = clamp(P - 14.7, 0, 1) * vh;
  over.style.transform = away && inStory ? `translateY(${-away}px)` : '';
  const s = setup.getBoundingClientRect();
  if (gfx && s.top < vh && s.bottom > 0) drawSetup(dt);
  if (gfx && end) drawFinale(dt);
  header(P, inStory && P < 15.6);
  requestAnimationFrame(frame);
}

let queued = 0;
addEventListener('resize', () => { cancelAnimationFrame(queued); queued = requestAnimationFrame(resize); });
res = Math.min(2, devicePixelRatio || 1);
resize();
document.fonts.ready.then(() => {
  fit();
  const name = location.hash.slice(1);
  if (K[name]) { goTo(name, false); sy = scrollY; }
});
requestAnimationFrame(frame);
})();
