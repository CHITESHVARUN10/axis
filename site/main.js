/* Axis landing page: a hand made of about a thousand cursors. No dependencies. */
(() => {
'use strict';

const $ = (s, p = document) => p.querySelector(s);
const $$ = (s, p = document) => [...p.querySelectorAll(s)];
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const inOut = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

const COBALT = '#2231d6', SUN = '#ffcb2b', TOMATO = '#ff5c3d',
      PAPER = '#eff1f8', INK = '#0f1130', ICE = '#c3d6ff';

/* ================= hand shapes =================
   Units are palm lengths, origin at the palm centre, y points down.
   0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky,
   21-22 wrist sides, 23-24 forearm. */
const WRIST = [0, .55];
const CUFF = [[-.3, .6], [.34, .58], [-.34, 1.55], [.42, 1.55]];
const hand = (thumb, index, middle, ring, pinky) => [WRIST, ...thumb, ...index, ...middle, ...ring, ...pinky, ...CUFF];

const UP = {
  index: [[-.30, -.40], [-.38, -.80], [-.43, -1.06], [-.47, -1.30]],
  middle: [[-.06, -.45], [-.05, -.90], [-.045, -1.19], [-.04, -1.44]],
  ring: [[.17, -.42], [.24, -.84], [.29, -1.10], [.33, -1.34]],
  pinky: [[.37, -.32], [.52, -.64], [.61, -.84], [.70, -1.02]],
};
const CURLED = {
  index: [[-.30, -.40], [-.38, -.72], [-.36, -.46], [-.31, -.24]],
  middle: [[-.06, -.45], [-.07, -.81], [-.06, -.53], [-.04, -.28]],
  ring: [[.17, -.42], [.24, -.75], [.23, -.49], [.21, -.26]],
  pinky: [[.37, -.32], [.54, -.58], [.50, -.37], [.45, -.18]],
};

const POSES = {
  open: hand([[-.25, .34], [-.54, .12], [-.76, -.08], [-.94, -.30]], UP.index, UP.middle, UP.ring, UP.pinky),
  pinch: hand([[-.25, .34], [-.63, .10], [-.91, -.18], [-.95, -.55]],
    [[-.30, -.40], [-.52, -.86], [-.80, -.88], [-.95, -.64]], UP.middle, UP.ring, UP.pinky),
  rclick: hand([[-.25, .34], [-.60, .08], [-.68, -.28], [-.52, -.58]],
    [[-.30, -.40], [-.56, -.84], [-.71, -1.10], [-.84, -1.33]],
    [[-.06, -.45], [-.04, -.92], [-.27, -.93], [-.45, -.66]], UP.ring, UP.pinky),
  v: hand([[-.25, .34], [-.50, .04], [-.27, -.13], [.01, -.18]],
    [[-.30, -.40], [-.47, -.82], [-.58, -1.09], [-.69, -1.35]],
    [[-.06, -.45], [.04, -.90], [.11, -1.18], [.17, -1.44]], CURLED.ring, CURLED.pinky),
  three: hand([[-.25, .34], [-.50, .03], [-.22, -.05], [.18, -.06]],
    [[-.30, -.40], [-.45, -.82], [-.55, -1.07], [-.65, -1.31]],
    UP.middle, [[.17, -.42], [.33, -.82], [.43, -1.07], [.53, -1.30]], CURLED.pinky),
  fist: hand([[-.25, .34], [-.55, .04], [-.44, -.20], [-.13, -.22]],
    CURLED.index, CURLED.middle, CURLED.ring, CURLED.pinky),
};
/* Which fingers are raised in each shape (thumb..pinky): only those tips are tinted. */
const RAISED = { open: [1, 1, 1, 1, 1], pinch: [1, 1, 1, 1, 1], rclick: [1, 1, 1, 1, 1], v: [0, 1, 1, 0, 0], three: [0, 1, 1, 1, 0], fist: [0, 0, 0, 0, 0] };
const PALM = [21, 1, 2, 5, 9, 13, 17, 22];
const ARM = [21, 22, 24, 23];
const CHAINS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const RADII = [[.19, .15, .128, .115], [.128, .118, .11, .104], [.13, .12, .112, .106], [.126, .116, .108, .102], [.112, .104, .097, .092]];
const SEGS = [];
CHAINS.forEach((c, f) => {
  for (let l = 0; l < 3; l++) SEGS.push({ a: c[l], b: c[l + 1], ra: RADII[f][l], rb: RADII[f][l + 1], f, l });
});

/* Which segment is in front, per shape. Used to carve a gap where fingers cross. */
function depth(seg, name) {
  if (seg.f === 0) return (name === 'open' || seg.l === 0) ? .5 + seg.l * .1 : 5 + seg.l * .1;
  return 1 + seg.l + seg.f * .01 + (name === 'rclick' && seg.f === 2 ? .5 : 0);
}

function segDist(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy || 1e-9;
  const t = clamp(((px - ax) * dx + (py - ay) * dy) / l2);
  return [Math.hypot(px - ax - dx * t, py - ay - dy * t), t];
}
function inPoly(x, y, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
const centroid = v => v.reduce((a, p) => [a[0] + p[0] / v.length, a[1] + p[1] / v.length], [0, 0]);

function rng(seed) {
  return () => {
    seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

/* ================= particles =================
   Each cursor remembers where it sits on the hand's anatomy, so when the
   shape changes it rides along with its finger. */
function buildParticles(spacing) {
  const R = rng(7), base = POSES.open;
  const palm = PALM.map(i => base[i]), arm = ARM.map(i => base[i]);
  const cells = new Map(), list = [];
  const free = (x, y) => {
    const cx = Math.floor(x / spacing), cy = Math.floor(y / spacing);
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++)
      for (const p of cells.get((cx + i) + ',' + (cy + j)) || [])
        if (Math.hypot(p[0] - x, p[1] - y) < spacing) return false;
    const k = cx + ',' + cy;
    if (!cells.has(k)) cells.set(k, []);
    cells.get(k).push([x, y]);
    return true;
  };
  const fan = (verts, x, y) => {
    const C = centroid(verts);
    for (let i = 0; i < verts.length; i++) {
      const A = verts[i], B = verts[(i + 1) % verts.length];
      const d = (A[0] - C[0]) * (B[1] - C[1]) - (B[0] - C[0]) * (A[1] - C[1]);
      const w1 = ((x - C[0]) * (B[1] - C[1]) - (B[0] - C[0]) * (y - C[1])) / d;
      const w2 = ((A[0] - C[0]) * (y - C[1]) - (x - C[0]) * (A[1] - C[1])) / d;
      if (w1 >= -1e-6 && w2 >= -1e-6 && w1 + w2 <= 1 + 1e-6) return { i, w1, w2 };
    }
    return null;
  };
  for (let n = 0; n < 52000; n++) {
    const x = -1.2 + R() * 2.2, y = -1.62 + R() * 3.17;
    let best = null, bestZ = -9;
    SEGS.forEach((s, si) => {
      const [ax, ay] = base[s.a], [bx, by] = base[s.b];
      const [d, t] = segDist(x, y, ax, ay, bx, by);
      const z = depth(s, 'open');
      if (d <= lerp(s.ra, s.rb, t) && z > bestZ) { best = si; bestZ = z; }
    });
    let part = null;
    if (best !== null) {
      const s = SEGS[best], [ax, ay] = base[s.a], [bx, by] = base[s.b];
      const L = Math.hypot(bx - ax, by - ay), ux = (bx - ax) / L, uy = (by - ay) / L;
      const along = (x - ax) * ux + (y - ay) * uy, t = clamp(along / L);
      part = { kind: 0, seg: best, t, ex: along - t * L, q: -(x - ax) * uy + (y - ay) * ux, tip: s.l === 2 && t > .4 };
    } else if (inPoly(x, y, palm)) {
      const b = fan(palm, x, y);
      if (b) part = { kind: 1, ...b };
    } else if (inPoly(x, y, arm)) {
      const b = fan(arm, x, y);
      if (b) part = { kind: 2, ...b };
    }
    if (!part || !free(x, y)) continue;
    Object.assign(part, { x: 0, y: 0, a: 0, ang: 0, live: false, seed: R(), tau: .045 + R() * .09 });
    list.push(part);
  }
  return list;
}

/* Where particle p belongs (in hand units) for the landmarks `pts`.
   Returns false when another finger is in front of it. */
const spot = [0, 0];
function locate(p, pts, poly, arm, z) {
  let x, y, mine = null, myZ = p.kind === 2 ? -1 : 0;
  if (p.kind === 0) {
    mine = SEGS[p.seg];
    const [ax, ay] = pts[mine.a], [bx, by] = pts[mine.b];
    const L = Math.hypot(bx - ax, by - ay) || 1e-6, ux = (bx - ax) / L, uy = (by - ay) / L;
    x = ax + ux * (p.t * L + p.ex) - uy * p.q;
    y = ay + uy * (p.t * L + p.ex) + ux * p.q;
    myZ = z[p.seg];
  } else {
    const g = p.kind === 1 ? poly : arm;
    const A = g.v[p.i], B = g.v[(p.i + 1) % g.v.length], C = g.c;
    x = C[0] + p.w1 * (A[0] - C[0]) + p.w2 * (B[0] - C[0]);
    y = C[1] + p.w1 * (A[1] - C[1]) + p.w2 * (B[1] - C[1]);
  }
  spot[0] = x; spot[1] = y;
  for (let i = 0; i < SEGS.length; i++) {
    const s = SEGS[i];
    if (z[i] <= myZ) continue;
    const [ax, ay] = pts[s.a], [bx, by] = pts[s.b];
    if (mine && s.f === mine.f && Math.abs(s.l - mine.l) === 1) {
      const [mx, my] = pts[mine.a], [nx, ny] = pts[mine.b];
      if ((nx - mx) * (bx - ax) + (ny - my) * (by - ay) > 0) continue;  // straight joint, no gap
    }
    const [d, t] = segDist(x, y, ax, ay, bx, by);
    // Wider gap around the thumb so it still reads when it crosses other fingers.
    const gap = s.f === 0 ? .065 : mine && s.f !== mine.f ? .048 : .022;
    if (d < lerp(s.ra, s.rb, t) + gap) return false;
  }
  return true;
}

/* ================= canvas ================= */
const canvas = $('#swarm'), ctx = canvas.getContext('2d');
const ARROW = new Path2D('M5 2.5V19.3L9.1 15.4L12 22L14.7 20.8L11.8 14.3H17.5Z');
const TIP_ANGLE = Math.atan2(-10.5, -5.5);
const sprites = new Map();
let dpr = 1, vw = 0, vh = 0;

function sprite(fill, edge, h) {
  const key = fill + edge + h + '@' + dpr;
  let s = sprites.get(key);
  if (s) return s;
  const k = h / 19.5, pad = 2.5;
  const c = document.createElement('canvas');
  c.width = Math.ceil((12.5 + pad * 2) * k * dpr);
  c.height = Math.ceil((19.5 + pad * 2) * k * dpr);
  const g = c.getContext('2d');
  g.scale(dpr * k, dpr * k);
  g.translate(pad - 5, pad - 2.5);
  g.lineJoin = 'round'; g.lineWidth = 2.4; g.strokeStyle = edge; g.stroke(ARROW);
  g.fillStyle = fill; g.fill(ARROW);
  s = { c, w: c.width / dpr, h: c.height / dpr, ox: (5.6 + pad) * k, oy: (9.75 + pad) * k };
  sprites.set(key, s);
  return s;
}

function stamp(s, x, y, angle, alpha) {
  const c = Math.cos(angle) * dpr, n = Math.sin(angle) * dpr;
  ctx.setTransform(c, n, -n, c, x * dpr, y * dpr);
  ctx.globalAlpha = alpha;
  ctx.drawImage(s.c, -s.ox, -s.oy, s.w, s.h);
}

const turn = (from, to, k) => from + Math.atan2(Math.sin(to - from), Math.cos(to - from)) * k;

/* pointer and presses */
const mouse = { x: -1e4, y: -1e4, down: false };
const ripples = [];
addEventListener('pointermove', e => { mouse.x = e.clientX; mouse.y = e.clientY; }, { passive: true });
document.addEventListener('pointerleave', () => { mouse.x = mouse.y = -1e4; });
addEventListener('pointerup', () => mouse.down = false);
addEventListener('pointercancel', () => { mouse.down = false; mouse.x = mouse.y = -1e4; });
addEventListener('blur', () => mouse.down = false);

/* Move one cursor toward (tx, ty), turn it, and draw it. Coordinates are
   local to a block whose top edge is at `top` in the viewport. */
function fly(p, tx, ty, alpha, top, dt, spr) {
  if (!p.live) { p.x = tx; p.y = ty; p.live = true; }
  const k = reduce ? 1 : 1 - Math.exp(-dt / p.tau);
  const dx = (tx - p.x) * k, dy = (ty - p.y) * k;
  p.x += dx; p.y += dy;
  p.a += (alpha - p.a) * (reduce ? 1 : Math.min(1, dt * 14));
  if (p.a < .03) return;

  let x = p.x, y = p.y + top, angle = 0;
  const speed = Math.hypot(dx, dy) / Math.max(dt, 1e-3);
  if (speed > 90) angle = turn(0, Math.atan2(dy, dx) - TIP_ANGLE, clamp((speed - 90) / 520));
  // Cursors near the visitor's pointer turn to look at it.
  const mx = mouse.x - x, my = mouse.y - y, d = Math.hypot(mx, my);
  if (d < 150 && !reduce) {
    const n = 1 - d / 150;
    angle = turn(angle, Math.atan2(my, mx) - TIP_ANGLE, clamp(n * 1.8));
    x -= mx / (d || 1) * n * n * 26;
    y -= my / (d || 1) * n * n * 26;
  }
  p.ang = turn(p.ang, angle, Math.min(1, dt * 11));
  stamp(spr, x, y, p.ang, clamp(p.a));
}

/* ================= story: hero + six gestures ================= */
const story = $('#top'), stage = $('.stage');
const scenes = $$('.scene'), slots = scenes.map(s => $('.slot', s)), N = scenes.length;
const LOOK = [
  { bg: COBALT, fg: PAPER, arrow: PAPER, tip: SUN },
  { bg: COBALT, fg: PAPER, arrow: PAPER, tip: SUN },
  { bg: SUN, fg: INK, arrow: INK, tip: COBALT },
  { bg: TOMATO, fg: INK, arrow: INK, tip: PAPER },
  { bg: PAPER, fg: INK, arrow: COBALT, tip: TOMATO },
  { bg: INK, fg: PAPER, arrow: PAPER, tip: SUN },
  { bg: ICE, fg: INK, arrow: INK, tip: COBALT },
];
const particles = buildParticles(innerWidth < 700 ? .064 : .052);

/* --- the live demo that goes with each gesture --- */
const trailPts = [], ghostPts = [];
const acts = Object.fromEntries($$('.act').map(a => [a.dataset.act, a]));
const tile = $('.tile'), menu = $('#menu'), ticks = $('#ticks'), speedOut = $('#speed');
const dirs = Object.fromEntries($$('#compass li').map(li => [li.dataset.dir, li]));
let fired = new Set(), scrollPx = 1200;
const once = key => fired.has(key) ? false : (fired.add(key), true);
const flash = (el, cls) => { el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls); };

function drawRuler() {
  const row = 64, need = Math.ceil(ticks.parentElement.clientHeight / row) + 2;
  while (ticks.children.length < need) ticks.appendChild(document.createElement('div'));
  const first = Math.floor(scrollPx / row), off = scrollPx % row;
  [...ticks.children].forEach((d, i) => {
    d.style.transform = `translateY(${i * row - off}px)`;
    const label = String((first + i) * 100);
    if (d.textContent !== label) d.textContent = label;
  });
}

/* Each returns the hand's shape and offset (in palm lengths) at time t. */
const ACTS = [
  // hero
  (t, live, ctxx) => {
    const intro = live && t > 2.1 && t < 2.55 && !ctxx.touched;
    let x = 0, y = 0;
    if (mouse.x > -1e3 && !reduce && ctxx.place) {
      x = clamp((mouse.x - ctxx.place.x) / ctxx.place.s * .07, -.14, .14);
      y = clamp((mouse.y - ctxx.place.y) / ctxx.place.s * .05, -.1, .1);
    }
    return { pose: mouse.down || intro ? 'pinch' : 'open', x, y };
  },
  // move
  (t, live) => {
    const x = .2 * Math.sin(t * .95), y = .1 * Math.sin(t * 1.9);
    if (live) {
      const cx = 236 + x * 1050, cy = 122 + y * 950;
      trailPts.push(cx.toFixed(1) + ' ' + cy.toFixed(1));
      if (trailPts.length > 150) trailPts.shift();
      $('#move-trail').setAttribute('d', 'M' + trailPts.join('L'));
      $('#move-cursor').setAttribute('transform', `translate(${cx} ${cy})`);
    }
    return { pose: 'open', x, y };
  },
  // click: once, twice, then pinch and drag
  (t, live) => {
    const T = 6.6, c = Math.floor(t / T), u = t % T;
    const single = u > 1.1 && u < 1.55;
    const double = (u > 2.7 && u < 2.92) || (u > 3.1 && u < 3.32);
    const dragging = u > 4.3 && u < 5.7;
    const carry = inOut(clamp((u - 4.55) / .9));
    const back = inOut(clamp((u - 5.9) / .6));
    if (live) {
      if (single && once(c + 's')) flash(acts.single, 'pop');
      if (double && once(c + 'd')) flash(acts.double, 'pop2');
      acts.single.classList.toggle('on', u > 1.1 && u < 2.5);
      acts.double.classList.toggle('on', u > 2.7 && u < 4.1);
      acts.drag.classList.toggle('on', dragging || (u >= 5.7 && u < 6.3));
      const at = u > 6.3 ? 0 : carry;
      tile.style.left = `calc(${lerp(8, 92, at)}% - ${38 * at}px)`;
    }
    return { pose: single || double || dragging ? 'pinch' : 'open', x: .32 * carry * (1 - back), y: 0 };
  },
  // right-click
  (t, live) => {
    const u = t % 3.8;
    if (live) menu.classList.toggle('open', u > 1.1 && u < 3.1);
    return { pose: u > 1.0 && u < 1.6 ? 'rclick' : 'open', x: 0, y: 0 };
  },
  // scroll: a joystick around where the V settled
  (t, live, ctxx) => {
    const u = t % 5.8;
    const ramp = (a, b) => inOut(clamp((u - a) / (b - a)));
    let d = .34 * ramp(.8, 1.4) - .34 * ramp(2.5, 3) - .3 * ramp(3.1, 3.7) + .3 * ramp(4.8, 5.3);
    if (reduce) d = .3;
    const push = Math.abs(d) - .06;
    const speed = push > 0 ? Math.sign(d) * (60 + 900 * Math.pow(clamp(push / .3), 1.5)) : 0;
    if (live) {
      scrollPx = Math.max(0, scrollPx + speed * ctxx.dt);
      drawRuler();
      const n = Math.round(Math.abs(speed) / 10) * 10;
      const text = n ? `${speed > 0 ? 'Down' : 'Up'} ${n} px/s` : 'Stopped';
      if (speedOut.textContent !== text) speedOut.textContent = text;
    }
    return { pose: 'v', x: 0, y: d };
  },
  // swipe: right, left, up, down
  (t, live) => {
    const u = t % 6.8;
    const moves = [['right', .7, .42, 0], ['left', 2.4, -.42, 0], ['up', 4.1, 0, -.3], ['down', 5.8, 0, .24]];
    let x = 0, y = 0;
    for (const [name, at, mx, my] of moves) {
      const k = (u - at) / .55;
      if (k > 0 && k < 1) { x = mx * Math.sin(Math.PI * k); y = my * Math.sin(Math.PI * k); }
      if (live) dirs[name].classList.toggle('on', u > at + .22 && u < at + 1.4);
    }
    return { pose: 'three', x, y };
  },
  // freeze: the hand wanders, the cursor does not
  (t, live) => {
    const x = .22 * Math.sin(t * 1.25), y = .12 * Math.sin(t * 2.1);
    if (live) {
      ghostPts.push((240 + x * 760).toFixed(1) + ' ' + (135 + y * 800).toFixed(1));
      if (ghostPts.length > 110) ghostPts.shift();
      $('#ghost').setAttribute('d', 'M' + ghostPts.join('L'));
    }
    return { pose: 'fist', x, y };
  },
];
const STILL = [0, .6, 1.2, 1.3, 1.6, 1, .8];  // the moment shown when motion is reduced
const CONTACT = { pinch: [4, 8], rclick: [4, 12] };

function place(k, box) {
  const r = slots[k].getBoundingClientRect();
  if (k === 0 && vw > 900) {                      // hero: large, rising from the bottom edge
    const s = Math.min(r.height / 2.1, r.width / 1.85);
    return { x: r.left + r.width / 2 + .1 * s - box.left, y: r.top + 1.53 * s - box.top, s, bleed: 1 };
  }
  const s = Math.max(40, Math.min(r.height / 2.4, r.width / 1.9));
  return { x: r.left + r.width / 2 + .1 * s - box.left, y: r.top + r.height / 2 + .35 * s - box.top, s, bleed: 0 };
}

let current = -1, tau = 0, clock = 0, contactWas = false, touched = false, squeeze = 0;
const state = { i: 0, t: 0, active: 0, wipe: null };

story.addEventListener('pointerdown', e => {
  if (e.target.closest('a, button')) return;
  mouse.down = true; touched = true;
  mouse.x = e.clientX; mouse.y = e.clientY;
  ripples.push({ x: e.clientX, y: e.clientY, t0: clock, color: LOOK[state.active].tip, size: 90 });
});

function updateStory(sy, dt) {
  const box = stage.getBoundingClientRect();
  const pos = clamp((sy - story.offsetTop) / vh, 0, N - 1);
  const i = Math.min(N - 1, Math.floor(pos));
  let t = i < N - 1 ? clamp((pos - i - .28) / .6) : 0;
  if (reduce) t = t < .5 ? 0 : 1;
  const j = Math.min(N - 1, i + 1);
  const active = t < .5 ? i : j;
  if (active !== current) {
    current = active; tau = 0; fired = new Set(); trailPts.length = 0; ghostPts.length = 0;
    menu.classList.remove('open');
    Object.values(acts).forEach(a => a.classList.remove('on', 'pop', 'pop2'));
    Object.values(dirs).forEach(d => d.classList.remove('on'));
  }
  tau += dt;

  const e = inOut(t);
  const pa = place(i, box), pb = place(j, box);
  const where = { x: lerp(pa.x, pb.x, e), y: lerp(pa.y, pb.y, e) - Math.sin(Math.PI * e) * vh * .04, s: lerp(pa.s, pb.s, e), bleed: lerp(pa.bleed, pb.bleed, e) };
  const timeOf = k => reduce ? STILL[k] : (k === active ? tau : 0);
  const A = ACTS[i](timeOf(i), active === i, { place: pa, dt, touched });
  const B = t > 0 ? ACTS[j](timeOf(j), active === j, { place: pb, dt, touched }) : A;

  // Landmarks between the two shapes.
  const from = POSES[A.pose], to = POSES[B.pose];
  const pts = from.map((q, n) => [lerp(q[0], to[n][0], e), lerp(q[1], to[n][1], e)]);
  const ox = lerp(A.x, B.x, e), oy = lerp(A.y, B.y, e);
  const name = e < .5 ? A.pose : B.pose;
  const z = SEGS.map(s => depth(s, name));
  const palmV = PALM.map(n => pts[n]), armV = ARM.map(n => pts[n]);
  const poly = { v: palmV, c: centroid(palmV) }, arm = { v: armV, c: centroid(armV) };
  const burst = reduce ? 0 : Math.pow(Math.sin(Math.PI * t), 1.4);

  // The next colour floods out from the fingertips.
  const contactOf = (lm, pose) => {
    const pair = CONTACT[pose] || [8, 12];
    return [(lm[pair[0]][0] + lm[pair[1]][0]) / 2, (lm[pair[0]][1] + lm[pair[1]][1]) / 2];
  };
  let wipe = null;
  if (t > 0 && i !== j) {
    const tipPose = scenes[j].dataset.scene === 'click' ? 'pinch' : scenes[j].dataset.scene === 'rclick' ? 'rclick' : B.pose;
    const c = contactOf(POSES[tipPose], tipPose);
    const x = lerp(where.x, pb.x, e) + c[0] * where.s, y = lerp(where.y, pb.y, e) + c[1] * where.s;
    const far = Math.max(...[[0, 0], [vw, 0], [0, vh], [vw, vh]].map(([cx, cy]) => Math.hypot(cx - x, cy - y)));
    wipe = { x, y, r: inOut(clamp(t * 1.08 - .04)) * far * 1.02, top: box.top };
  }
  scenes.forEach((s, k) => {
    const clip = k === 0 || k <= i ? 'none'
      : k === j && wipe ? `circle(${wipe.r}px at ${wipe.x}px ${wipe.y}px)` : 'circle(0 at 50% 50%)';
    if (s.style.clipPath !== clip) s.style.clipPath = clip;
    s.style.pointerEvents = k === active ? '' : 'none';
  });

  // Chapter titles open up as they arrive.
  scenes.forEach((s, k) => {
    const h2 = $('h2', s);
    if (!h2) return;
    const arriving = k === j && t > 0 && !reduce;
    h2.style.fontStretch = arriving ? lerp(50, 100, e) + '%' : '100%';
    const demo = $('.demo', s);
    demo.style.translate = arriving ? `0 ${(1 - e) * 60}px` : '';
  });

  // Hero headline: squeezes with the pinch, then parts as you leave.
  squeeze += ((active === 0 && A.pose === 'pinch' ? 1 : 0) - squeeze) * Math.min(1, dt * 12);
  heroLines.forEach((line, n) => {
    line.style.fontStretch = (heroStretch[n] * (1 - .26 * squeeze)) + '%';
    line.style.transform = i === 0 && !reduce ? `translateX(${(n % 2 ? 1 : -1) * e * vw * .16}px)` : '';
  });

  // The cursors.
  const s = where.s, size = Math.round(clamp(s * .068, 8, 24));
  const wipeAt = (x, y) => wipe && Math.hypot(x - wipe.x, y + box.top - wipe.top - wipe.y) < wipe.r;
  const lookA = LOOK[i], lookB = LOOK[j];
  const spr = [lookA, lookB].map(l => [sprite(l.arrow, l.bg, size), sprite(l.tip, l.bg, Math.round(size * 1.08))]);
  const born = reduce ? 9 : clock;
  const cx = where.x + ox * s, cy = where.y + oy * s - .35 * s;
  for (const p of particles) {
    const visible = locate(p, pts, poly, arm, z);
    let x = where.x + (spot[0] + ox) * s, y = where.y + (spot[1] + oy) * s;
    let alpha = visible ? 1 : 0;
    // The forearm fades out early, except on the hero where it runs off the bottom edge.
    if (p.kind === 2) alpha *= 1 - clamp((spot[1] - lerp(.5, 1.32, where.bleed)) / lerp(.32, .6, where.bleed));
    // Wherever the hand moves, nothing covers the gesture bar.
    alpha *= 1 - clamp((y - lerp(vh - 130, vh * 2, where.bleed)) / 50);
    if (burst > 0) {                               // between shapes the hand breaks into a flock
      const a = burst * (p.seed - .5) * 2.6, grow = 1 + burst * p.seed * .55;
      const dx = x - cx, dy = y - cy, c = Math.cos(a), n = Math.sin(a);
      x = cx + (dx * c - dy * n) * grow + Math.sin(p.seed * 91 + clock * 2) * burst * s * .12;
      y = cy + (dx * n + dy * c) * grow + Math.cos(p.seed * 57 + clock * 2) * burst * s * .12;
      alpha = Math.max(alpha, burst);
    }
    if (born < 2.4 && !p.live) {                   // first load: cursors fly in and assemble
      p.live = true;
      p.x = x + Math.cos(p.seed * 40) * (vw * .3 + p.seed * vw * .4);
      p.y = y + Math.sin(p.seed * 40) * (vh * .5 + p.seed * vh * .4);
      p.hold = p.seed * .35;
    }
    if (born < 1.6 && born < (p.hold || 0)) continue;
    const slow = born < 2 ? p.tau * 2.4 : 0;
    const keep = p.tau;
    if (slow) p.tau = slow;
    const set = wipeAt(x, y) ? spr[1] : spr[0];
    fly(p, x, y, alpha, box.top, dt, set[p.tip && RAISED[name][SEGS[p.seg].f] ? 1 : 0]);
    p.tau = keep;
  }

  // A ring where the fingertips touch.
  const contact = CONTACT[name];
  if (contact && burst < .15) {
    const c = contactOf(pts, name);
    const x = where.x + (c[0] + ox) * s, y = where.y + (c[1] + oy) * s + box.top;
    const look = wipeAt(x, y - box.top) ? lookB : lookA;
    if (!contactWas) ripples.push({ x, y, t0: clock, color: look.tip, size: s * .6 });
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalAlpha = 1; ctx.strokeStyle = look.tip; ctx.lineWidth = 5;
    ctx.beginPath(); ctx.arc(x, y, s * .17, 0, 7); ctx.stroke();
  }
  contactWas = !!contact;

  Object.assign(state, { i, j, t, active, wipe });
}

/* ================= headline and title sizing ================= */
/* Fill `room` by changing the letters' width, not their size. */
function justify(line, room) {
  let lo = 50, hi = 150;
  for (let k = 0; k < 9; k++) {
    const mid = (lo + hi) / 2;
    line.style.fontStretch = mid + '%';
    if (line.getBoundingClientRect().width > room) hi = mid; else lo = mid;
  }
  line.style.fontStretch = lo + '%';
  return lo;
}
const heroLines = $$('.hero h1 .line');
let heroStretch = [100, 100, 100];
function fitType() {
  const h1 = $('.hero h1'), room = $('.hero .copy').clientWidth;
  h1.style.fontSize = '';
  let size = parseFloat(getComputedStyle(h1).fontSize);
  heroLines.forEach(l => { l.style.fontStretch = '88%'; l.style.transform = ''; });
  const widest = Math.max(...heroLines.map(l => l.getBoundingClientRect().width));
  size = Math.min(size * room / widest, vw > 900 ? vh * .215 : vh * .1);
  h1.style.fontSize = size + 'px';
  heroStretch = heroLines.map(l => justify(l, room));

  // The closing headline is justified the same way as the opening one.
  const closing = $('.finale h2'), lines = $$('span', closing), width = $('.finale .copy').clientWidth;
  closing.style.fontSize = '';
  lines.forEach(l => l.style.fontStretch = '100%');
  const longest = () => Math.max(...lines.map(l => l.getBoundingClientRect().width));
  closing.style.fontSize = Math.min(parseFloat(getComputedStyle(closing).fontSize) * width / longest(), vh * .24) + 'px';
  const target = longest();
  lines.forEach(l => justify(l, target));

  $$('.scene h2').forEach(h2 => {
    h2.style.fontSize = ''; h2.style.fontStretch = '100%';
    const col = h2.parentElement.clientWidth, w = h2.getBoundingClientRect().width;
    const px = parseFloat(getComputedStyle(h2).fontSize);
    h2.style.fontSize = Math.min(px * col / w, vh * (vw > 900 ? .2 : .09)) + 'px';
  });
}

/* ================= steadiness ================= */
const steady = $('#steady'), shake = $('#shake'), facts = $$('.facts li');
const wob = $('#wobble'), wg = wob.getContext('2d');
const letters = [];
shake.setAttribute('aria-label', shake.textContent.replace(/\s+/g, ' ').trim());
$$(':scope > span', shake).forEach(line => {
  const words = line.textContent.trim().split(' ');
  line.textContent = ''; line.setAttribute('aria-hidden', 'true');
  words.forEach((word, i) => {
    const w = document.createElement('span'); w.className = 'w';
    for (const ch of word) {
      const c = document.createElement('span'); c.className = 'c'; c.textContent = ch;
      w.appendChild(c); letters.push(c);
    }
    line.appendChild(w);
    if (i < words.length - 1) line.appendChild(document.createTextNode(' '));
  });
});

const SPOTS = [[.28, .35], [.72, .62], [.5, .28], [.34, .72]];
const raw = [], calm = [];
let calmAt = null;

function updateSteady(sy, dt) {
  const span = steady.offsetHeight - vh;
  const p = reduce ? 1 : clamp((sy - steady.offsetTop + vh * .25) / (span + vh * .25));
  const amp = (1 - inOut(clamp((p - .08) / .5))) * .085;
  letters.forEach((c, i) => {
    c.style.transform = amp < .002 ? '' :
      `translate(${Math.sin(clock * 31 + i * 7.3) * amp}em, ${Math.cos(clock * 27 + i * 4.1) * amp}em) rotate(${Math.sin(clock * 23 + i) * amp * 60}deg)`;
  });
  facts.forEach((f, i) => f.classList.toggle('on', p > [.2, .48, .74][i]));

  // Two views of one noisy signal: raw, and held the way Axis holds it.
  const w = wob.clientWidth, h = wob.clientHeight;
  if (wob.width !== Math.round(w * dpr) || wob.height !== Math.round(h * dpr)) {
    wob.width = Math.round(w * dpr); wob.height = Math.round(h * dpr);
    raw.length = calm.length = 0; calmAt = null;
  }
  const half = w / 2 - 12;
  const step = reduce ? 1 : clock / 2.6, n = Math.floor(step), k = inOut(clamp((step - n) / .34));
  const a = SPOTS[n % SPOTS.length], b = SPOTS[(n + 1) % SPOTS.length];
  const x = lerp(a[0], b[0], k) * half, y = lerp(a[1], b[1], k) * h;
  const amp2 = reduce ? 0 : Math.min(h * .07, 17);
  const rx = x + amp2 * (Math.sin(clock * 17) * .6 + Math.sin(clock * 41) * .45);
  const ry = y + amp2 * (Math.sin(clock * 21 + 1) * .6 + Math.sin(clock * 37) * .45);
  if (!calmAt) calmAt = [x, y];
  const dist = Math.hypot(rx - calmAt[0], ry - calmAt[1]);
  const follow = dist < amp2 * 2.2 ? .012 : 1 - Math.exp(-dt / .09);
  calmAt[0] += (rx - calmAt[0]) * follow; calmAt[1] += (ry - calmAt[1]) * follow;
  raw.push([rx, ry]); calm.push([calmAt[0], calmAt[1]]);
  if (raw.length > 80) { raw.shift(); calm.shift(); }

  wg.setTransform(dpr, 0, 0, dpr, 0, 0);
  wg.clearRect(0, 0, w, h);
  [[raw, PAPER, 0], [calm, SUN, half + 24]].forEach(([path, color, dx]) => {
    wg.save(); wg.translate(dx, 0);
    wg.strokeStyle = 'rgba(239,241,248,.28)'; wg.lineWidth = 2;
    wg.beginPath(); wg.roundRect(1, 1, half - 2, h - 2, 18); wg.stroke();
    const [tx, ty] = [b[0] * half, b[1] * h];
    const reach = Math.min(54, half * .24);              // stays inside narrow panels
    wg.beginPath(); wg.roundRect(tx - reach, ty - 22, reach * 2, 44, 22); wg.stroke();
    wg.strokeStyle = color; wg.globalAlpha = .55; wg.lineWidth = 2; wg.lineJoin = 'round';
    wg.beginPath(); path.forEach(([px, py], i) => i ? wg.lineTo(px, py) : wg.moveTo(px, py)); wg.stroke();
    wg.globalAlpha = 1;
    const [px, py] = path[path.length - 1];
    wg.translate(px - 5 * 1.9, py - 2.5 * 1.9); wg.scale(1.9, 1.9);
    wg.fillStyle = color; wg.fill(ARROW);
    wg.restore();
  });
}

/* ================= how it works ================= */
const how = $('#how'), track = $('#track'), panels = $$('.panel');
const NS = 'http://www.w3.org/2000/svg';
const el = (parent, tag, attrs = {}, text) => {
  const node = document.createElementNS(NS, tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (text !== undefined) node.textContent = text;
  parent.appendChild(node);
  return node;
};
const canvasFor = id => el($(id), 'svg', { viewBox: '0 0 600 360', preserveAspectRatio: 'xMidYMid meet' });

/* A skeleton hand that can be re-posed by moving its lines. */
function skeleton(svg, cx, cy, s, color, width) {
  const g = el(svg, 'g');
  const palm = el(g, 'polygon', { fill: color, 'fill-opacity': .14, stroke: color, 'stroke-width': width, 'stroke-linejoin': 'round' });
  const bones = SEGS.map(() => el(g, 'line', { stroke: color, 'stroke-width': width, 'stroke-linecap': 'round' }));
  const joints = POSES.open.slice(0, 21).map(() => el(g, 'circle', { r: width * 1.2, fill: color }));
  const at = q => [cx + q[0] * s, cy + q[1] * s];
  return {
    g, at,
    set(pts) {
      joints.forEach((joint, i) => {
        const [x, y] = at(pts[i]);
        joint.setAttribute('cx', x); joint.setAttribute('cy', y);
      });
      palm.setAttribute('points', [0, 1, 5, 9, 13, 17].map(i => at(pts[i]).join(',')).join(' '));
      SEGS.forEach((seg, i) => {
        const [x1, y1] = at(pts[seg.a]), [x2, y2] = at(pts[seg.b]);
        for (const [k, v] of Object.entries({ x1, y1, x2, y2 })) bones[i].setAttribute(k, v);
      });
    },
  };
}

// 1. the phone as a camera
const cam = canvasFor('#vis-camera');
el(cam, 'rect', { x: 90, y: 62, width: 420, height: 236, rx: 38, fill: 'none', stroke: PAPER, 'stroke-width': 7 });
el(cam, 'rect', { x: 112, y: 82, width: 376, height: 196, rx: 20, fill: COBALT });
el(cam, 'circle', { cx: 101, cy: 180, r: 5.5, fill: SUN });
const camHand = skeleton(cam, 300, 205, 74, PAPER, 9);
camHand.set(POSES.open);
const frameBox = el(cam, 'rect', { x: 218, y: 90, width: 164, height: 180, rx: 8, fill: 'none', stroke: SUN, 'stroke-width': 3, 'stroke-dasharray': '22 16' });

// 2. the 21 tracked points
const dots = canvasFor('#vis-points');
const dotHand = skeleton(dots, 300, 232, 138, PAPER, 3);
dotHand.g.setAttribute('opacity', .45);
dotHand.set(POSES.open);
const marks = POSES.open.slice(0, 21).map((q, i) => {
  const [x, y] = dotHand.at(q), g = el(dots, 'g');
  el(g, 'circle', { cx: x, cy: y, r: 9, fill: i % 4 === 0 && i ? SUN : PAPER });
  el(g, 'text', { x: x + (i > 0 && i < 5 ? -13 : 13), y: y + 5, fill: PAPER, 'font-size': 14, 'text-anchor': i > 0 && i < 5 ? 'end' : 'start' }, i);
  return g;
});

// 3. a shape becomes a gesture
const sign = canvasFor('#vis-gesture');
const signHand = skeleton(sign, 190, 228, 118, PAPER, 6);
const signName = el(sign, 'text', { x: 340, y: 195, fill: SUN, 'font-size': 46, style: 'font-family: var(--display); font-weight: 900' });
const SIGNS = [['open', 'Move'], ['pinch', 'Click'], ['rclick', 'Right-click'], ['v', 'Scroll'], ['three', 'Swipe'], ['fist', 'Freeze']];
let signPts = POSES.open.map(q => q.slice());
signHand.set(signPts);

// 4. camera frames versus cursor updates
const flow = canvasFor('#vis-cursor');
const curve = u => [50 + u * 500, 190 - Math.sin(u * Math.PI * 2) * 85 - u * 20];
el(flow, 'path', { d: 'M' + Array.from({ length: 101 }, (_, i) => curve(i / 100).join(' ')).join('L'), fill: 'none', stroke: PAPER, 'stroke-opacity': .25, 'stroke-width': 2 });
const ticksUp = Array.from({ length: 49 }, (_, i) => {
  const [x, y] = curve(i / 48);
  return el(flow, 'circle', { cx: x, cy: y, r: i % 4 ? 4 : 11, fill: i % 4 ? PAPER : 'none', stroke: i % 4 ? 'none' : SUN, 'stroke-width': 3.5 });
});
el(flow, 'circle', { cx: 64, cy: 322, r: 10, fill: 'none', stroke: SUN, 'stroke-width': 3.5 });
el(flow, 'text', { x: 84, y: 328, fill: PAPER, 'font-size': 17 }, 'Camera frame');
el(flow, 'circle', { cx: 252, cy: 322, r: 4.5, fill: PAPER });
el(flow, 'text', { x: 268, y: 328, fill: PAPER, 'font-size': 17 }, 'Cursor update');
const runner = el(flow, 'path', { d: 'M0 0V27L6.6 20.7L11.2 31.3L15.5 29.4L10.9 19H20Z', fill: SUN, stroke: INK, 'stroke-width': 2 });

function updateHow(sy, dt) {
  const span = how.offsetHeight - vh;
  const p = clamp((sy - how.offsetTop) / Math.max(1, span));
  const max = Math.max(0, track.scrollWidth - track.parentElement.clientWidth + 2 * parseFloat(getComputedStyle(track.parentElement).paddingLeft));
  track.style.transform = reduce ? '' : `translateX(${-p * max}px)`;

  const bob = reduce ? 0 : Math.sin(clock * 1.6) * 16;
  camHand.g.setAttribute('transform', `translate(${bob} 0)`);
  frameBox.setAttribute('x', 218 + bob);

  const seen = clamp((vw * .95 - panels[1].getBoundingClientRect().left) / (vw * .65));
  marks.forEach((m, i) => m.setAttribute('opacity', reduce || seen * 23 > i ? 1 : 0));

  const [pose, label] = SIGNS[reduce ? 1 : Math.floor(clock / 1.5) % SIGNS.length];
  const k = reduce ? 1 : Math.min(1, dt * 11);
  signPts = signPts.map((q, i) => [lerp(q[0], POSES[pose][i][0], k), lerp(q[1], POSES[pose][i][1], k)]);
  signHand.set(signPts);
  if (signName.textContent !== label) signName.textContent = label;

  const u = reduce ? .6 : (clock * .22) % 1;
  const [x, y] = curve(u);
  runner.setAttribute('transform', `translate(${x} ${y})`);
  ticksUp.forEach((t, i) => t.setAttribute('opacity', i / 48 <= u ? 1 : .22));
}

/* ================= finale: the cursors become one cursor ================= */
const finale = $('#finale'), bigslot = $('.bigslot'), finalBtn = $('#finale .btn');
const OUTLINE = [[5, 2.5], [5, 19.3], [9.1, 15.4], [12, 22], [14.7, 20.8], [11.8, 14.3], [17.5, 14.3]];
(function assignCursorShape() {
  const d = Math.sqrt(128 / (particles.length * .9)), points = [];
  OUTLINE.forEach((a, i) => {                        // crisp edge first
    const b = OUTLINE[(i + 1) % OUTLINE.length], n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / d);
    for (let k = 0; k < n; k++) points.push([lerp(a[0], b[0], k / n), lerp(a[1], b[1], k / n)]);
  });
  let row = 0;
  for (let y = 2.5; y < 22; y += d * .87, row++)
    for (let x = 5 + (row % 2) * d / 2; x < 17.5; x += d)
      if (inPoly(x, y, OUTLINE) && OUTLINE.every((a, i) => segDist(x, y, ...a, ...OUTLINE[(i + 1) % OUTLINE.length])[0] > d * .7)) points.push([x, y]);
  points.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
  const R = rng(3);
  particles.map((p, i) => i).sort((a, b) => particles[a].seed - particles[b].seed).forEach((index, i) => {
    const p = particles[index];
    p.end = i < points.length ? points[i] : null;
    p.from = [R(), R()];
  });
})();

let hoverFinal = 0, overBtn = false;
finalBtn.addEventListener('pointerenter', () => overBtn = true);
finalBtn.addEventListener('pointerleave', () => overBtn = false);

function updateFinale(dt) {
  const box = finale.getBoundingClientRect(), r = bigslot.getBoundingClientRect();
  const p = reduce ? 1 : clamp((vh - box.top) / (vh * .9));
  const e = inOut(p);
  const k = Math.min(r.height / 21, r.width / 14.5);
  hoverFinal += ((overBtn ? 1 : 0) - hoverFinal) * Math.min(1, dt * 8);
  const x0 = r.left + (r.width - 12.5 * k) / 2 - box.left - hoverFinal * 30;
  const y0 = r.top + (r.height - 19.5 * k) / 2 - box.top - hoverFinal * 16;
  const size = Math.round(clamp(k * .5, 8, 22));
  const white = sprite(PAPER, COBALT, size), gold = sprite(SUN, COBALT, size);
  for (const q of particles) {
    if (!q.end) continue;
    const sx = q.from[0] * vw, sy2 = q.from[1] * box.height * 1.2 - box.height * .1;
    const x = lerp(sx, x0 + (q.end[0] - 5) * k, e), y = lerp(sy2, y0 + (q.end[1] - 2.5) * k, e);
    fly(q, x, y, clamp(p * 1.6), box.top, dt, q.from[1] > .9 ? gold : white);
  }
}

/* ================= nav, rail, links ================= */
const nav = $('#nav'), mark = $('.mark'), links = $('.nav nav'), rail = $('#rail');
const railButtons = $$('button', rail);
const solids = $$('[data-nav]');

function updateChrome() {
  const navY = nav.offsetHeight / 2;
  const under = solids.find(s => { const r = s.getBoundingClientRect(); return r.top <= navY && r.bottom > navY; });
  if (under) {
    mark.style.color = links.style.color = under.dataset.nav === 'ink' ? INK : PAPER;
    nav.style.background = under.dataset.bg;
  } else {
    nav.style.background = '';
    const colorAt = node => {
      const r = node.getBoundingClientRect(), w = state.wipe;
      const inside = w && Math.hypot(r.left + r.width / 2 - w.x, r.top + r.height / 2 - w.top - w.y) < w.r;
      return LOOK[inside ? state.j : state.i].fg;
    };
    mark.style.color = colorAt(mark);
    links.style.color = colorAt(links);
    rail.style.color = colorAt(rail);
  }
  rail.classList.toggle('off', state.active === 0);
  railButtons.forEach((b, i) => {
    if (state.active === i + 1) b.setAttribute('aria-current', 'step');
    else b.removeAttribute('aria-current');
  });
}

const goTo = (k, smooth = true) =>
  scrollTo({ top: story.offsetTop + k * innerHeight, behavior: smooth && !reduce ? 'smooth' : 'auto' });
$$('[data-go]').forEach(a => a.addEventListener('click', e => { e.preventDefault(); goTo(+a.dataset.go); }));
// Keyboard users tabbing into a covered chapter get scrolled to it.
scenes.forEach((s, k) => s.addEventListener('focusin', () => { if (state.active !== k) goTo(k); }));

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
function resize() {
  dpr = Math.min(2, devicePixelRatio || 1);
  vw = document.documentElement.clientWidth; vh = innerHeight;
  canvas.width = Math.round(vw * dpr); canvas.height = Math.round(vh * dpr);
  canvas.style.width = vw + 'px'; canvas.style.height = vh + 'px';
  sprites.clear();
  fitType();
}

let last = performance.now(), sy = scrollY, mode = '';
function frame() {
  const now = performance.now(), dt = clamp((now - last) / 1000, 0, .05);
  last = now; clock += dt;
  // Ease the scroll position that drives the animation; native scrolling is untouched.
  sy = reduce || Math.abs(scrollY - sy) > vh * 2 ? scrollY : lerp(sy, scrollY, 1 - Math.exp(-dt / .085));

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const onScreen = node => { const r = node.getBoundingClientRect(); return r.bottom > 0 && r.top < vh; };
  const nextMode = onScreen(story) ? 'story' : onScreen(finale) ? 'finale' : '';
  if (nextMode !== mode) {
    if (nextMode === 'finale' || mode === 'finale') particles.forEach(p => { p.live = false; p.a = 0; });
    mode = nextMode;
  }
  if (mode === 'story') updateStory(sy, dt);
  else if (mode === 'finale') updateFinale(dt);
  if (onScreen(steady)) updateSteady(sy, dt);
  if (onScreen(how)) updateHow(sy, dt);

  for (let n = ripples.length - 1; n >= 0; n--) {
    const r = ripples[n], u = (clock - r.t0) / .55;
    if (u >= 1) { ripples.splice(n, 1); continue; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalAlpha = 1 - u; ctx.strokeStyle = r.color; ctx.lineWidth = 6 * (1 - u) + 1;
    ctx.beginPath(); ctx.arc(r.x, r.y, r.size * (.2 + 1.3 * (1 - Math.pow(1 - u, 3))), 0, 7); ctx.stroke();
  }
  updateChrome();
  requestAnimationFrame(frame);
}

let resizing = 0;
addEventListener('resize', () => { cancelAnimationFrame(resizing); resizing = requestAnimationFrame(resize); });
resize();
document.fonts.ready.then(() => {
  fitType();
  const k = scenes.findIndex(s => s.id && '#' + s.id === location.hash);
  if (k > 0) { goTo(k, false); sy = scrollY; }
});
requestAnimationFrame(frame);
})();
