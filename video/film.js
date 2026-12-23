// The fastscan film. render(t) draws the frame at t seconds and depends on nothing else.
// Every number and every bit pattern on screen is measured; see README.md.
const D = window.DATA, cv = document.getElementById('c'), g = cv.getContext('2d');
const RUST = '#A93512', RUSTD = '#8A2809', INK = '#170E0C', BONE = '#FCEFE0', SKY = '#8FDBFA', DIM = '#4A2A20', EMBER = '#E2602F';
const LEN = 120, W = 1920, H = 1080;
// ---------- time and motion
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), lerp = (a, b, k) => a + (b - a) * k;
const seg = (t, a, b) => clamp((t - a) / (b - a));
const out = k => 1 - Math.pow(1 - k, 4), io = k => k < .5 ? 8 * k ** 4 : 1 - Math.pow(-2 * k + 2, 4) / 2, inn = k => k ** 3;
const E = (t, a, b) => out(seg(t, a, b)), IO = (t, a, b) => io(seg(t, a, b));
const rng = s => () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 4294967296);
const mixc = (a, b, k) => { const p = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)), [x, y] = [p(a), p(b)]; return `rgb(${x.map((v, i) => Math.round(lerp(v, y[i], k))).join()})`; };
const rect = (x, y, w, h, c, a = 1) => { if (a <= 0) return; g.globalAlpha = a; g.fillStyle = c; g.fillRect(x, y, w, h); g.globalAlpha = 1; };
// ---------- type
function put(s, x, y, size, c = BONE, o = {}) {
  g.font = `${size}px ${o.f || 'FM'}`; g.textAlign = o.align || 'left'; g.textBaseline = 'alphabetic';
  g.letterSpacing = (o.ls ?? (size > 60 ? -size * .012 : 0)) + 'px'; g.globalAlpha = o.a ?? 1; g.fillStyle = c; g.fillText(s, x, y);
  const w = g.measureText(s).width; g.globalAlpha = 1; g.letterSpacing = '0px'; return w;
}
/** Lines that rise from behind their own baseline at `a` and leave at `b`. */
function say(t, a, b, lines, x, y, size, c = BONE, o = {}) {
  if (t < a || t > b + .35) return;
  [].concat(lines).forEach((s, i) => {
    const k = E(t, a + i * .12, a + i * .12 + .7), q = inn(seg(t, b + i * .03, b + .3)), lh = size * (o.lh || 1.18), yy = y + i * lh;
    g.save(); g.beginPath(); g.rect(0, yy - size * 1.02, W, size * 1.34); g.clip();
    put(s, x, yy + (1 - k) * size * 1.3 - q * size * 1.4, size, c, o); g.restore();
  });
}
const num = n => Math.round(n).toLocaleString('en-US');
// ---------- shared pieces
function trace(v, x, y, w, amp, k, c, lw = 4, from = 0) {
  g.strokeStyle = c; g.lineWidth = lw; g.lineJoin = 'round'; g.beginPath();
  const n = v.length - 1, end = k * n;
  for (let i = Math.floor(from * n); i <= Math.floor(end); i++) g.lineTo(x + i / n * w, y - v[i] * amp);
  if (end < n) { const i = Math.floor(end), f = end - i; g.lineTo(x + end / n * w, y - lerp(v[i], v[i + 1], f) * amp); }
  g.stroke();
}
const WA = D.raster[4], WB = D.raster[14];
// Coefficient bits: 0..1023 rose above the usual level, 1024..2047 fell below. Drawn as two 32 x 32 halves.
const cell = b => b < 1024 ? [b % 32, b >> 5] : [32 + b % 32, (b - 1024) >> 5];
const setA = new Set(D.A.zbits), setB = new Set(D.B.zbits), setS = new Set(D.S.zbits);
function card(x, y, s, c, a = 1) { rect(x - 6, y - 6, 64 * s + 12, 32 * s + 12, c, a); }

// ============================================================ 1. two cracks, 0-9
function s1(t) {
  const m = IO(t, 6.5, 7.4), y = 500, ya = lerp(390, y, m), yb = lerp(690, y, m), fly = IO(t, 8.4, 9.1);
  const amp = lerp(lerp(120, 190, m), 6, fly), w = lerp(1680, 120, fly), x = lerp(120, 900, fly);
  const lab = 1 - seg(t, 6.4, 6.8);
  put('27 June 2019', 120, 215, 46, BONE, { a: seg(t, .4, .8) * lab }); put('17:25 local time on Mars', 430, 215, 46, BONE, { a: seg(t, .7, 1.1) * lab * .75 });
  put('11 June 2021', 120, 555, 46, SKY, { a: seg(t, 3.9, 4.2) * lab }); put('17:25 local time on Mars', 430, 555, 46, SKY, { a: seg(t, 4.1, 4.4) * lab * .85 });
  if (t > .6) trace(WA, x, ya, w, amp, seg(t, .6, 3.6), BONE, lerp(4.5, 9, m));
  if (t > 4) trace(WB, x, yb, w, amp, seg(t, 4, 6), SKY, lerp(4.5, 4, m));
  say(t, 1.5, 3.9, 'Something cracked on Mars.', 120, 930, 84);
  say(t, 4.6, 6.6, '696 Martian days later, it cracked again.', 120, 930, 84);
  say(t, 7.0, 8.7, 'Same shape. Same minute of the day.', 120, 930, 84);
}
// ============================================================ 2. all pairs, 9-18
function s2(t) {
  const N = 39.6e6, k = IO(t, 9.2, 13), end = 780, s = 420 * Math.pow(end / N / 420, k), fx = .24, fy = .7;
  const cx = lerp(960, 1020 + fx * end, k), cy = lerp(470, 150 + fy * end, k);
  const L = Math.max(0, cx - fx * N * s), R = Math.min(W, cx + (1 - fx) * N * s), T = Math.max(0, cy - fy * N * s), B = Math.min(H, cy + (1 - fy) * N * s);
  rect(L, T, R - L, B - T, RUSTD, seg(t, 9, 9.5));
  g.strokeStyle = BONE;
  for (let p = 0; p < 9; p++) {
    const d = s * 8 ** p; if (d < 12 || d > 2600) continue;
    g.globalAlpha = .34 * clamp((d - 12) / 50) * seg(t, 9, 9.6) * (1 - .55 * seg(t, 12.6, 13.4)); g.lineWidth = 1.5; g.beginPath();
    for (let x = cx - d / 2 - Math.floor((cx - L) / d) * d; x < R; x += d) if (x > L) { g.moveTo(x, T); g.lineTo(x, B); }
    for (let y = cy - d / 2 - Math.floor((cy - T) / d) * d; y < B; y += d) if (y > T) { g.moveTo(L, y); g.lineTo(R, y); }
    g.stroke();
  }
  g.globalAlpha = 1;
  const q = Math.max(5, s), pulse = .5 + .5 * Math.sin((t - 9) * Math.PI * 2);
  rect(cx - q / 2, cy - q / 2, q, q, SKY);
  if (s < 5) { g.strokeStyle = SKY; g.lineWidth = 3; g.globalAlpha = .9 - .6 * pulse; g.beginPath(); g.arc(cx, cy, 16 + 14 * pulse, 0, 7); g.stroke(); g.globalAlpha = 1; }
  const h = clamp((s - 200) / 200); if (h > 0) { trace(WA, cx - s * .4, cy, s * .8, s * .2, 1, INK, 4); }
  say(t, 9.5, 11.4, ['Nobody knew', 'what to look for.'], 120, 850, 84);
  say(t, 11.7, 13.7, ['So compare', 'every moment', 'with every other.'], 120, 750, 84);
  if (t > 13.7) {
    const v = 281 * out(seg(t, 13.8, 15)); put(num(v), 112, 420, 300, BONE, { f: 'FX', a: seg(t, 13.7, 14) });
    say(t, 14, 19, 'trillion pairs of moments', 120, 505, 62);
    say(t, 14.3, 19, ['39.6 million windows from four years', 'of recordings, in three frequency bands'], 120, 575, 34, BONE, { lh: 1.35 });
    say(t, 15.3, 19, 'Brute force: 28 hours', 120, 780, 72); say(t, 16.3, 19, 'fastscan: 29 seconds', 120, 875, 72, SKY);
  }
}
// ============================================================ 3. fingerprint, 18-34
const maxB = [...Array(32)].map((_, r) => Math.max(...[...Array(32)].map((_, c) => D.A.bands[c * 32 + r])));
const zmax = 14;
function s3(t) {
  const X = 1000, Y = 210, S = 22;   // the 32 x 32 patch
  say(t, 18.5, 26.9, ['First, turn sound', 'into a barcode.'], 120, 240, 84);
  // the window squeezes into the patch's width
  const m = IO(t, 19.3, 20.3), tx = lerp(120, X, m), tw = lerp(1680, 32 * S, m), ty = lerp(620, 985, m);
  if (t < 24.8) { g.globalAlpha = 1 - seg(t, 24.3, 24.8); trace(D.window, tx, ty, tw, lerp(230, 70, m), seg(t, 18, 18.9), BONE, lerp(5, 3, m)); g.globalAlpha = 1; }
  if (t > 20) {
    const fly = IO(t, 26.7, 27.9), GS = 20, GX = 320, GY = 170;
    for (let r = 0; r < 32; r++) for (let c = 0; c < 32; c++) {
      const i = r * 32 + c, ka = seg(t, 20 + c * .035, 20.35 + c * .035); if (!ka) continue;
      const v = Math.pow(D.A.bands[c * 32 + r] / maxB[r], .42), z = D.A.z[i];
      const w = seg(t, 22.4 + (r + c) * .02, 22.7 + (r + c) * .02), on = setA.has(i) || setA.has(i + 1024);
      const px = X + c * S, py = Y + (31 - r) * S, za = Math.pow(clamp(Math.abs(z) / zmax), .6);
      if (w < 1) { const h = out(ka); rect(px + 1, py + 1 + (1 - h) * (900 - py), S - 2, S - 2, mixc(INK, BONE, v), ka * (1 - w)); }
      if (w > 0) {
        const drop = on ? 0 : inn(seg(t, 24.6 + ((i * 37) % 97) / 97 * .9, 25.2 + ((i * 37) % 97) / 97 * .9));
        const pick = on ? E(t, 24.7, 25.5) : 0, col = z > 0 ? BONE : EMBER, a = lerp(lerp(.08, 1, za), 1, pick) * (1 - drop) * w;
        const [gx, gy] = cell(z > 0 ? i : i + 1024), sz = lerp(S - 2, GS - 2, fly);
        if (!on && drop >= 1) continue;
        const arc = Math.sin(fly * Math.PI) * -70 * ((i * 13 % 11) / 11);
        rect(lerp(px + 1, GX + gx * GS + 1, fly), lerp(py + 1, GY + gy * GS + 1, fly) + arc + drop * 60, sz, sz, col, a);
      }
    }
    const la = seg(t, 20.8, 21.2) * (1 - seg(t, 22.2, 22.5));
    ['vertical', 'north', 'east'].forEach((s, i) => put(s, X + 32 * S + 22, Y + (31 - [6, 17, 27][i]) * S + 18, 32, BONE, { a: la * .85 }));
    if (t > 27) {
      g.strokeStyle = DIM; g.lineWidth = 3; g.globalAlpha = seg(t, 27.2, 27.8) * (1 - seg(t, 28.9, 29.2));
      g.strokeRect(GX - 8, GY - 8, 32 * GS + 12, 32 * GS + 16); g.strokeRect(GX + 32 * GS + 0, GY - 8, 32 * GS + 12, 32 * GS + 16); g.globalAlpha = 1;
    }
  }
  say(t, 20.4, 22.1, ['Which frequencies ring,', 'moment by moment'], 120, 500, 48, BONE, { lh: 1.3 });
  say(t, 22.4, 24.3, ['How each patch differs', 'from the usual noise'], 120, 500, 48, BONE, { lh: 1.3 });
  say(t, 24.6, 26.5, ['Keep the 200', 'strangest details'], 120, 500, 48, BONE, { lh: 1.3 });
  say(t, 27.2, 28.9, '2,048 bits. 256 bytes. That is the whole memory of the moment.', 960, 940, 52, BONE, { align: 'center' });
}
function s3b(t) {   // 29-34: compare
  const S = 12, draw = (x, y, a, b, t0, shared, l1, l2) => {
    const k = E(t, t0, t0 + .6), all = new Set([...a, ...b]); card(x, y, S, '#21130F', k); let n = 0;
    const seen = seg(t, t0 + .5, t0 + 1.7) * 64;
    for (const bit of all) {
      const [c, r] = cell(bit), both = a.has(bit) && b.has(bit), lit = c < seen; if (both && lit) n++;
      rect(x + c * S + 1, y + r * S + 1, S - 2, S - 2, both && lit ? SKY : a.has(bit) ? '#8F6A58' : '#6B3A26', k);
    }
    if (seen > 0 && seen < 64) rect(x + seen * S - 2, y - 14, 4, 32 * S + 28, SKY);
    put(String(n), x - 6, y + 32 * S + 178, 190, SKY, { f: 'FX', a: seg(t, t0 + .5, t0 + .7) });
    const w = shared > 99 ? 335 : 215;
    put(l1, x + w, y + 32 * S + 108, 44, BONE, { a: seg(t, t0 + .7, t0 + 1.1) }); put(l2, x + w, y + 32 * S + 166, 44, BONE, { a: seg(t, t0 + .7, t0 + 1.1) * .75 });
  };
  draw(120, 290, setA, setB, 29.2, 169, 'of 200 bits match', '2019 and 2021 cracks'); if (t > 31.3) draw(1032, 290, setA, setS, 31.3, 21, 'of 200 bits match', 'a random moment');
  say(t, 29.3, 33.6, 'Similar sounds get similar barcodes.', 120, 200, 84);
}
// ============================================================ 4. collide, 34-56
const bitsOf = { A: new Set(D.A.bits), B: new Set(D.B.bits), S: new Set(D.S.bits) };
const ROWS = [['A', '2019 crack', BONE], ['B', '2021 crack', BONE], ['S', 'random moment', EMBER]];
const Y4 = [400, 545, 690];
function s4(t) {
  say(t, 34.2, 41.6, 'Don’t compare. Ask a question.', 120, 200, 84);
  say(t, 35.2, 38.4, 'Shuffle the bits. Which filled one comes first?', 120, 930, 56);
  say(t, 38.8, 41.6, 'The chance of the same answer equals their similarity: 73%.', 120, 930, 56, SKY);
  say(t, 42, 46.6, 'Five answers make an address.', 120, 200, 84);
  say(t, 43.6, 46.6, 'Two random moments share all five about once in 2 million tries.', 120, 930, 56);
  // which of the five lanes is on screen
  const lane = t < 42 ? 1 : [0, 1, 2, 3, 4][Math.min(4, Math.floor((t - 42) / .4))], out4 = 1 - seg(t, 46.6, 47), CW = 36, X = 440;
  ROWS.forEach(([id, name, col], r) => {
    const a = seg(t, 34.8 + r * .15, 35.2 + r * .15) * out4, y = Y4[r]; put(name, 120, y + 46, 40, col, { a });
    const bits = D.hit.lanes[lane], own = bitsOf[id], rank = D.hit[id.toLowerCase()][lane], strip = t < 44 ? 1 : 1 - E(t, 44, 44.6);
    const t0 = t < 42 ? 36.3 : 42 + lane * .4, sp = t < 42 ? .14 : .012, head = (t - t0) / sp;
    for (let p = 0; p < 31; p++) {
      const x = X + p * CW, set = own.has(bits[p]), past = p <= rank && head >= p, first = p === rank && past;
      const shuffle = t < 36.1 ? Math.round(t * 14) : 0, s2 = shuffle ? own.has((bits[p] * 7 + shuffle * 131) % 2048) : set;
      rect(x, y, CW - 5, 64, first ? (id === 'S' ? EMBER : SKY) : s2 ? '#C9AE9C' : '#38201A', a * strip * (head > rank && p > rank ? .35 : 1));
      if (first) rect(x, y - 12, CW - 5, 5, id === 'S' ? EMBER : SKY, a * strip);
    }
    const hx = Math.min(head, rank); if (head > 0 && head < rank + 1 && t < 42) rect(X + hx * CW - 3, y - 14, 3, 92, BONE, a);
    // answers, counted from 1
    const big = E(t, 44, 44.8);
    for (let q = 0; q < 5; q++) {
      const when = 42.3 + q * .4, v = D.hit[id.toLowerCase()][q] + 1; let k = seg(t, when, when + .15);
      if (q === 1 && t < 42) k = head > rank ? E(t, t0 + rank * sp, t0 + rank * sp + .3) : 0;
      const x = t < 42 ? 1610 : lerp(1590 + q * 62, 560 + q * 230, big), size = t < 42 ? 96 : lerp(56, 130, big);
      if (k) put(String(v), x, y + lerp(56, 78, t < 42 ? .3 : big), size, id === 'S' ? EMBER : SKY, { f: 'FX', a: k * out4, align: t < 42 ? 'left' : 'center' });
    }
  });
}
// 47-56: windows fall into buckets
const COLS = 42, RW = 15, BS = 40, BX = 120, BY = 262, shuffles = [];
for (let s = 0; s < 40; s++) {
  const r = rng(77 + s * 991), cells = [...Array(COLS * RW).keys()]; for (let i = cells.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1));[cells[i], cells[j]] = [cells[j], cells[i]]; }
  const dots = [], pairs = 6 + Math.floor(r() * 3); let at = 0;
  for (let p = 0; p < pairs; p++, at++) dots.push([cells[at], 1, r(), r()], [cells[at], 1, r(), r()]);
  while (dots.length < 340) dots.push([cells[at++], 0, r(), r()]);
  shuffles.push(dots);
}
function s4b(t) {
  const starts = [47, 51]; for (let x = 52; x < 53.9; x += .5) starts.push(x); for (let x = 54; x < 54.6; x += .25) starts.push(x);
  let n = 0; while (n + 1 < starts.length && t >= starts[n + 1]) n++;
  const len = (starts[n + 1] ?? 56.2) - starts[n], u = (t - starts[n]) / len, slow = n === 0, a = seg(t, 47, 47.5) * (1 - seg(t, 55.7, 56)); g.save(); g.beginPath(); g.rect(0, 225, W, H); g.clip();
  for (let i = 0; i < COLS * RW; i++) rect(BX + (i % COLS) * BS + 1, BY + Math.floor(i / COLS) * BS + 1, BS - 3, BS - 3, '#21130F', a);
  shuffles[n].forEach(([c, pair, r1, r2], i) => {
    const second = pair && i % 2, tx = BX + (c % COLS) * BS + 18 + (pair ? (second ? 7 : -7) : 0), ty = BY + Math.floor(c / COLS) * BS + 18;
    const d = slow ? .1 + r1 * .28 : r1 * .15, f = slow ? .16 : .35, k = clamp((u - d) / f), e = 1 - (1 - k) ** 3, x = lerp(BX + r2 * COLS * BS, tx, e), y = lerp(-40 - r1 * 200, ty, k * k * (3 - 2 * k));
    const met = clamp((u - (slow ? .56 : .5)) / .1);
    if (pair && met > 0 && !second) rect(tx + 7 - 19, ty - 18, BS - 3, BS - 3, SKY, a * met * (slow ? 1 : 1 - clamp((u - .8) / .2)));
    g.globalAlpha = a * (pair ? 1 : 1 - .82 * met); g.fillStyle = pair && met > 0 ? INK : BONE; g.beginPath(); g.arc(x, y, pair ? 6 : 5, 0, 7); g.fill(); g.globalAlpha = 1;
  });
  g.restore();
  say(t, 47.2, 55.6, 'Similar moments land in the same bucket.', 120, 190, 84);
  say(t, 49.4, 51.8, 'Loners are never compared with anything.', 120, 975, 56);
  say(t, 52.1, 55.6, 'Reshuffle and repeat. One meeting is enough.', 120, 975, 56, SKY);
  const count = t < 51 ? 1 : Math.round(lerp(2, 456, inn(seg(t, 51, 54.6)) ** .8)); put(`shuffle ${count} of 456`, 1800, 975, 40, BONE, { align: 'right', a: a * seg(t, 51, 51.3) * .8 });
}
// ============================================================ 5. check and grow, 56-66
const quart = b => { const [c, r] = cell(b); return [c, r % 8, r >> 3]; };
function s5(t) {   // 56-61 fold
  say(t, 56.2, 60.7, 'Check each meeting cheaply.', 120, 190, 84);
  say(t, 57.4, 60.7, ['Fold the barcode in four. A fold can hide a difference,', 'but never invent one, so a clear mismatch is final.'], 120, 880, 52, BONE, { lh: 1.35 });
  const S = 14, X = 512, a = seg(t, 56.2, 56.6) * (1 - seg(t, 60.6, 61)), f = [IO(t, 57.2, 58), IO(t, 58.1, 58.9)];
  // two folds: 32 rows to 16, then to 8; what meets twice cancels
  const top = 300 + 112 * f[0] + 56 * f[1], rows = [...Array(32)].map(() => new Uint8Array(64)); for (const b of setA) { const [c, r] = cell(b); rows[r][c] = 1; }
  const half = (src, n) => [...Array(n)].map((_, r) => src[r].map((v, c) => v ^ src[2 * n - 1 - r][c])), r16 = half(rows, 16), r8 = half(r16, 8);
  const sheet = (src, y, h, col) => { if (h < .3) return; rect(X - 6, y, 64 * S + 12, src.length * h, col, a); src.forEach((row, r) => row.forEach((v, c) => { if (v) rect(X + c * S + 1, y + r * h + h * .07, S - 2, h * .86, BONE, a); })); };
  const fold = (src, n, k, y) => { const ang = k * Math.PI, h = Math.cos(ang) * S; sheet(src.slice(0, n), y, S, '#2A1712'); const lower = src.slice(n);
    if (h > 0) sheet(lower, y + n * S, h, mixc('#2A1712', '#4A2A20', Math.sin(ang))); else sheet(lower.slice().reverse(), y + n * S + n * h, -h, mixc('#2A1712', '#4A2A20', Math.sin(ang))); };
  if (f[0] < 1) fold(rows, 16, f[0], top); else if (f[1] < 1) fold(r16, 8, f[1], top); else sheet(r8, top, S, '#2A1712');
  put(f[1] >= 1 ? '512 bits' : f[0] >= 1 ? '1,024 bits' : '2,048 bits', 1450, 560, 48, SKY, { a });
}
// growth follows the engine's own rule on real shared-bit counts
const P = D.patch, PN = P.length, wave = (() => {
  const w = P.map(r => r.map(() => -1)); let q = [[18, 18]], n = 0; w[18][18] = 0;
  while (q.length) { const nx = []; n++; for (const [i, j] of q) if (P[i][j] >= 100) for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1]]) { const y = i + a, x = j + b; if (P[y]?.[x] !== undefined && w[y][x] < 0) { w[y][x] = n; nx.push([y, x]); } } q = nx; } return w;
})();
function s5b(t) {   // 61-66
  const S = 40, V = 18, o = 14, X = 1080, Y = 170, a = seg(t, 61, 61.4) * (1 - seg(t, 65.7, 66)), step = (t - 61.9) / .3;
  say(t, 61.2, 65.6, ['Then follow it', 'through time.'], 120, 260, 84);
  say(t, 62.2, 65.6, ['If two moments match, the next', 'three seconds probably do too.', 'One hit grows into the whole event.'], 120, 500, 48, BONE, { lh: 1.35 });
  for (let i = 0; i < V; i++) for (let j = 0; j < V; j++) {
    const v = P[i + o][j + o], w = wave[i + o][j + o], seen = w >= 0 && step >= w, x = X + j * S, y = Y + i * S, pop = clamp(step - w);
    rect(x + 1, y + 1, S - 2, S - 2, '#21130F', a); if (!seen) continue;
    const hit = v >= 116; rect(x + 1, y + 1, S - 2, S - 2, hit ? SKY : '#6B3A26', a * pop); put(String(v), x + S / 2, y + 26, 17, hit ? INK : BONE, { align: 'center', a: a * pop });
  }
  put('shared bits, 116 or more is a match', X, Y + V * S + 46, 32, BONE, { a: a * .8 });
}
// ============================================================ 6. true scale, 66-76
function s6(t) {
  const X = 960, Y = 100, Q = 880, r1 = Math.sqrt(9483260 / 32999850000), r2 = Math.sqrt(54389 / 9483260), r3 = Math.sqrt(3134 / 54389);
  const z = Math.pow(1 / r1, IO(t, 69.6, 70.8)) * Math.pow(1 / r2, IO(t, 72.3, 73.3)), ax = .62, ay = .4;   // anchors keep the inner square in place
  const cx = X + Q * ax, cy = Y + Q * ay, sq = (side, c, k = 1) => { // concentric about the anchor, side is relative to the whole
    const s = side * Q * z, dx = lerp(ax, .5, clamp(Math.log(z * side) / Math.log(1 / 1) || (z * side >= 1 ? 1 : 0))); return [s, dx, c, k]; };
  // place: the square now filling the frame sits at (X,Y,Q); an inner one is centred at the anchor of its parent
  const boxes = [[1, RUST], [r1, EMBER], [r1 * r2, BONE], [r1 * r2 * r3, SKY]]; let px = X, py = Y, p1 = IO(t, 69.6, 70.8), p2 = IO(t, 72.3, 73.3);
  const inner = (x, y, s, f) => [x + s * ax - s * f * .5, y + s * ay - s * f * .5, s * f], frame = (o, k, box) => [lerp(box[0], X, k), lerp(box[1], Y, k), Math.exp(lerp(Math.log(box[2]), Math.log(Q), k))];
  g.save(); g.beginPath(); g.rect(X, Y, Q, Q); g.clip();
  const a0 = seg(t, 66.2, 66.7); rect(X, Y + Q * (1 - out(a0)), Q, Q, RUST);
  if (t > 68) {
    let b1 = frame(0, p1, inner(X, Y, Q, r1)); const show = E(t, 68, 68.3); let b2 = inner(...b1, r2);
    if (p2 > 0) { b2 = frame(0, p2, b2); b1 = [X, Y, Q]; }
    rect(...b1.slice(0, 2), b1[2], b1[2], EMBER, show); if (t > 71) rect(b2[0], b2[1], b2[2], b2[2], BONE, seg(t, 71.1, 71.4));
    if (t > 73.4) { const b3 = inner(...b2, r3); rect(b3[0], b3[1], b3[2], b3[2], SKY, seg(t, 73.6, 73.9)); }
  }
  g.restore();
  if (t > 68 && t < 69.8) { const a = seg(t, 68.2, 68.5) * (1 - seg(t, 69.5, 69.7)); g.strokeStyle = BONE; g.globalAlpha = a; g.lineWidth = 4; g.beginPath(); g.arc(cx, cy, 30 + 60 * (1 - E(t, 68.1, 68.8)), 0, 7); g.stroke(); g.globalAlpha = 1; }
  const L = (a, b, n, lines, c) => { if (t < a || t > b + .3) return; g.save(); const k = E(t, a, a + .5); put(n, 108, n.length > 4 ? 510 : 540, n.length > 4 ? 270 : 340, c, { f: 'FX', a: k * (1 - seg(t, b, b + .25)) }); g.restore(); say(t, a + .15, b, lines, 120, 640, 60, BONE, { lh: 1.3 }); };
  L(66.4, 68, '45', ['billion possible pairs', 'in ten days of Mars'], BONE); L(68.1, 70.6, '9.5', ['million ever meet.', 'That dot is drawn to scale.'], EMBER);
  L(70.9, 73.1, '54', ['thousand pass the fold'], BONE); L(73.4, 75.7, '3,134', ['real matches'], SKY);
  say(t, 66.2, 75.7, 'Why it is so fast', 120, 190, 84);
  say(t, 74.2, 75.7, ['99.98% of pairs', 'are never touched.'], 120, 850, 72);
}
// ============================================================ 7. race in real time, 76-86; the slow bar keeps running
const GO = 76.8, SLOW = 16.4;
function bar(t, y, h, a = 1) { const k = clamp((t - GO) / SLOW), d = clamp(t - GO, 0, SLOW); rect(120, y, 1680, h, RUSTD, a); rect(120, y, 1680 * k, h, BONE, a); return d; }
function s7(t) {
  const o = 1 - seg(t, 85.6, 86), dock = IO(t, 85.2, 86);
  say(t, 76, 85.4, 'Same laptop. Same 45 billion pairs.', 120, 190, 84);
  const y1 = 300, y2 = 520; put('fastscan', 120, y1 + 40, 48, SKY, { a: seg(t, 76.1, 76.4) * o }); rect(120, y1 + 66, 1680, 56, RUSTD, seg(t, 76.1, 76.4) * o);
  if (t >= GO) { rect(120, y1 + 66, 1680, 56, SKY, o); put('0.013 s', 1800, y1 + 40, 64, SKY, { f: 'FX', align: 'right', a: o }); const fl = 1 - seg(t, GO, GO + .5); if (fl > 0) rect(0, 0, W, H, SKY, fl * .35); }
  put('Brute force', 120, y2 + 40, 48, BONE, { a: seg(t, 76.1, 76.4) * o });
  const d = clamp(t - GO, 0, SLOW); put(d.toFixed(1) + ' s', 1800, y2 + 40, 64, BONE, { f: 'FX', align: 'right', a: seg(t, 76.1, 76.4) * o });
  if (t < 86) bar(t, lerp(y2 + 66, 1052, dock), lerp(56, 28, dock), seg(t, 76.1, 76.4));
  say(t, 77.6, 80.2, ['The search was over within', 'a single frame of this video.'], 120, 800, 84);
  if (t > 80.4) { put('1,200×', 112, 930, 270, SKY, { f: 'FX', a: E(t, 80.4, 80.8) * o }); }
  say(t, 80.7, 85.4, ['faster on the same 18 cores.', 'It found 97% of the matches,', 'and nothing it found was wrong.'], 1010, 790, 52, BONE, { lh: 1.4 });
}
// ============================================================ 8. Mars, 86-98
function s8(t) {
  const X = 900, w = 900, top = 120, rh = 41, gap = 86, o = 1 - seg(t, 97.5, 98);
  D.raster.forEach((v, i) => {
    const late = i >= 8, t0 = late ? 92.4 + (i - 8) * .14 : 89.4 + i * .14, k = E(t, t0, t0 + .8); if (t < t0) return; const y = top + 26 + i * rh + (late ? gap : 0);
    put('day ' + Math.floor(D.sols[i]), X - 24, y + 9, 26, late ? SKY : BONE, { align: 'right', a: k * o * .85 }); g.globalAlpha = o; trace(v.slice(60, 300), X, y, w, 30, seg(t, t0, t0 + .7), late ? SKY : BONE, 3); g.globalAlpha = 1;
  });
  if (t > 90.9) { const y = top + 26 + 8 * rh + 28; put('613 days of silence', X, y + 9, 46, BONE, { a: seg(t, 90.9, 91.3) * o }); }
  say(t, 86.1, 89, ['Now the whole mission.'], 120, 190, 84);
  if (t < 89.4) { const a = seg(t, 86.4, 86.8) * (1 - seg(t, 89, 89.3)); put('29 seconds', 108, 560, 330, SKY, { f: 'FX', a }); put('for all 281 trillion pairs from four years of recordings', 120, 660, 56, BONE, { a }); }
  say(t, 89.3, 97.4, ['65 patterns', 'that repeat.'], 120, 190, 84);
  say(t, 90, 97.4, ['One of them cracks near', 'sunset as the ground cools,'], 120, 420, 44, BONE, { lh: 1.35 }); say(t, 91, 97.4, ['goes quiet through the', 'dusty season,'], 120, 560, 44, BONE, { lh: 1.35 });
  say(t, 92.6, 97.4, ['and returns a Martian year', 'later with the same voice.'], 120, 700, 44, SKY, { lh: 1.35 });
  put('Preprint result, not yet peer reviewed', 120, 860, 26, BONE, { a: seg(t, 90, 90.5) * o * .8 });
  const done = t > GO + SLOW, a = 1 - seg(t, 95.2, 95.6), d = bar(t, 1052, 28, a); put(done ? 'Brute force: done with its ten days' : 'Brute force is still on its ten days', 120, 1032, 30, BONE, { a: a * seg(t, 86, 86.4) }); put(d.toFixed(1) + ' s', 1800, 1032, 40, BONE, { f: 'FX', align: 'right', a: a * seg(t, 86, 86.4) });
}
// ============================================================ 9. try it, 98-115
const nz = (() => { const r = rng(5), v = [...Array(2400)].map(() => r() * 2 - 1); return i => v[((Math.floor(i) % 2400) + 2400) % 2400]; })();
const smooth = x => { const i = Math.floor(x), f = x - i; return lerp(nz(i), nz(i + 1), f * f * (3 - 2 * f)); };
const gl = {   // each strip: [where the motif repeats], value at x in 0..1
  moon: { at: [.08, .55], w: .34, f: (x, m) => smooth(x * 260) * .1 + (m >= 0 ? smooth(m * 90 + 7) * Math.min(1, m * 9) * Math.exp(-m * 2.6) : 0) },
  heart: { at: [.225, .685], w: .13, f: (x, m) => { const b = (x * 13) % 1, n = Math.exp(-(((b - .5) / .03) ** 2)) - .22 * Math.exp(-(((b - .58) / .03) ** 2)) + .16 * Math.exp(-(((b - .78) / .07) ** 2)); return m >= 0 ? 1.0 * Math.exp(-(((m - .4) / .12) ** 2)) - .75 * Math.exp(-(((m - .66) / .13) ** 2)) : n * .75 + smooth(x * 200) * .03; } },
  ligo: { at: [.2, .7], w: .12, f: (x, m) => smooth(x * 420 + 90) * .16 + (m >= 0 ? Math.sin(m * m * 60) * Math.exp(-(((m - .6) / .22) ** 2)) : 0) },
  volcano: { at: [.06, .245, .43, .615, .8], w: .12, f: (x, m) => smooth(x * 380 + 40) * .08 + (m >= 0 ? Math.sin(m * 42) * Math.exp(-m * 5) * Math.min(1, m * 12) : 0) },
};
function strip(t, x, y, w, h, kind, t0) {
  const q = seg(t, t0, t0 + 1.1), hot = E(t, t0 + 1.3, t0 + 1.8), G = gl[kind];
  if (G) {
    G.at.forEach(a => rect(x + a * w, y, G.w * w, h, '#24404C', hot * .75));
    for (let pass = 0; pass < 2; pass++) { g.strokeStyle = pass ? SKY : BONE; g.globalAlpha = pass ? hot : 1; g.lineWidth = 3; g.lineJoin = 'round'; g.beginPath(); let pen = false;
      for (let i = 0; i <= 620 * q; i++) { const u = i / 620, a = G.at.find(a => u >= a && u <= a + G.w), m = a === undefined ? -1 : (u - a) / G.w; if (pass && m < 0) { pen = false; continue; } const py = y + h / 2 - G.f(u, m) * h * .44; pen ? g.lineTo(x + u * w, py) : g.moveTo(x + u * w, py); pen = true; } g.stroke(); } g.globalAlpha = 1;
  } else if (kind === 'bird') {
    [[.05, 0], [.2, 1], [.33, 2], [.5, 0], [.66, 3], [.82, 0]].forEach(([a, s]) => { const c = s ? BONE : mixc(BONE, SKY, hot); if (!s) rect(x + a * w - 8, y, .13 * w + 8, h, '#24404C', hot * .75);
      if (q < a) return; g.strokeStyle = c; g.lineWidth = 6; g.lineCap = 'round'; g.beginPath(); for (let i = 0; i <= 40; i++) { const u = i / 40, v = [Math.sin(u * 9) * .3 * (1 - u) + u * .5 - .25, .3 - u * .6, Math.sin(u * 3.1) * .5 - .25, u * u * .7 - .3][s]; g.lineTo(x + (a + u * [.11, .07, .1, .09][s]) * w, y + h / 2 - v * h * .8); } g.stroke(); g.lineCap = 'butt'; });
  } else { // genome
    const seqR = rng(21), bases = [...Array(32)].map(() => 'ACGT'[Math.floor(seqR() * 4)]), motif = 'GATTACA'; [4, 21].forEach(a => [...motif].forEach((c, i) => bases[a + i] = c));
    [4, 21].forEach(a => rect(x + a * w / 32 - 3, y + h / 2 - 34, 7 * w / 32 + 2, 62, '#24404C', hot * .75));
    bases.forEach((c, i) => { if (i / 32 > q) return; const m = (i >= 4 && i < 11) || (i >= 21 && i < 28); put(c, x + (i + .5) * w / 32, y + h / 2 + 14, 32, m ? mixc(BONE, SKY, hot) : BONE, { align: 'center', f: m ? 'FB' : 'FM' }); });
  }
}
function s9(t) {
  say(t, 98.2, 100.8, 'If it repeats,', 120, 500, 190, BONE); say(t, 98.8, 100.8, 'you can find it.', 120, 720, 190, SKY);
  if (t > 101) {
    say(t, 101.1, 106.1, 'It already works on', 120, 190, 84);
    [['0.24 s', 'Source code', 'near-copies in all of Git, 820,647 lines'], ['0.6 s', 'Text', 'near-duplicates in a million documents'], ['0.2 s', 'Whale song', 'repeated calls in a full day of ocean sound'], ['16 s', 'Molecules', 'look-alikes among 2.9 million compounds']].forEach(([n, a, b], i) => {
      const t0 = 101.5 + i * .5, y = 370 + i * 165, k = E(t, t0, t0 + .6), q = 1 - seg(t, 106, 106.3); if (t < t0) return;
      rect(120, y + 48, 1680 * k, 2, DIM, q); put(n, 120, y + 20, 130, SKY, { f: 'FX', a: k * q }); put(a, 600, y + 12, 64, BONE, { a: k * q }); put(b, 1000, y + 10, 40, BONE, { a: k * q * .82 });
    });
    put('Project benchmarks on an Apple M5 Max', 120, 1040, 26, BONE, { a: seg(t, 103.6, 104) * (1 - seg(t, 106, 106.3)) * .7 });
  }
  if (t > 106.2) {
    say(t, 106.4, 114.6, 'Try it next on', 120, 170, 84); const o = 1 - seg(t, 114.6, 115); g.save();
    [['moon', 'Moonquakes', 'in the Apollo recordings'], ['heart', 'Heartbeats', 'rare beats in day-long ECGs'], ['ligo', 'Gravitational waves', 'recurring detector glitches'], ['volcano', 'Volcanoes', 'drumbeat quakes'], ['bird', 'Birdsong', 'phrases that birds share'], ['dna', 'Genomes', 'repeated stretches']].forEach(([k, a, b], i) => {
      const x = i % 2 ? 1000 : 120, y = 250 + Math.floor(i / 2) * 270, t0 = 107 + i * .55, w = 800; if (t < t0) return; const al = seg(t, t0, t0 + .3) * o;
      if (o < 1) return; const wd = put(a, x, y + 36, 46, BONE, { a: al }); put(b, x + wd + 20, y + 36, 34, BONE, { a: al * .75 }); strip(t, x, y + 60, w, 150, k, t0 + .1);
    }); g.restore();
  }
}
// ============================================================ 10. end, 115-120
function s10(t) {
  g.save(); g.beginPath(); g.rect(0, 0, W, 640); g.clip(); put('fastscan', 104, 560 + (1 - E(t, 115.3, 116.1)) * 460, 430, INK, { f: 'FX' }); g.restore();
  say(t, 116, 125, 'Don’t compare everything.', 120, 730, 76, INK); say(t, 116.5, 125, 'Let the matches meet.', 120, 825, 76, INK);
  put('github.com/crimeacs/fastscan', 120, 960, 46, INK, { a: seg(t, 117, 117.5) });
  trace(WA, 1130, 420 + 330, 670, 80, IO(t, 116, 117.6), INK, 4);
}
// ---------- grounds: the colour of each act, and how it arrives
function wipe(t, a, d, c, x = 960, y = 540) { const k = io(seg(t, a, a + d)); if (!k) return; g.fillStyle = c; g.beginPath(); g.arc(x, y, k * 2250, 0, 7); g.fill(); }
function ground(t) {
  rect(0, 0, W, H, t < 19 ? RUST : t < 76.4 ? INK : t < 98.5 ? RUST : INK);
}
function render(t) {
  g.setTransform(cv.width / W, 0, 0, cv.height / H, 0, 0); ground(t);
  if (t < 9.05) s1(t); else if (t < 18.0) s2(t);
  if (t >= 17.4 && t < 19) { if (t >= 18) s2(17.99); wipe(t, 17.4, .8, INK, 1020 + .24 * 780, 150 + .7 * 780); }
  if (t >= 18.0 && t < 29) s3(t); if (t >= 29 && t < 34) { s3b(t); if (t > 33.6) rect(0, 0, W, H, INK, seg(t, 33.6, 34)); }
  if (t >= 34 && t < 47) s4(t); if (t >= 47 && t < 56) s4b(t); if (t >= 56 && t < 61) s5(t); if (t >= 61 && t < 66) s5b(t); if (t >= 66 && t < 76.4) s6(t);
  if (t >= 75.8 && t < 76.4) wipe(t, 75.8, .6, RUST, 960 + 880 * .62, 100 + 880 * .4);
  if (t >= 76 && t < 86) s7(t); if (t >= 86 && t < 98) s8(t); if (t >= 97.6 && t < 98.5) wipe(t, 97.6, .8, INK, 0, 1080);
  if (t >= 98 && t < 115.8) s9(t); if (t >= 114.8) { wipe(t, 114.8, 1, SKY, 1560, 1080); if (t > 115.2) s10(t); }
  if (t > 119.2) rect(0, 0, W, H, INK, seg(t, 119.2, 119.95)); if (t < .4) rect(0, 0, W, H, INK, 1 - seg(t, 0, .4));
}
window.render = render; window.LEN = LEN;
window.ready = Promise.all(['FX', 'FM', 'FB'].map(f => document.fonts.load(`40px ${f}`))).then(r => { render(0); return r.every(x => x.length); });
if (location.hash === '#play') window.ready.then(() => { const a = new Audio('score.wav'), s = performance.now(); a.play().catch(() => { }); (function f() { render(Math.min(LEN, a.currentTime || (performance.now() - s) / 1000)); requestAnimationFrame(f); })(); });
