// fastscan: what it found. render(t) draws the frame at t seconds and depends on nothing else.
// Every number, title, abstract and subject heading on screen is real; see README.md for each source.
const D = window.DATA, F = window.FACTS, cv = document.getElementById('c'), g = cv.getContext('2d');
const RUST = '#A93512', RUSTD = '#8A2809', INK = '#170E0C', BONE = '#FCEFE0', SKY = '#8FDBFA', DIM = '#4A2A20', EMBER = '#E2602F', WRONG = '#F2B134';
const LEN = 120, W = 1920, H = 1080;
// ---------- time and motion
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), lerp = (a, b, k) => a + (b - a) * k;
const seg = (t, a, b) => clamp((t - a) / (b - a));
const out = k => 1 - Math.pow(1 - k, 4), io = k => k < .5 ? 8 * k ** 4 : 1 - Math.pow(-2 * k + 2, 4) / 2, inn = k => k ** 3;
const E = (t, a, b) => out(seg(t, a, b)), IO = (t, a, b) => io(seg(t, a, b));
const rng = s => () => (s = Math.imul(s ^ s >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0, ((s ^ s >>> 13) >>> 0) / 4294967296);
const mixc = (a, b, k) => { const p = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)), [x, y] = [p(a), p(b)]; return `rgb(${x.map((v, i) => Math.round(lerp(v, y[i], k))).join()})`; };
const rect = (x, y, w, h, c, a = 1) => { if (a <= 0) return; g.globalAlpha = a; g.fillStyle = c; g.fillRect(x, y, w, h); g.globalAlpha = 1; };
const num = n => Math.round(n).toLocaleString('en-US');
// ---------- type
function put(s, x, y, size, c = BONE, o = {}) {
  g.globalAlpha = o.a === undefined ? 1 : o.a; g.fillStyle = c;
  g.font = `${size}px ${o.f || 'FM'}`; g.textAlign = o.align || 'left';
  const w = g.measureText(s).width;
  if (o.clip !== undefined) { g.save(); g.beginPath(); g.rect(x - 4, y - size, w * o.clip + 8, size * 1.5); g.clip(); }
  g.fillText(s, x, y); if (o.clip !== undefined) g.restore();
  g.globalAlpha = 1; g.textAlign = 'left'; return w;
}
const width = (s, size, f = 'FM') => { g.font = `${size}px ${f}`; return g.measureText(s).width; };
// Lays `s` out in lines no wider than `w`, and returns them.
function wrap(s, size, w, f = 'FM') {
  g.font = `${size}px ${f}`; const words = s.split(' '), lines = []; let line = '';
  for (const word of words) {
    const next = line ? line + ' ' + word : word;
    if (g.measureText(next).width > w && line) { lines.push(line); line = word; } else line = next;
  }
  if (line) lines.push(line); return lines;
}
// Types `s` out over a..b, wrapped to `w`.
function type(t, a, b, s, x, y, size, c, w, lead = 1.35, o = {}) {
  const lines = wrap(s, size, w, o.f), total = lines.join(' ').length, upto = seg(t, a, b) * total;
  let done = 0;
  lines.forEach((line, i) => {
    const take = clamp((upto - done) / line.length);
    if (take > 0) put(line, x, y + i * size * lead, size, c, { ...o, clip: take, a: o.a });
    done += line.length + 1;
  });
  return lines.length;
}
function say(t, a, b, s, x, y, size, c = BONE, o = {}) {
  const k = seg(t, a, a + .5), al = (o.a === undefined ? 1 : o.a) * k * (o.until ? 1 - seg(t, o.until, o.until + .4) : 1);
  if (al <= 0) return; put(s, x, y + (1 - out(k)) * 26, size, c, { ...o, a: al });
}
// A line that draws itself on.
function rule(t, a, b, x, y, w, c, h = 3, al = 1) { const k = E(t, a, b); if (k > 0) rect(x, y, w * k, h, c, al); }
// ---------- act grounds
function ground(t) { rect(0, 0, W, H, t < 10.2 ? INK : t < 40 ? RUST : t < 104.2 ? INK : RUST); }
function wipe(t, a, d, c, x = 960, y = 540) { const k = io(seg(t, a, a + d)); if (!k) return; g.fillStyle = c; g.beginPath(); g.arc(x, y, k * 2250, 0, 7); g.fill(); }

// ============================================================ 1. the wrong abstract, 0-10.2
// PMID 38736131: the title is a diabetes review, the abstract is about a skin emergency.
const P0 = F.pairs[0];
function s1(t) {
  const al = 1 - seg(t, 9.6, 10.1);
  say(t, .8, 1.3, P0.journal + ', ' + P0.year, 150, 180, 34, EMBER, { a: al * .9 });
  // the title
  const tl = wrap(P0.vt.replace(/\.$/, ''), 92, 1620, 'FB');
  tl.forEach((line, i) => say(t, 1.2 + i * .25, 2, line, 150, 300 + i * 106, 92, BONE, { f: 'FB', a: al }));
  rule(t, 2.6, 3.4, 150, 370 + (tl.length - 1) * 106, 1620, DIM, 3, al);
  // its abstract, typing out
  g.globalAlpha = al;
  type(t, 3.2, 8.2, P0.abs.slice(0, 300) + '…', 150, 470 + (tl.length - 1) * 106, 48, BONE, 1620, 1.45, { a: al });
  g.globalAlpha = 1;
  if (t > 8.3) {
    const k = seg(t, 8.3, 8.8);
    rect(150, 900, 1620 * out(k), 4, WRONG, al);
    say(t, 8.5, 9, 'This is another paper’s abstract.', 150, 985, 62, WRONG, { f: 'FB', a: al });
  }
}

// ============================================================ 2. there are 507 of them, 10.2-23
// Cards for three of the 507. Each shows a title and the abstract that does not belong to it.
function cardPair(t, a, p, x, y, w, al) {
  const k = E(t, a, a + .7); if (k <= 0) return;
  const al2 = al * k, yy = y + (1 - k) * 40, h = 404;
  rect(x, yy, w, h, INK, al2 * .22);
  rect(x, yy, 6, h, WRONG, al2);
  wrap(p.vt.replace(/\.$/, ''), 38, w - 70, 'FB').slice(0, 3)
    .forEach((line, i) => put(line, x + 34, yy + 58 + i * 46, 38, BONE, { f: 'FB', a: al2 }));
  wrap('“' + p.abs.slice(0, 96) + '…”', 32, w - 70).slice(0, 3)
    .forEach((line, i) => put(line, x + 34, yy + 218 + i * 42, 32, WRONG, { a: al2 * .95 }));
  rect(x + 34, yy + h - 78, w - 68, 2, DIM, al2 * .8);
  put('PMID ' + p.v, x + 34, yy + h - 34, 26, EMBER, { a: al2 * .9 });
  put('shows the abstract of ' + p.o, x + 34, yy + h - 2, 26, WRONG, { a: al2 * .9 });
}
function s2(t) {
  const al = 1 - seg(t, 22.4, 23);
  say(t, 10.35, 10.95, 'It is not one paper.', 150, 190, 86, BONE, { f: 'FB', a: al });
  // the count climbs
  if (t > 11.6) {
    const k = io(seg(t, 11.6, 13.4)), n = Math.round(lerp(1, F.census.victims, k));
    put(num(n), 150, 400, 240, BONE, { f: 'FX', a: al });
    const w = width(num(F.census.victims), 240, 'FX');
    say(t, 13.2, 13.8, 'papers in PubMed carry', 165 + w, 330, 54, BONE, { a: al });
    say(t, 13.4, 14, 'another paper’s abstract.', 165 + w, 394, 54, BONE, { a: al });
  }
  const bx = 150, bw = 520;
  F.pairs.forEach((p, i) => cardPair(t, 15 + i * .9, p, bx + i * (bw + 50), 500, bw, al));
  say(t, 20.4, 21, num(F.census.exact) + ' of the ' + num(F.census.pairsFound) + ' pairs are identical to the character.', 150, 1010, 46, BONE, { a: al * .9 });
}

// ============================================================ 3. the index is wrong too, 23-40
// PMID 32674217's own subject headings, with the ones inherited from 32674214 marked.
const P1 = F.pairs[1], SHARED1 = new Set(P1.mesh.filter(m => P1.omesh.includes(m)));
function s3(t) {
  const al = 1 - seg(t, 39.4, 40);
  say(t, 23.12, 23.7, 'And a wrong abstract is not only words.', 150, 180, 72, BONE, { f: 'FB', a: al });
  say(t, 24.6, 25.2, P1.vt.replace(/\.$/, ''), 150, 290, 52, BONE, { a: al * .95 });
  say(t, 25.1, 25.7, 'PMID ' + P1.v + ' · indexed by hand', 150, 348, 34, EMBER, { a: al * .85 });
  // the headings, appearing one at a time
  const cols = 2, per = Math.ceil(P1.mesh.length / cols);
  P1.mesh.forEach((m, i) => {
    const at = 26.2 + i * .14, k = E(t, at, at + .5); if (k <= 0) return;
    const col = Math.floor(i / per), row = i % per;
    const x = 150 + col * 840, y = 440 + row * 58, bad = SHARED1.has(m);
    const mark = bad ? seg(t, 31.6, 32.4) : 0;
    put('\u00b7', x, y, 42, bad ? mixc(DIM, WRONG, mark) : DIM, { a: al * k });
    put(m, x + 32, y, 42, bad ? mixc(BONE, WRONG, mark) : BONE, { a: al * k });
  });
  rule(t, 32.2, 32.9, 150, 870, 1620, DIM, 2, al * .6);
  say(t, 32.6, 33.2, SHARED1.size + ' of its ' + P1.mesh.length + ' subject headings came with the abstract.', 150, 935, 50, WRONG, { f: 'FB', a: al });
  say(t, 35, 35.6, num(F.census.poisoned) + ' of the ' + num(F.census.victims) + ' papers are filed under the other paper\u2019s subject.', 150, 1005, 50, BONE, { f: 'FB', a: al });
}

// ============================================================ 4. how you find that, 40-52
// The only way to know is to compare every paper with every other one.
function s4(t) {
  const al = 1 - seg(t, 51.4, 52);
  say(t, 40.15, 40.75, 'To know, you have to compare', 150, 200, 76, BONE, { f: 'FB', a: al });
  say(t, 40.5, 41.1, 'every paper with every other one.', 150, 290, 76, BONE, { f: 'FB', a: al });
  const rows = [
    [42.4, num(F.census.papers), 'abstracted papers in PubMed'],
    [44.4, '421.36 trillion', 'pairs of them'],
    [46.4, '274 seconds', 'to compare all of them, out of core'],
  ];
  rows.forEach(([at, big, small], i) => {
    const k = E(t, at, at + .8); if (k <= 0) return;
    const y = 470 + i * 160;
    put(big, 150, y + (1 - k) * 30, 118, i === 2 ? SKY : BONE, { f: 'FX', a: al * k });
    put(small, 160 + width(big, 118, 'FX'), y + (1 - k) * 30, 46, BONE, { a: al * k * .8 });
  });
  if (t > 48.6) {
    rule(t, 48.6, 49.4, 150, 940, 1620, DIM, 3, al);
    say(t, 49, 49.6, 'On one computer. Nothing was indexed in advance.', 150, 1010, 44, BONE, { a: al * .85 });
  }
}

// ============================================================ 5. proteins, 52-78
function s5(t) {
  const al = 1 - seg(t, 77.4, 78);
  say(t, 52.15, 52.75, 'The same question, asked of proteins.', 150, 190, 76, BONE, { f: 'FB', a: al });
  const P = F.protein;
  say(t, 53.8, 54.4, num(P.sprot) + ' proteins that have a name, against ' + num(P.trembl) + ' that do not.', 150, 280, 44, BONE, { a: al * .85 });
  say(t, 54.3, 54.9, '76.29 trillion pairs, 21 minutes.', 150, 336, 44, SKY, { a: al * .85 });
  // the rescue
  if (t > 55.6) {
    const k = E(t, 55.6, 56.4), y = 470;
    rect(150, y - 60 + (1 - k) * 30, 1620, 4, DIM, al * k);
    put(num(P.rescued), 150, y + 84 + (1 - k) * 30, 150, BONE, { f: 'FX', a: al * k });
    put('proteins that nobody had named', 165 + width(num(P.rescued), 150, 'FX'), y + 30 + (1 - k) * 30, 46, BONE, { a: al * k * .85 });
    put('turn out to match one that is named.', 165 + width(num(P.rescued), 150, 'FX'), y + 86 + (1 - k) * 30, 46, BONE, { a: al * k * .85 });
    put(num(P.exact) + ' of them in every amino acid.', 165 + width(num(P.rescued), 150, 'FX'), y + 142 + (1 - k) * 30, 46, SKY, { a: al * k * .85 });
  }
  // one of them, named
  const R = F.rescue;
  if (t > 58.4) {
    const k = E(t, 58.4, 59.2), y = 760;
    rect(150, y - 44, 1620, 230, INK, al * k * .25);
    put(R.acc, 190, y + 10, 46, EMBER, { f: 'FB', a: al * k });
    put(R.org + ', ' + R.len + ' amino acids', 190 + width(R.acc, 46, 'FB') + 24, y + 10, 36, BONE, { a: al * k * .8 });
    put('was called', 190, y + 78, 36, BONE, { a: al * k * .7 });
    put('“a domain of unknown function”', 190 + width('was called', 36) + 16, y + 78, 36, WRONG, { a: al * k });
    const kk = E(t, 60.4, 61.2);
    if (kk > 0) {
      put('is, to the amino acid,', 190, y + 146, 36, BONE, { a: al * kk * .7 });
      put(R.name, 190 + width('is, to the amino acid,', 36) + 16, y + 146, 36, SKY, { f: 'FB', a: al * kk });
    }
  }
  // contamination
  if (t > 63.4) {
    const al2 = al * E(t, 63.4, 64.2);
    rect(0, 0, W, H, INK, al2);
    say(t, 64, 64.6, 'And some matches should not exist at all.', 150, 190, 72, BONE, { f: 'FB', a: al2 });
    F.contam.forEach((c, i) => {
      const at = 65.4 + i * 1.5, k = E(t, at, at + .7); if (k <= 0) return;
      const y = 330 + i * 186, dy = (1 - k) * 24;
      rect(150, y - 52 + dy, 1620, 150, RUST, al2 * k * .17);
      put(c.org, 190, y + dy, 44, BONE, { f: 'FB', a: al2 * k });
      put(c.len + ' aa \u00b7 ' + c.acc, 190, y + 46 + dy, 30, EMBER, { a: al2 * k * .8 });
      put('\u2192', 912, y + 20 + dy, 44, BONE, { a: al2 * k * .5 });
      wrap(c.name, 40, 700).slice(0, 2).forEach((line, j) =>
        put(line, 1010, y - 4 + j * 44 + dy, 40, WRONG, { a: al2 * k }));
      put('of ' + c.toOrg, 1010, y + 68 + dy, 30, WRONG, { a: al2 * k * .8 });
    });
    if (t > 70.6) {
      say(t, 70.8, 71.4, num(F.protein.contaminants) + ' records whose nearest relative is in another kingdom of life.', 150, 900, 50, BONE, { f: 'FB', a: al2 });
      say(t, 71.4, 72, 'That is what a contaminated genome assembly looks like.', 150, 962, 46, BONE, { a: al2 * .8 });
      say(t, 73.6, 74.2, 'A bacterium does not have a chloroplast.', 150, 1030, 44, SKY, { a: al2 * .85 });
    }
  }
}

// ============================================================ 6. Mars and code, 78-92
const WA = D.raster[4];
function trace(v, x, y, w, amp, k, c, lw = 4, from = 0) {
  if (k <= 0) return; g.strokeStyle = c; g.lineWidth = lw; g.lineJoin = 'round'; g.beginPath();
  const n = Math.floor(v.length * k);
  for (let i = 0; i < n; i++) { const px = x + w * (from + (1 - from) * i / (v.length - 1)), py = y - v[i] * amp; i ? g.lineTo(px, py) : g.moveTo(px, py); }
  g.stroke(); g.lineWidth = 1;
}
function s6(t) {
  const al = 1 - seg(t, 91.4, 92);
  say(t, 78.15, 78.75, 'Ground motion on Mars.', 150, 190, 76, BONE, { f: 'FB', a: al });
  say(t, 79, 79.6, 'The whole InSight mission, 2019 to 2022, in one pass.', 150, 266, 44, BONE, { a: al * .8 });
  trace(WA, 150, 470, 1620, 150, IO(t, 79.8, 83.4), SKY, 4);
  const rows = [[81.4, '39.6 million', 'windows of the recording'], [83, '281 trillion', 'pairs'], [84.6, '29 seconds', '']];
  rows.forEach(([at, big, small], i) => {
    const k = E(t, at, at + .7); if (k <= 0) return;
    const x = 150 + i * 560;
    put(big, x, 660 + (1 - k) * 24, 92, i === 2 ? SKY : BONE, { f: 'FX', a: al * k });
    if (small) put(small, x, 712, 34, BONE, { a: al * k * .75 });
  });
  if (t > 86.4) {
    say(t, 86.6, 87.2, 'It found families of repeats: one of 65 patterns,', 150, 850, 52, BONE, { f: 'FB', a: al });
    say(t, 87, 87.6, 'separated by 613 days of silence.', 150, 912, 52, BONE, { f: 'FB', a: al });
  }
  if (t > 88.8) {
    say(t, 89, 89.6, 'In source code, where a block has a near-copy, a difference between', 150, 1000, 42, BONE, { a: al * .85 });
    say(t, 89.3, 89.9, 'them is often a fix one of them never got. Eight patches went upstream.', 150, 1048, 42, BONE, { a: al * .85 });
  }
}

// ============================================================ 7. why it can be that fast, 92-104.2
// The fingerprint, and the funnel, from the first film's measured run.
const setA = new Set(D.A.bits), setB = new Set(D.B.bits), both = new Set([...setA].filter(b => setB.has(b)));
const cell = b => b < 1024 ? [b % 32, b >> 5] : [32 + b % 32, (b - 1024) >> 5];
function grid(set, x, y, s, c, k, al = 1, mark = 0) {
  for (let b = 0; b < 2048; b++) {
    if (!set.has(b)) continue;
    const [cx, cy] = cell(b); if (cx / 64 > k) continue;
    const shared = both.has(b);
    rect(x + cx * s, y + cy * s, s - 1, s - 1, shared ? mixc(c, SKY, mark) : c, al * (shared ? 1 : 1 - mark * .55));
  }
}
function s7(t) {
  const al = 1 - seg(t, 103.6, 104.2);
  say(t, 92.15, 92.75, 'None of this compared everything with everything.', 150, 180, 60, BONE, { f: 'FB', a: al });
  say(t, 93.2, 93.8, 'Each item becomes 2,048 bits. Similar items share bits.', 150, 252, 42, BONE, { a: al * .8 });
  // the two fingerprints, and what they share
  const gal = al * (1 - seg(t, 96.9, 97.5));
  if (t > 93.9 && gal > 0) {
    const s = 9, k = seg(t, 94, 95.6), x = 150;
    const mk = seg(t, 95.2, 95.9);
    grid(setA, x, 330, s, BONE, k, gal * .9, mk);
    put('a crack in 2019', x, 310, 30, EMBER, { a: gal * .8 });
    grid(setB, x, 330 + 32 * s + 70, s, BONE, k, gal * .9, mk);
    put('the same crack in 2021', x, 330 + 32 * s + 50, 30, EMBER, { a: gal * .8 });
    const rx = x + 64 * s + 90;
    put(D.shared, rx, 470, 150, SKY, { f: 'FX', a: gal * seg(t, 95.4, 96) });
    put('bits in common', rx + width(String(D.shared), 150, 'FX') + 24, 470, 44, BONE, { a: gal * seg(t, 95.5, 96.1) * .85 });
    put('a random moment shares ' + D.sharedS, rx, 560, 40, EMBER, { a: gal * seg(t, 96.1, 96.7) * .9 });
  }
  // the funnel, from the instrumented run
  if (t > 97.4) {
    const steps = [['45 billion', 'pairs exist'], ['9.5 million', 'share enough bits to be worth a look'],
                   ['54 thousand', 'survive the 512-bit fold'], ['3,134', 'are real matches']];
    steps.forEach(([big, small], i) => {
      const at = 97.5 + i * .55, kk = E(t, at, at + .55); if (kk <= 0) return;
      const y = 420 + i * 104, dy = (1 - kk) * 20;
      put(big, 640, y + dy, 72, i === 3 ? SKY : BONE, { f: 'FX', a: al * kk, align: 'right' });
      put(small, 680, y + dy, 42, BONE, { a: al * kk * .8 });
    });
  }
  if (t > 100.4) {
    say(t, 100.6, 101.2, '13.4 milliseconds, against 16.36 seconds to compare every pair.', 150, 920, 46, BONE, { f: 'FB', a: al });
    say(t, 101.4, 102, '1,200 times faster.', 150, 992, 56, SKY, { f: 'FB', a: al });
    say(t, 102.2, 102.8, 'It finds 97 of every 100 true pairs, and invents none.', 150, 1056, 46, BONE, { a: al * .9 });
  }
}
// ============================================================ 8. what happened next, 104.2-114.6
// PMID 40560638: the abstract was corrected; the subject headings were not.
const FX = F.fixed, STILL = FX.mesh.filter(m => FX.omesh.includes(m));
function s8(t) {
  const al = 1 - seg(t, 114, 114.6);
  say(t, 104.4, 105, 'One of the 507 was reported to its journal.', 150, 190, 68, INK, { f: 'FB', a: al });
  say(t, 105.6, 106.2, FX.vt.replace(/\.$/, ''), 150, 300, 48, INK, { a: al * .9 });
  say(t, 106, 106.6, 'PMID ' + FX.v, 150, 356, 32, INK, { a: al * .7 });
  if (t > 107) {
    const k = E(t, 107, 107.7);
    rect(150, 420, 760, 300, INK, al * k * .12);
    put('the abstract', 190, 480, 40, INK, { f: 'FB', a: al * k });
    put('corrected within half an hour', 190, 544, 38, INK, { a: al * k * .8 });
    const tick = E(t, 107.9, 108.5);
    if (tick > 0) { g.strokeStyle = INK; g.lineWidth = 9; g.globalAlpha = al; g.beginPath(); g.moveTo(190, 630); g.lineTo(190 + 40 * Math.min(1, tick * 2), 630 + 40 * Math.min(1, tick * 2)); if (tick > .5) { g.lineTo(190 + 40 + 86 * (tick - .5) * 2, 630 + 40 - 86 * (tick - .5) * 2); } g.stroke(); g.globalAlpha = 1; g.lineWidth = 1; }
  }
  if (t > 109.2) {
    const k = E(t, 109.2, 109.9);
    rect(1010, 420, 760, 300, INK, al * k * .12);
    put('the subject headings', 1050, 480, 40, INK, { f: 'FB', a: al * k });
    put(STILL.length + ' of them still come', 1050, 544, 38, INK, { a: al * k * .8 });
    put('from the other paper', 1050, 592, 38, INK, { a: al * k * .8 });
    const kk = E(t, 110.4, 111);
    if (kk > 0) put('including “Financial Stress”', 1050, 668, 38, BONE, { f: 'FB', a: al * kk });
  }
  if (t > 111.8) {
    rule(t, 111.8, 112.4, 150, 800, 1620, INK, 3, al * .5);
    say(t, 112.2, 112.8, 'Two systems. One of them was fixed.', 150, 890, 62, INK, { f: 'FB', a: al });
    say(t, 112.8, 113.4, 'Finding the other 506 took 274 seconds. Nobody had looked.', 150, 960, 48, INK, { a: al * .85 });
  }
}

// ============================================================ 9. end, 114.6-120
function s9(t) {
  g.save(); g.beginPath(); g.rect(0, 0, W, 620); g.clip();
  put('fastscan', 104, 540 + (1 - E(t, 114.9, 115.8)) * 460, 430, INK, { f: 'FX' });
  g.restore();
  say(t, 115.8, 116.5, 'Don’t compare everything.', 120, 720, 76, INK);
  say(t, 116.3, 117, 'Let the matches meet.', 120, 812, 76, INK);
  put('github.com/crimeacs/fastscan', 120, 950, 44, INK, { a: seg(t, 117.4, 118) });
  put('Every figure in this film, and where it comes from: video/discoveries/README.md', 120, 1010, 32, INK, { a: seg(t, 117.8, 118.4) * .75 });
  trace(WA, 1130, 690, 670, 78, IO(t, 116, 117.6), INK, 4);
}

function render(t) {
  g.setTransform(cv.width / W, 0, 0, cv.height / H, 0, 0); ground(t);
  if (t < 10.2) s1(t);
  if (t >= 9.8 && t < 10.4) wipe(t, 9.8, .6, RUST, 150, 985);
  if (t >= 10.2 && t < 23) s2(t);
  if (t >= 23 && t < 40) s3(t);
  if (t >= 39.4 && t < 40.2) wipe(t, 39.4, .8, INK, 1600, 1010);
  if (t >= 40 && t < 52) s4(t);
  if (t >= 52 && t < 78) s5(t);
  if (t >= 78 && t < 92) s6(t);
  if (t >= 92 && t < 104.2) s7(t);
  if (t >= 103.6 && t < 104.4) wipe(t, 103.6, .8, RUST, 960, 1056);
  if (t >= 104.2 && t < 114.6) s8(t);
  if (t >= 114.2) { wipe(t, 114.2, 1, SKY, 1560, 1080); if (t > 114.6) s9(t); }
  if (t > 119.2) rect(0, 0, W, H, INK, seg(t, 119.2, 119.95));
  if (t < .5) rect(0, 0, W, H, INK, 1 - seg(t, 0, .5));
}
window.render = render; window.LEN = LEN;
window.ready = Promise.all(['FX', 'FM', 'FB'].map(f => document.fonts.load(`40px ${f}`))).then(r => { render(0); return r.every(x => x.length); });
if (location.hash === '#play') window.ready.then(() => { const a = new Audio('score.wav'), s = performance.now(); a.play().catch(() => { }); (function f() { render(Math.min(LEN, a.currentTime || (performance.now() - s) / 1000)); requestAnimationFrame(f); })(); });
