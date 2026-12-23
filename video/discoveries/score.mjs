// node score.mjs OUT.wav : the soundtrack of "what it found". The percussion marked "crack" is real
// InSight ground motion, 20 samples a second played 60 to 90 times faster. Cued to the acts in film.js.
import fs from 'node:fs'; import path from 'node:path';
const here = path.dirname(new URL(import.meta.url).pathname), window = {}; new Function('window', fs.readFileSync(here + '/../data.js', 'utf8'))(window); const D = window.DATA;
const R = 48000, N = R * 120, L = new Float32Array(N), Q = new Float32Array(N), sL = new Float32Array(N), sR = new Float32Array(N), duck = new Float32Array(N).fill(1);
let seed = 1; const rnd = () => ((seed = Math.imul(seed, 1103515245) + 12345 | 0) >>> 8) / 8388608 - 1, hz = m => 440 * 2 ** ((m - 69) / 12), TAU = Math.PI * 2;
function add(t0, len, f, { pan = 0, send = .2, d = 0 } = {}) { const a = Math.round(t0 * R), n = Math.round(len * R), l = Math.cos((pan + 1) * Math.PI / 4), r = Math.sin((pan + 1) * Math.PI / 4);
  for (let i = 0; i < n && a + i < N; i++) { if (a + i < 0) continue; const v = f(i / R, i / n) * (d ? 1 - d * (1 - duck[a + i]) : 1); L[a + i] += v * l; Q[a + i] += v * r; sL[a + i] += v * l * send; sR[a + i] += v * r * send; } }
// --- instruments
const kicks = [], kick = (t, v = .5) => { kicks.push(t); add(t, .32, x => v * Math.sin(TAU * (46 * x + 5.5 * (1 - Math.exp(-x * 32)))) * Math.exp(-x * 10) * Math.min(1, x * 600), { send: .02 }); };
const hat = (t, v = .05, len = .05) => { let p = 0, q = 0; add(t, len * 3, x => { const n = rnd(), h = n - p; p = n; const o = h - q * .4; q = h; return o * v * 1.9 * Math.exp(-x / len * 1.6); }, { pan: .25, send: .1 }); };
const clap = (t, v = .16) => { let b = 0, c = 0; add(t, .25, x => { const n = rnd(); b += (n - b) * .45; c += (b - c) * .12; return (b - c) * v * (Math.exp(-x * 20) + .6 * Math.exp(-Math.abs(x - .012) * 300)); }, { send: .35 }); };
const pluck = (t, m, v = .1, pan = 0, bright = 5, dec = 6) => { const w = TAU * hz(m); add(t, .9, x => v * Math.exp(-x * dec) * Math.min(1, x * 400) * Math.sin(w * x + bright * Math.exp(-x * 14) * Math.sin(w * 2 * x) * .35), { pan, send: .45, d: .3 }); };
const bass = (t, m, len, v = .2) => { const w = TAU * hz(m); add(t, len, (x, k) => { const e = Math.min(1, x * 80) * Math.min(1, (1 - k) * 12); return v * e * (Math.sin(w * x) + .35 * Math.sin(2 * w * x) * Math.exp(-x * 4) + .12 * Math.sin(3 * w * x)); }, { send: .02, d: .7 }); };
const pad = (t, len, notes, v = .05, cut = 900) => notes.forEach((m, i) => [-1, 1].forEach(s => { const f = hz(m) * (1 + s * .0028); let ph = i * .37 + (s > 0 ? .5 : 0), a = 0, b = 0; add(t, len, (x, k) => { ph = (ph + f / R) % 1; const c = 1 - Math.exp(-TAU * cut * (.55 + .45 * Math.sin(k * Math.PI)) / R); a += (ph * 2 - 1 - a) * c; b += (a - b) * c; return b * v * Math.min(1, x / 1.1) * Math.min(1, (1 - k) * len / 1.1); }, { pan: s * .65, send: .5, d: .55 }); }));
const crack = (t, trace, v = .5, speed = 75, pan = 0, send = .5) => { const len = trace.length / 20 / speed; add(t, len, (x, k) => { const p = x * speed * 20, i = Math.floor(p), f = p - i, s = (1 - Math.cos(f * Math.PI)) / 2; return v * ((trace[i] || 0) * (1 - s) + (trace[i + 1] || 0) * s) * Math.min(1, k * 20, (1 - k) * 6); }, { pan, send }); };
const riser = (t, len, v = .12) => { let a = 0, b = 0; add(t, len, (x, k) => { const c = .015 + .35 * k * k; a += (rnd() - a) * c; b += (a - b) * .02; return (a - b) * v * k * k * Math.min(1, (1 - k) * 60); }, { send: .3 }); };
const boom = (t, v = .6) => { add(t, 2.2, x => v * Math.sin(TAU * (34 * x + 3 * (1 - Math.exp(-x * 9)))) * Math.exp(-x * 2.2) * Math.min(1, x * 300), { send: .25 }); let a = 0; add(t, 1.2, x => { a += (rnd() - a) * .2 * Math.exp(-x * 3); return a * v * .5 * Math.exp(-x * 5); }, { send: .5 }); };
const tick = (t, m, v = .06, pan = 0) => add(t, .07, x => v * Math.sin(TAU * hz(m) * x) * Math.exp(-x * 70), { pan, send: .3 });
// --- harmony: Dm9, Bbmaj9, Fmaj9, C6 ; two bars each
const CH = [[50, 57, 60, 64, 65], [46, 53, 57, 60, 62], [41, 53, 57, 60, 67], [48, 55, 57, 62, 64]], ROOT = [38, 34, 41, 36], chord = t => Math.floor((t + 1e-6) / 4) % 4;
const [A, B] = [D.raster[4], D.raster[14]];
// grooves first, so that everything else can duck under the kick
const groove = (a, b, level) => { for (let t = a; t < b - .01; t += .5) { const beat = Math.round(t * 2); if (level > 1 || beat % 2 === 0) kick(t, level > 1 ? .5 : .36); if (level > 1 && beat % 2) clap(t, .2); if (level > 0) hat(t + .25, .05 + .02 * level); if (level > 1) { hat(t + .125, .018); hat(t + .375, .025); } } };
groove(11.5, 23, 1); groove(23, 32, 1); groove(32, 39.4, 2); groove(41, 52, 1); groove(53, 63, 1); groove(64.5, 77.4, 2); groove(79, 92, 2); groove(93, 97, 1); groove(97.4, 103.6, 2); groove(105.5, 114, 1);
for (const t of kicks) for (let i = 0; i < .28 * R; i++) { const k = Math.round(t * R) + i; if (k < N) duck[k] = Math.min(duck[k], 1 - Math.exp(-i / R * 13)); }

// --- act 1, 0-10.2: one paper, and the wrong words under it
{ let a = 0, b = 0; add(0, 10.6, (x, k) => { a += (rnd() - a) * (.012 + .007 * Math.sin(x * .8)); b += (a - b) * .003; return (a - b) * .5 * Math.min(1, x / 1.6, (10.6 - x) / 1.4); }, { send: .25 }); }
pad(.4, 9.6, [38, 50, 57], .055, 380);
tick(1.0, 62, .05, -.1); tick(1.25, 69, .035, .2);
// the abstract types itself out, 3.2 to 8.2
{ const r = (() => { let z = 3; return () => (z = z * 16807 % 2147483647) / 2147483647; })();
  for (let t = 3.25; t < 8.2; t += .105) tick(t, 69 + [0, 0, 7, 0, 12, 7][Math.floor(r() * 6)], .013 + .006 * r(), r() * 1.6 - .8); }
riser(7.2, 1.3, .28); boom(8.52, .72); crack(8.52, A, .34, 80, 0, .7);
[62, 69, 74].forEach((m, i) => pluck(8.72 + i * .07, m, .12, i / 2 - .5, 4, 2.6));
riser(9.75, .55, .22);

// --- the body: chords, bass, arpeggio, per act
const body = (a, b, { arp = 0, low = 0, p = .045, cut = 900, oct = 12 }) => { for (let t = a; t < b - .01;) { const e = Math.min(b, (Math.floor(t / 4 + 1e-6) + 1) * 4), c = chord(t); if (p) pad(t, e - t + .6, CH[c], p, cut); if (low) for (let x = t; x < e - .01; x += .5) bass(x, ROOT[c] + (Math.round(x * 2) % 8 === 7 ? 12 : 0), .42, low);
  if (arp) for (let x = t, i = Math.round(t * 4); x < e - .01; x += .25, i++) pluck(x, CH[c][[0, 2, 4, 3, 1, 4, 2, 3][i % 8]] + oct + (i % 16 > 11 ? 12 : 0), arp * (i % 4 ? .75 : 1), Math.sin(i * 2.4) * .6); t = e; } };
body(10.2, 23, { arp: .07, low: .16, p: .04, cut: 760 });       // 507 of them
body(23, 40, { arp: .07, low: .2, p: .042, cut: 1000 });        // the index too
body(40, 52, { arp: .085, low: .26, p: .05, cut: 1500 });       // the scale
body(52, 63.4, { arp: .06, low: .16, p: .045, cut: 900 });      // proteins
body(63.4, 78, { arp: .075, low: .24, p: .05, cut: 1250 });     // contamination
body(78, 92, { arp: .09, low: .26, p: .055, cut: 1700 });       // Mars
body(92, 97.4, { arp: .05, low: .12, p: .05, cut: 700 });       // the fingerprint
body(97.4, 104.2, { arp: .09, low: .25, p: .05, cut: 1900 });   // the funnel
body(104.2, 114.6, { arp: .055, low: .15, p: .06, cut: 820 });  // what happened next

// --- act 2, 10.2-23: the count climbs, then three cards
{ for (let t = 11.62, i = 0; t < 13.45; t += .07, i++) tick(t, 57 + [0, 3, 7, 10, 12][i % 5] + 12 * Math.floor((t - 11.6) / .9), .022 + .03 * (t - 11.6) / 1.9, Math.sin(i * 1.7) * .7); }
boom(13.5, .62); crack(13.5, B, .26, 90);
[0, 1, 2].forEach(i => { const t = 15.05 + i * .9; pluck(t, [69, 72, 76][i], .14, i - 1, 5, 3.2); tick(t + .04, 81, .05, i - 1); });
riser(20.2, .9, .22); clap(21.05, .17);

// --- act 3, 23-40: the headings arrive one at a time, then two of them are marked
{ for (let i = 0; i < 13; i++) tick(26.26 + i * .14, 62 + [0, 2, 5, 7, 9][i % 5], .034, (i % 5) / 2.5 - .8); }
riser(31.3, 1.1, .26); boom(31.72, .5);
for (const t of [32.6, 35.0]) { pluck(t, 74, .14, -.2, 4, 3.4); pluck(t + .05, 81, .085, .3, 4, 3.4); }
riser(38.8, .8, .24);

// --- act 4, 40-52: the three numbers land
[42.42, 44.42, 46.42].forEach((t, i) => { boom(t, [.42, .5, .62][i]); pluck(t + .06, [69, 72, 76][i], .15, i / 2 - .5, 4, 3); if (i === 2) [81, 88].forEach((m, j) => pluck(t + .12 + j * .07, m, .1, .35, 4, 2.6)); });
riser(48.4, .9, .2);

// --- act 5, 52-78: proteins, then what should not be there
boom(55.7, .4); for (let q = 0; q < 5; q++) pluck(55.76 + q * .32, [62, 65, 69, 72, 76][q], .12, q / 4 - .5, 5, 3.4);
pluck(58.5, 57, .13, -.35, 6, 3); [69, 74, 81].forEach((m, i) => pluck(60.5 + i * .08, m, .12, .25, 4, 2.6));
riser(62.9, 1.1, .3); boom(63.52, .66); crack(63.52, A, .3, 85, 0, .6);
[0, 1, 2].forEach(i => { const t = 65.46 + i * 1.5; pluck(t, [50, 53, 57][i], .15, i - 1, 7, 4.5); tick(t + .05, 62 + i * 3, .055, i - 1); });
riser(70.3, .8, .24); clap(70.95, .18); boom(73.7, .45);
riser(77.2, .9, .3);

// --- act 6, 78-92: Mars, the real recording twice over
crack(79.9, A, .62, 62, -.25, .75); crack(81.6, B, .62, 62, .3, .75);
[81.45, 83.05, 84.65].forEach((t, i) => { boom(t, [.4, .46, .58][i]); pluck(t + .05, [69, 74, 81][i], .14, i / 2 - .5, 4, 2.8); });
crack(86.5, B, .3, 90, -.5, .6); crack(86.72, A, .3, 90, .5, .6);
riser(90.9, .9, .26);

// --- act 7, 92-104.2: the bits, then the funnel
{ const r = (() => { let z = 11; return () => (z = z * 16807 % 2147483647) / 2147483647; })();
  for (let i = 0; i < 80; i++) tick(94.05 + r() * 1.5, 62 + [0, 3, 7, 10, 12, 15][Math.floor(r() * 6)] + 12, .032, r() * 2 - 1); }
pluck(95.45, 74, .15, .3, 4, 3.2); pluck(95.52, 81, .1, .5, 4, 3.2);
riser(96.9, .6, .2);
[97.52, 98.07, 98.62, 99.17].forEach((t, i) => { kick(t, .5); pluck(t + .03, [57, 60, 64, 69][i] + 12, .13 + i * .015, i / 3 - .5, 5, 3.4); if (i === 3) { boom(t, .5); [76, 81].forEach((m, j) => pluck(t + .09 + j * .07, m, .1, .4, 4, 2.6)); } });
boom(101.42, .66); [69, 76, 81].forEach((m, i) => pluck(101.48 + i * .07, m, .13, i / 2 - .5, 4, 2.8));
riser(103.1, .9, .28);

// --- act 8, 104.2-114.6: one was fixed, the other was not
pluck(105.0, 62, .12, -.3, 5, 3.4);
tick(108.0, 81, .09, -.35); tick(108.18, 88, .07, -.2);       // the tick mark drawn
pluck(110.5, 53, .13, .3, 7, 4.6); pluck(110.58, 57, .09, .45, 7, 4.6);
boom(112.3, .46); for (let q = 0; q < 4; q++) pluck(112.36 + q * .26, [62, 65, 69, 72][q], .12, q / 3 - .5, 4, 3.2);
riser(113.7, .8, .26);

// --- the end, 114.6-120
boom(114.75, .8); crack(114.75, A, .36, 70, 0, .8);
pad(114.8, 5.2, [41, 53, 57, 60, 67], .075, 900);
[65, 72, 77, 84].forEach((m, i) => pluck(115.9 + i * .09, m, .13, i / 3 - .5, 4, 2.8));
pluck(117.5, 53, .1, -.3, 6, 4); pluck(117.58, 60, .08, .3, 6, 4);
{ let a = 0, b = 0; add(114.7, 5.3, (x, k) => { a += (rnd() - a) * .01; b += (a - b) * .003; return (a - b) * .4 * Math.min(1, x / 1.2) * (1 - k * .8); }, { send: .3 }); }

function verb(x, off) { const y = new Float32Array(N); for (const d0 of [1557, 1617, 1491, 1422, 1277, 1356, 1188, 1116]) { const d = Math.round(d0 * 1.55) + off, b = new Float32Array(d); let p = 0, lp = 0; for (let i = 0; i < N; i++) { const o = b[p]; lp = o * .68 + lp * .32; b[p] = x[i] + lp * .86; p = p + 1 === d ? 0 : p + 1; y[i] += o * .125; } }
  for (const d of [556 + off, 341 + off]) { const b = new Float32Array(d); let p = 0; for (let i = 0; i < N; i++) { const o = b[p], v = y[i]; y[i] = o - v * .5; b[p] = v + o * .5; p = p + 1 === d ? 0 : p + 1; } } return y; }
const vL = verb(sL, 0), vR = verb(sR, 37); let pk = 0, hp = [0, 0], sh = [0, 0], px = [0, 0];
const ch = [L, Q].map((x, c) => { const v = c ? vR : vL, o = new Float32Array(N); for (let i = 0; i < N; i++) { const r = x[i] + v[i] * .9; sh[c] += (r - sh[c]) * .24; const s = r + 1.3 * (r - sh[c]); hp[c] =   .9955 * (hp[c] + s - px[c]); px[c] = s; o[i] = Math.tanh(hp[c] * 1.25) * Math.min(1, i / 2400, (N - i) / (R * .8)); pk = Math.max(pk, Math.abs(o[i])); } return o; });
const buf = Buffer.alloc(44 + N * 4); buf.write('RIFF', 0); buf.writeUInt32LE(36 + N * 4, 4); buf.write('WAVEfmt ', 8); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20); buf.writeUInt16LE(2, 22); buf.writeUInt32LE(R, 24); buf.writeUInt32LE(R * 4, 28); buf.writeUInt16LE(4, 32); buf.writeUInt16LE(16, 34); buf.write('data', 36); buf.writeUInt32LE(N * 4, 40);
for (let i = 0; i < N; i++) for (let c = 0; c < 2; c++) buf.writeInt16LE(Math.round(ch[c][i] / pk * .89 * 32767), 44 + i * 4 + c * 2); fs.writeFileSync(process.argv[2], buf);
// a look at the mix, since a script cannot listen: loudness, and the share below 150 Hz and above 3 kHz, every 4 s
let l1 = 0, h1 = 0; const rows = []; for (let s = 0; s < 30; s++) { let e = 0, lo = 0, hi = 0, m = 0; for (let i = s * 4 * R; i < (s + 1) * 4 * R; i++) { const v = (ch[0][i] + ch[1][i]) / 2 / pk * .89; l1 += (v - l1) * .0195; h1 += (v - h1) * .325; e += v * v; lo += l1 * l1; hi += (v - h1) ** 2; m = Math.max(m, Math.abs(v)); } rows.push(`${s * 4}s ${(10 * Math.log10(e / 4 / R)).toFixed(1)}dB low ${(lo / e * 100).toFixed(0)}% high ${(hi / e * 100).toFixed(0)}% peak ${m.toFixed(2)}`); } console.log('peak before gain', pk.toFixed(2)); console.log(rows.join('\n'));
