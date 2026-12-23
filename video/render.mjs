// node render.mjs sheet OUT.png T,T,... [COLS] [PAGE]  a contact sheet of stills
// node render.mjs film OUTDIR FPS WIDTH [PAGE]         every frame as JPEG, from several headless Chromes
// PAGE is the film's html, relative to this file; it defaults to film.html. Its length comes from window.LEN.
import { spawn } from 'node:child_process'; import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os';
const here = path.dirname(new URL(import.meta.url).pathname), chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
export async function open(width = 1920, page = 'film.html') {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'film-')), p = spawn(chrome, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${dir}`, '--allow-file-access-from-files', '--no-first-run', '--no-default-browser-check', '--disable-background-networking', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
  const port = await new Promise(ok => { let s = ''; p.stderr.on('data', d => { s += d; const m = s.match(/127\.0\.0\.1:(\d+)/); if (m) ok(m[1]); }); });
  const tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page'), ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(ok => ws.onopen = ok);
  let id = 0; const wait = new Map(), errors = []; ws.onmessage = e => { const m = JSON.parse(e.data); if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description); wait.get(m.id)?.(m); wait.delete(m.id); };
  const send = (method, params = {}) => new Promise(ok => { wait.set(++id, ok); ws.send(JSON.stringify({ id, method, params })); });
  const run = async s => { const r = (await send('Runtime.evaluate', { expression: s, awaitPromise: true, returnByValue: true })).result; if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text); return r.result.value; };
  await send('Runtime.enable'); await send('Page.enable'); await send('Page.navigate', { url: 'file://' + here + '/' + page }); for (let i = 0; i < 100 && !(await run('!!window.ready')); i++) await new Promise(r => setTimeout(r, 50));
  if (errors.length) throw new Error(errors.join()); if (!(await run('window.ready'))) throw new Error('a font is missing');
  await run(`cv.width=${width};cv.height=${width * 9 / 16};1`);
  return { run, close: () => { p.kill(); setTimeout(() => fs.rmSync(dir, { recursive: true, force: true }), 300); } };
}
const [mode, dest, a, b, page] = process.argv.slice(2), save = (f, url) => fs.writeFileSync(f, Buffer.from(url.split(',')[1], 'base64'));
if (mode === 'sheet') {
  const c = await open(1920, page || 'film.html'), ts = a.split(',').map(Number), cols = +(b || 3), w = 1920 / cols | 0, h = w * 9 / 16 | 0;
  save(dest, await c.run(`(()=>{const o=document.createElement('canvas');o.width=${w * cols};o.height=${h * Math.ceil(ts.length / cols)};const x=o.getContext('2d');${JSON.stringify(ts)}.forEach((t,i)=>{render(t);x.drawImage(cv,i%${cols}*${w}+2,Math.floor(i/${cols})*${h}+2,${w}-4,${h}-4);x.fillStyle='#0f0';x.font='16px Menlo';x.fillText(t,i%${cols}*${w}+8,Math.floor(i/${cols})*${h}+20)});return o.toDataURL('image/png')})()`)); c.close();
} else if (mode === 'film') {
  const fps = +a, k = 10; fs.mkdirSync(dest, { recursive: true }); let next = 0, t0 = Date.now();
  const probe = await open(+b || 1920, page || 'film.html'), n = Math.round(await probe.run('window.LEN') * fps); probe.close();
  await Promise.all([...Array(k)].map(async () => { const c = await open(+b, page || 'film.html'); while (next < n) { const at = next; next += 15; const urls = await c.run(`(()=>{const r=[];for(let i=${at};i<${Math.min(n, at + 15)};i++){render(i/${fps});r.push(cv.toDataURL('image/jpeg',.95))}return r})()`); urls.forEach((u, i) => save(`${dest}/${String(at + i).padStart(5, '0')}.jpg`, u)); } c.close(); }));
  console.log(n, 'frames', (Date.now() - t0) / 1000, 's');
}
if (mode === 'sheet' || mode === 'film') setTimeout(() => process.exit(0), 800);
