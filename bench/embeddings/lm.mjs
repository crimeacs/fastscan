// Do the neighbours also help a real language model? Bits per token of the second half of held-out questions.
// Usage: node lm.mjs NODE_LLAMA_CPP_INDEX MODEL.gguf OUT COUNT
import fs from "fs";
const [lib, modelPath, out, count] = process.argv.slice(2); const { getLlama } = await import(lib);
const llama = await getLlama({ build: "never", logLevel: "error" }), model = await llama.loadModel({ modelPath });
const T = JSON.parse(fs.readFileSync(out + "/texts.json")), N = JSON.parse(fs.readFileSync(out + "/neighbours.json"));
const ctx = await model.createContext({ contextSize: 1024, sequences: 1 }), seqs = [0].map(() => ctx.getSequence());
const kinds = ["none", "random question", "fly", "float"]; const first = 2000 + +(process.env.SKIP ?? 0); let next = first; const end = first + +count, per = [];
async function score(seq, q, kind) {
  const near = kind == "none" ? [] : N.ids[kind][q].map(i => T.corpus[i]).reverse();
  const head = model.tokenize("Questions people asked:\n" + near.map(x => x + "\n").join("") + T.half[q]), all = model.tokenize("Questions people asked:\n" + near.map(x => x + "\n").join("") + T.held[q] + "\n");
  let from = 0; while (from < head.length && head[from] == all[from]) from++;
  await seq.clearHistory(); await seq.evaluateWithoutGeneratingNewTokens(all.slice(0, from - 1)); let bits = 0, n = 0;
  const opt = { generateNext: { probabilities: true, options: { temperature: 1, topK: 0, topP: 1, minP: 0 } } };
  const r = await seq.controlledEvaluate(all.slice(from - 1, -1).map(t => [t, opt]));
  r.forEach((x, k) => { bits -= Math.log2(Math.max(x.next.probabilities.get(all[from + k]) ?? 0, 1e-9)); n++; });
  return [bits, n];
}
await Promise.all(seqs.map(async seq => { while (next < end) { const q = next++, row = { q, known: N.known[q] }; for (const k of kinds) row[k] = await score(seq, q, k); per.push(row); } }));
fs.writeFileSync(out + `/lm.${first}.json`, JSON.stringify(per));
for (const [name, keep] of [["all", () => true], ["near copy", r => r.known >= .85], ["no near copy", r => r.known < .7]]) {
  const R = per.filter(keep), rate = (k, S) => S.reduce((a, r) => a + r[k][0], 0) / S.reduce((a, r) => a + r[k][1], 0); const line = { name, questions: R.length };
  for (const k of kinds) { line[k] = +rate(k, R).toFixed(3); if (k != "none") { const b = []; for (let i = 0; i < 500; i++) { const S = R.map(() => R[Math.random() * R.length | 0]); b.push(rate("none", S) - rate(k, S)); } b.sort((x, y) => x - y); line[k + " saves"] = [b[12].toFixed(2), b[487].toFixed(2)]; } }
  console.log(JSON.stringify(line));
}
process.exit(0);
