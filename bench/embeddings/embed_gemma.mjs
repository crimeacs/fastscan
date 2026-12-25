// Usage: node embed_gemma.mjs NODE_LLAMA_CPP_INDEX MODEL.gguf OUT
import fs from "fs";
const [lib, modelPath, out] = process.argv.slice(2);
const { getLlama } = await import(lib);
const llama = await getLlama({ build: "never", logLevel: "error" }), model = await llama.loadModel({ modelPath });
const texts = JSON.parse(fs.readFileSync(out + "/questions.json")), contexts = [];
for (let k = 0; k < 4; k++) contexts.push(await model.createEmbeddingContext({ contextSize: 512, threads: 1 }));
let next = 0, all;
await Promise.all(contexts.map(async c => { while (next < texts.length) {
  const i = next++, { vector } = await c.getEmbeddingFor("task: sentence similarity | query: " + texts[i]);
  all ??= new Float32Array(texts.length * vector.length);
  const n = Math.hypot(...vector); vector.forEach((x, d) => all[i * vector.length + d] = x / n);
} }));
fs.writeFileSync(`${out}/gemma.${all.length / texts.length}.f32`, Buffer.from(all.buffer)); console.log(texts.length, all.length / texts.length); process.exit(0);
