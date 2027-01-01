// Run with `node --test npm/`.
"use strict";
const assert = require("node:assert");
const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");
const { programArgs } = require("./bin/fastscan.js");

const script = path.join(__dirname, "bin", "fastscan.js");

test("clones is the default command", () => {
  assert.deepStrictEqual(programArgs(["music", "list"]), ["music", "list"]);
  assert.deepStrictEqual(programArgs([]), ["clones"]);
  assert.deepStrictEqual(programArgs(["./src", "--min-lines", "9"]), ["clones", "./src", "--min-lines", "9"]);
  assert.deepStrictEqual(programArgs(["dedup", "a.jsonl"]), ["dedup", "a.jsonl"]);
  assert.deepStrictEqual(programArgs(["pmdm-lint", "a.xml"]), ["pmdm-lint", "a.xml"]);
  assert.deepStrictEqual(programArgs(["proteins", "a.fasta", "a.tsv"]), ["proteins", "a.fasta", "a.tsv"]);
  assert.deepStrictEqual(programArgs(["--version"]), ["--version"]);
});

test("does not start itself when npm puts it on the PATH", { skip: process.platform === "win32" }, () => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "fastscan-npm-"));
  try {
    // A `fastscan` on the PATH, as in node_modules/.bin, that leaves a trace when it is started.
    const trace = path.join(folder, "started");
    fs.writeFileSync(path.join(folder, "fastscan"), `#!/bin/sh\necho x >> '${trace}'\n`, { mode: 0o755 });
    const { version } = require("./package.json");
    const cache = path.join(folder, ".cache", "fastscan-npm", version);
    fs.mkdirSync(cache, { recursive: true });
    fs.writeFileSync(path.join(cache, "fastscan"), '#!/bin/sh\necho "ran $*"\nexit 3\n', { mode: 0o755 });
    const env = { ...process.env, HOME: folder, PATH: `${folder}:${process.env.PATH}` };
    const cached = spawnSync(process.execPath, [script, "src"], { env, encoding: "utf8", timeout: 20000 });
    assert.strictEqual(cached.stdout, "ran clones src\n");
    assert.strictEqual(cached.status, 3);
    // Without a cached program and without a network it must fail, and not call what is on the PATH.
    fs.rmSync(cache, { recursive: true });
    const offline = path.join(folder, "offline.js");
    fs.writeFileSync(offline, 'require("node:https").get = () => { throw new Error("offline"); };');
    const missing = spawnSync(process.execPath, ["-r", offline, script, "src"], { env, encoding: "utf8", timeout: 20000 });
    assert.strictEqual(missing.status, 2);
    assert.match(missing.stderr, /offline/);
    assert.ok(!fs.existsSync(trace), "started the program on the PATH");
  } finally {
    fs.rmSync(folder, { recursive: true, force: true });
  }
});

test("the launcher forwards every documented CLI command", () => {
  const source = fs.readFileSync(path.join(__dirname, "../src/main.rs"), "utf8");
  const commands = [...source.matchAll(/^  fastscan ([a-z-]+)/gm)].map(match => match[1]);
  assert.ok(commands.includes("vast"));
  for (const command of commands) {
    assert.deepStrictEqual(programArgs([command]), [command]);
  }
});
