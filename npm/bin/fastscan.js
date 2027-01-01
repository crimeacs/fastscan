#!/usr/bin/env node
// Downloads the fastscan program for this version and platform once, checks it, and runs it.
"use strict";
const { spawnSync } = require("node:child_process");
const crypto = require("node:crypto");
const fs = require("node:fs");
const https = require("node:https");
const os = require("node:os");
const path = require("node:path");

const VERSION = require("../package.json").version;
const RELEASE = `https://github.com/crimeacs/fastscan/releases/download/v${VERSION}`;
const TARGETS = {
  "darwin-arm64": "aarch64-apple-darwin",
  "darwin-x64": "x86_64-apple-darwin",
  "linux-x64": "x86_64-unknown-linux-musl",
  "linux-arm64": "aarch64-unknown-linux-musl",
  "win32-x64": "x86_64-pc-windows-msvc",
};
const COMMANDS = new Set(["clones", "jscpd", "dedup", "proteins", "music", "exact", "alike", "pairs", "fingerprint", "search", "hook", "pmdm-lint", "discover", "studio",
  "vast", "mars", "mars-density", "quant", "quant-live", "coinbase-paper", "help", "version"]);

function fail(message) {
  console.error(`fastscan: ${message}`);
  console.error("Other ways to install: https://github.com/crimeacs/fastscan#install");
  process.exit(2);
}

// `npx fastscan-clones ./src` means `fastscan clones ./src`. npm starts this file by its real name on some
// systems, so what counts is the first argument and not the name.
function programArgs(args) {
  if (args.length > 0 && (COMMANDS.has(args[0]) || ["--help", "-h", "--version", "-V"].includes(args[0]))) return args;
  return ["clones", ...args];
}

function run(program) {
  const result = spawnSync(program, programArgs(process.argv.slice(2)), { stdio: "inherit" });
  if (result.error) fail(`cannot run ${program}: ${result.error.message}`);
  if (result.signal) process.kill(process.pid, result.signal);
  process.exit(result.status ?? 1);
}

function download(url, redirects = 5) {
  return new Promise((resolve, reject) => {
    const request = https.get(url, { headers: { "User-Agent": "fastscan-npm" } }, (response) => {
      const { statusCode, headers } = response;
      if (statusCode >= 300 && statusCode < 400 && headers.location) {
        response.resume();
        if (redirects === 0) return reject(new Error(`too many redirects from ${url}`));
        return resolve(download(new URL(headers.location, url).href, redirects - 1));
      }
      if (statusCode !== 200) {
        response.resume();
        return reject(new Error(`HTTP ${statusCode} from ${url}`));
      }
      const parts = [];
      response.on("data", (part) => parts.push(part));
      response.on("end", () => (response.complete ? resolve(Buffer.concat(parts)) : reject(new Error(`incomplete answer from ${url}`))));
      response.on("error", reject);
    });
    request.setTimeout(30000, () => request.destroy(new Error(`no answer from ${url}`)));
    request.on("error", reject);
  });
}

async function install(folder, name) {
  const target = TARGETS[`${process.platform}-${process.arch}`];
  if (!target) fail(`there is no program for ${process.platform} on ${process.arch}`);
  const file = `fastscan-${target}.tar.gz`;
  const [archive, sum] = await Promise.all([download(`${RELEASE}/${file}`), download(`${RELEASE}/${file}.sha256`)]);
  const want = sum.toString("utf8").trim().split(/\s+/)[0].toLowerCase();
  const got = crypto.createHash("sha256").update(archive).digest("hex");
  if (want !== got) throw new Error(`${file} does not match its checksum`);

  // Unpacks beside the final place, so that no other process sees half a program.
  fs.mkdirSync(path.dirname(folder), { recursive: true });
  const temporary = fs.mkdtempSync(`${folder}-`);
  try {
    fs.writeFileSync(path.join(temporary, file), archive);
    const result = spawnSync("tar", ["-xzf", file, name], { cwd: temporary, stdio: ["ignore", "inherit", "inherit"] });
    if (result.error || result.status !== 0) throw new Error(`cannot unpack ${file}`);
    fs.chmodSync(path.join(temporary, name), 0o755);
    fs.mkdirSync(folder, { recursive: true });
    fs.renameSync(path.join(temporary, name), path.join(folder, name));
  } finally {
    fs.rmSync(temporary, { recursive: true, force: true });
  }
}

async function main() {
  // Never looks for `fastscan` on the PATH: npm puts this very script there.
  if (process.env.FASTSCAN_BINARY) return run(process.env.FASTSCAN_BINARY);
  const name = process.platform === "win32" ? "fastscan.exe" : "fastscan";
  const folder = path.join(os.homedir(), ".cache", "fastscan-npm", VERSION);
  const program = path.join(folder, name);
  if (!fs.existsSync(program)) await install(folder, name);
  run(program);
}

if (require.main === module) main().catch((error) => fail(error.message));
module.exports = { programArgs };
