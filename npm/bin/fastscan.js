#!/usr/bin/env node
// Zero-dependency npx wrapper for fastscan (`npx fastscan-clones ./src` or `npx fastscan jscpd ./src`)
const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const https = require("node:https");
const os = require("node:os");
const path = require("node:path");
const zlib = require("node:zlib");

const REPO = "crimeacs/fastscan";
const VERSION = require("../package.json").version;

function targetTriple() {
  const p = process.platform;
  const a = process.arch;
  if (p === "darwin" && a === "arm64") return "aarch64-apple-darwin";
  if (p === "darwin" && a === "x64") return "x86_64-apple-darwin";
  if (p === "linux" && a === "x64") return "x86_64-unknown-linux-musl";
  if (p === "linux" && a === "arm64") return "aarch64-unknown-linux-musl";
  if (p === "win32" && a === "x64") return "x86_64-pc-windows-msvc";
  throw new Error(`Unsupported platform: ${p}-${a}`);
}

function findOrCachePath() {
  const binName = process.platform === "win32" ? "fastscan.exe" : "fastscan";
  const cacheDir = path.join(os.homedir(), ".cache", "fastscan-npm", VERSION);
  return { cacheDir, binPath: path.join(cacheDir, binName) };
}

function runBinary(binPath) {
  let args = process.argv.slice(2);
  const invokedAsClones = path.basename(process.argv[1] || "").includes("clones");
  const subcommands = new Set(["clones", "jscpd", "dedup", "alike", "pairs", "fingerprint", "search"]);
  if (invokedAsClones && (args.length === 0 || !subcommands.has(args[0]))) {
    args = ["clones", ...args];
  }
  const res = spawnSync(binPath, args, { stdio: "inherit" });
  process.exit(res.status ?? 1);
}

const { cacheDir, binPath } = findOrCachePath();
if (fs.existsSync(binPath)) {
  runBinary(binPath);
} else {
  // Check if `fastscan` is already installed on PATH
  const probe = spawnSync("fastscan", ["--help"], { stdio: "ignore" });
  if (probe.error == null) {
    runBinary("fastscan");
  }
  const triple = targetTriple();
  const url = `https://github.com/${REPO}/releases/latest/download/fastscan-${triple}.tar.gz`;
  fs.mkdirSync(cacheDir, { recursive: true });
  const tarPath = path.join(cacheDir, "fastscan.tar.gz");
  const fetchUrl = (u) => {
    https.get(u, (resp) => {
      if (resp.statusCode >= 300 && resp.statusCode < 400 && resp.headers.location) {
        return fetchUrl(resp.headers.location);
      }
      if (resp.statusCode !== 200) {
        console.error(`Failed to download ${u} (HTTP ${resp.statusCode}). Install via: cargo install --locked fastscan-cli (or cargo install --git https://github.com/${REPO} --locked fastscan)`);
        process.exit(1);
      }
      const out = fs.createWriteStream(tarPath);
      resp.pipe(out);
      out.on("finish", () => {
        out.close(() => {
          spawnSync("tar", ["-xzf", tarPath, "-C", cacheDir], { stdio: "inherit" });
          fs.chmodSync(binPath, 0o755);
          runBinary(binPath);
        });
      });
    });
  };
  fetchUrl(url);
}
