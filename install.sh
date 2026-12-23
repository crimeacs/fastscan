#!/usr/bin/env sh
# Installs the fastscan program:
#   curl -fsSL https://raw.githubusercontent.com/crimeacs/fastscan/main/install.sh | sh
# FASTSCAN_INSTALL_DIR sets the folder, and FASTSCAN_VERSION the release, such as v0.3.0.
set -eu

main() {
  repo="https://github.com/crimeacs/fastscan"
  folder="${FASTSCAN_INSTALL_DIR:-$HOME/.local/bin}"
  temporary="$(mktemp -d)"
  trap 'rm -rf "$temporary"' EXIT

  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) target="aarch64-apple-darwin" ;;
    Darwin-x86_64) target="x86_64-apple-darwin" ;;
    Linux-x86_64) target="x86_64-unknown-linux-musl" ;;
    Linux-aarch64 | Linux-arm64) target="aarch64-unknown-linux-musl" ;;
    *) target="" ;;
  esac

  if [ -n "${FASTSCAN_VERSION:-}" ]; then
    release="$repo/releases/download/$FASTSCAN_VERSION"
  else
    release="$repo/releases/latest/download"
  fi
  file="fastscan-$target.tar.gz"
  if [ -n "$target" ] && fetch "$release/$file" && fetch "$release/$file.sha256"; then
    check "$file"
    tar -xzf "$temporary/$file" -C "$temporary" fastscan
    program="$temporary/fastscan"
  else
    echo "No program to download for this system; building it with cargo..." >&2
    command -v cargo >/dev/null || fail "cargo is missing; install Rust from https://rustup.rs and try again"
    if [ -n "${FASTSCAN_VERSION:-}" ]; then
      cargo install --git "$repo" --tag "$FASTSCAN_VERSION" --root "$temporary/cargo" --locked fastscan-cli
    else
      cargo install --git "$repo" --root "$temporary/cargo" --locked fastscan-cli
    fi
    program="$temporary/cargo/bin/fastscan"
  fi

  mkdir -p "$folder"
  install -m 755 "$program" "$folder/fastscan"
  echo "Installed $("$folder/fastscan" --version) in $folder"
  case ":$PATH:" in
    *":$folder:"*) ;;
    *) echo "Add it to your PATH:  export PATH=\"$folder:\$PATH\"" ;;
  esac
}

fail() {
  echo "fastscan: $1" >&2
  exit 1
}

fetch() {
  curl -fsSL --retry 2 "$1" -o "$temporary/$(basename "$1")" 2>/dev/null
}

check() {
  want="$(cut -d ' ' -f 1 <"$temporary/$1.sha256")"
  if command -v sha256sum >/dev/null; then
    got="$(sha256sum "$temporary/$1" | cut -d ' ' -f 1)"
  else
    got="$(shasum -a 256 "$temporary/$1" | cut -d ' ' -f 1)"
  fi
  if [ -z "$want" ] || [ "$want" != "$got" ]; then
    fail "$1 does not match its checksum"
  fi
}

# Last, so that a download that breaks off runs nothing.
main
