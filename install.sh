#!/usr/bin/env sh
# 1-line installer for fastscan:
#   curl -fsSL https://raw.githubusercontent.com/crimeacs/fastscan/main/install.sh | sh
set -eu

REPO="crimeacs/fastscan"
INSTALL_DIR="${FASTSCAN_INSTALL_DIR:-$HOME/.local/bin}"
OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}-${ARCH}" in
  Darwin-arm64)          TARGET="aarch64-apple-darwin" ;;
  Darwin-x86_64)         TARGET="x86_64-apple-darwin" ;;
  Linux-x86_64)          TARGET="x86_64-unknown-linux-musl" ;;
  Linux-aarch64|Linux-arm64) TARGET="aarch64-unknown-linux-musl" ;;
  *)
    echo "No prebuilt binary for ${OS}-${ARCH}; falling back to cargo install..."
    exec cargo install --git "https://github.com/${REPO}.git" --locked fastscan
    ;;
esac

mkdir -p "$INSTALL_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

URL="https://github.com/${REPO}/releases/latest/download/fastscan-${TARGET}.tar.gz"
echo "Downloading fastscan (${TARGET})..."
if curl -fsSL "$URL" -o "$TMP_DIR/fastscan.tar.gz" 2>/dev/null; then
  tar -xzf "$TMP_DIR/fastscan.tar.gz" -C "$TMP_DIR"
  install -m 755 "$TMP_DIR/fastscan" "$INSTALL_DIR/fastscan"
else
  echo "Release tarball not yet published; building from source via cargo (zero dependencies, ~12s)..."
  cargo install --git "https://github.com/${REPO}.git" --root "$TMP_DIR/cargo" --locked fastscan
  install -m 755 "$TMP_DIR/cargo/bin/fastscan" "$INSTALL_DIR/fastscan"
fi

echo "Installed fastscan to $INSTALL_DIR/fastscan"
case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *) echo "Add to your PATH:  export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
esac
