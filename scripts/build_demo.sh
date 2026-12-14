#!/usr/bin/env bash
# Builds the shareable demo: one UI image tar per CPU architecture, plus a zip with the
# compose file and its settings. Output goes to dist/, ready to attach to a release.
#
#   ./scripts/build_demo.sh            # amd64 and arm64
#   ./scripts/build_demo.sh arm64      # just one
#
# The vector store is not in the tars; compose pulls actian/vectorai separately.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -gt 0 ]; then ARCHES=("$@"); else ARCHES=(amd64 arm64); fi
VERSION="${VERSION:-$(git describe --tags --always 2>/dev/null || echo dev)}"
OUT=dist
BUNDLE="$OUT/rag-demo"
# GitHub rejects release assets above 2 GiB.
MAX_BYTES=$((2 * 1024 * 1024 * 1024))

mkdir -p "$BUNDLE"
for arch in "${ARCHES[@]}"; do
  echo "==> building rag-ui:demo for linux/$arch"
  # Same tag for every arch, so compose.yaml works with whichever tar was loaded.
  # Non-native arches build under emulation, which is slow.
  docker buildx build --platform "linux/$arch" --target ui \
    --build-arg VERSION="$VERSION" -t rag-ui:demo --load .
  tar_path="$OUT/rag-ui-demo-$arch.tar.gz"
  # Saved right away: the next arch's build moves the tag.
  docker save rag-ui:demo | gzip > "$tar_path"
  size=$(wc -c <"$tar_path" | tr -d ' ')
  echo "    $tar_path ($((size / 1024 / 1024)) MB)"
  if [ "$size" -gt "$MAX_BYTES" ]; then
    echo "    WARNING: over the 2 GiB GitHub release asset limit" >&2
  fi
done

cp demo/compose.yaml "$BUNDLE/"
# Written here rather than tracked, so nobody commits a filled-in key.
cat >"$BUNDLE/accept-eula.env" <<'EOF'
# The vector database needs you to accept its licence before it starts.
# Read it here: https://docs.vectoraidb.actian.com/home/support/eula
# If you agree, change the line below to: ACTIAN_VECTORAI_ACCEPT_EULA=YES
ACTIAN_VECTORAI_ACCEPT_EULA=
EOF
cat >"$BUNDLE/settings.env" <<'EOF'
# Optional, only for written answers, which come from Google Gemini.
# To turn them on, paste a Google API key after the =.
# Without it, search still works and shows the matching files.
GOOGLE_API_KEY=
EOF
(cd "$OUT" && rm -f rag-demo.zip && zip -qr rag-demo.zip rag-demo)
echo "==> done: $OUT/rag-demo.zip and $OUT/rag-ui-demo-*.tar.gz (version $VERSION)"
