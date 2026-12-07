#!/usr/bin/env bash
# Maintainer tool: write an offline bundle for a machine without the repository or registry access:
#   dist/llm-hric-<version>/  image tarball + docker-compose.yml + llm-hric.sh + 5GC/Grafana config + README
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="${1:-1.0}"
IMAGE="llm-hric:$VERSION"
OUT="dist/llm-hric-$VERSION"

docker image inspect "$IMAGE" >/dev/null
rm -rf "$OUT"
mkdir -p "$OUT"
cp -r docker-compose.yml llm-hric.sh .env.example README.md core grafana "$OUT/"
sed -i "s/^LLM_HRIC_IMAGE=.*/LLM_HRIC_IMAGE=$IMAGE/" "$OUT/.env.example"
echo "saving $IMAGE ..."
docker save "$IMAGE" | gzip -1 > "$OUT/llm-hric-image-$VERSION.tar.gz"
(cd "$OUT" && sha256sum "llm-hric-image-$VERSION.tar.gz" > "llm-hric-image-$VERSION.tar.gz.sha256")
du -sh "$OUT"/*
echo "bundle: $OUT"
