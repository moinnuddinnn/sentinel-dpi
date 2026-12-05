#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bin
(cd gateway && CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" cargo build --locked)
cp gateway/target/debug/sentinel-gateway bin/
(cd node && go build -buildvcs=false -trimpath -ldflags='-s -w' -o ../bin/sentinel-node .)
(cd studio && npm ci && npm run build)

