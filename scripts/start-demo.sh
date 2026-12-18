#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

export SEATSEEK_CATALOGUE_DIR="$PWD/demo"
export SEATSEEK_WEB_PORT="${SEATSEEK_WEB_PORT:-8090}"
export SEATSEEK_DB_PORT="${SEATSEEK_DB_PORT:-55433}"

docker compose -p seatseek-demo up --build -d --wait --wait-timeout 600
docker compose -p seatseek-demo run --rm -T -e HF_HUB_OFFLINE=1 api \
    python -m ml.index_catalogue index --manifest /catalogue/catalogue.csv </dev/null

printf 'SeatSeek demo is ready at http://127.0.0.1:%s\n' "$SEATSEEK_WEB_PORT"
