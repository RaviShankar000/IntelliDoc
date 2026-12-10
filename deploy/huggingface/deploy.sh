#!/usr/bin/env bash
# Publish the backend to a Hugging Face Docker Space.
#   usage: deploy/huggingface/deploy.sh <hf-username>/<space-name>
# Requires `hf auth login` with a write token. Set GROQ_API_KEY etc. as Space
# secrets (Settings -> Variables and secrets) — never commit them.
set -euo pipefail
SPACE="${1:?usage: deploy.sh <user>/<space>}"
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
STAGE="$(mktemp -d)"
git -C "$ROOT" archive HEAD | tar -x -C "$STAGE"
rm -rf "$STAGE/frontend" "$STAGE/screenshots"
cp "$ROOT/deploy/huggingface/README.md" "$STAGE/README.md"
HF="${HF_CLI:-hf}"
"$HF" repo create "$SPACE" --repo-type space --space_sdk docker --exist-ok >/dev/null
"$HF" upload "$SPACE" "$STAGE" . --repo-type space --delete "*" --commit-message "Deploy $(git -C "$ROOT" rev-parse --short HEAD)"
echo "Deployed: https://huggingface.co/spaces/$SPACE"
