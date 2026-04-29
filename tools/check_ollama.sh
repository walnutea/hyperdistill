#!/bin/bash
set -euo pipefail

HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"

echo "=== Ollama connectivity check ==="
echo
echo "Target host: $HOST"
echo

echo "1. Checking Ollama service..."
if curl -s --max-time 5 "$HOST/api/tags" > /dev/null 2>&1; then
    echo "   OK: Ollama is reachable"
    echo "   Available models:"
    curl -s "$HOST/api/tags" | grep -o '"name":"[^"]*"' | cut -d'"' -f4 || true
else
    echo "   ERROR: could not reach Ollama"
    echo "   Suggestions:"
    echo "   - start the service with: ollama serve"
    echo "   - or set OLLAMA_HOST to your endpoint, e.g."
    echo "     export OLLAMA_HOST=http://127.0.0.1:11434"
fi

echo
echo "2. Suggested configuration..."
echo "   In my_config.py:"
echo "   - LLM_BASE_URL = '${HOST}/v1'"
echo "   - EMB_BASE_URL = '${HOST}/v1'"
