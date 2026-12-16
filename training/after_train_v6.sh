#!/usr/bin/env bash
# Runs by itself once v6 training has saved its merged model: all tests, then the phone file
# (Q4_0 GGUF), then a quick check of the phone file through llama-server. Log: outputs-after-v6.log
cd "$(dirname "$0")"
until grep -q "saved merged model" outputs-train-v6.log 2>/dev/null; do
  if grep -q "Traceback" outputs-train-v6.log 2>/dev/null; then echo "training crashed, stopping"; exit 1; fi
  sleep 30
done
sleep 20  # let the training process exit and free the GPU
echo "== tests $(date)"
bash eval_v6.sh || { echo "tests failed"; exit 1; }
echo "== GGUF $(date)"
PY=.venv/Scripts/python.exe
$PY tools/llama.cpp-b12023/convert_hf_to_gguf.py outputs/lfm25-mobile-actions-v6/merged \
  --outfile outputs/gguf/lfm25-mobile-actions-v6-F16.gguf --outtype f16 > outputs-convert-v6.log 2>&1
tools/llama-bin-b12023/llama-quantize.exe outputs/gguf/lfm25-mobile-actions-v6-F16.gguf \
  outputs/gguf/lfm25-mobile-actions-v6-Q4_0.gguf Q4_0 > outputs-quantize-v6-Q4_0.log 2>&1
ls -la outputs/gguf/lfm25-mobile-actions-v6-*
echo "== phone-file check $(date)"
tools/llama-bin-b12023/llama-server.exe -m outputs/gguf/lfm25-mobile-actions-v6-Q4_0.gguf -c 4096 -np 1 \
  --port 8093 > outputs-server-v6-Q4_0.log 2>&1 &
SERVER=$!
until curl -s http://127.0.0.1:8093/health | grep -q ok; do sleep 2; done
export PYTHONIOENCODING=utf-8
$PY test_nav.py --limit 300 --models outputs/lfm25-mobile-actions-v6/merged --server http://127.0.0.1:8093 > outputs-v6-gguf-nav.log 2>&1
$PY test_out_of_scope.py --models outputs/lfm25-mobile-actions-v6/merged --server http://127.0.0.1:8093 > outputs-v6-gguf-oos.log 2>&1
$PY evaluate.py --model outputs/lfm25-mobile-actions-v6/merged --server http://127.0.0.1:8093 --limit 100 > outputs-v6-gguf-eval.log 2>&1
kill $SERVER
echo "== ALL DONE $(date)"
