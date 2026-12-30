#!/usr/bin/env bash
# Exploratory end-to-end checks of the installed tool, against real Ollama and llama.cpp servers.
# Every step is recorded in out/summary.tsv (name, exit code, what we expected, seconds) and its
# output in out/logs/NAME.log. A failed step doesn't stop the others.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="${OUT:-$REPO/out}"
mkdir -p "$OUT/logs"
SUMMARY="$OUT/summary.tsv"
: >"$SUMMARY"
QT=quanterpretation
M1=qwen3:0.6b
M2=gemma3:270m
PY="uv run --project $REPO --locked python"  # the repo's own environment, for probes
unzip_to() { $PY -m zipfile -e "$1" "$2"; }

# step NAME EXPECT CMD... ; EXPECT is "ok" (exit 0) or "fail" (non-zero, with a clear message)
step() {
  local name=$1 expect=$2
  shift 2
  local start=$SECONDS
  echo "::group::$name"
  echo "\$ $*" >"$OUT/logs/$name.log"
  "$@" >>"$OUT/logs/$name.log" 2>&1
  local code=$?
  cat "$OUT/logs/$name.log"
  echo "::endgroup::"
  local verdict=OK
  if [[ $expect == ok && $code -ne 0 ]] || [[ $expect == fail && $code -eq 0 ]]; then
    verdict=UNEXPECTED
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$code" "$expect" "$((SECONDS - start))" "$verdict" >>"$SUMMARY"
  return 0
}

ollama_up() { curl -fsS http://localhost:11434/api/version >/dev/null 2>&1; }

# --- work in a folder with a space and non-ASCII letters, like a real user's Documents folder
WORK="$RUNNER_TEMP/tést wörk"
mkdir -p "$WORK"
cd "$WORK" || exit 1

step version ok $QT --help
for p in starter developer office analyst support; do step "init-$p" ok $QT init "$p"; done
step init-again fail $QT init starter
cp "$REPO/suites/smoke.yaml" smoke.yaml
step run-missing-suite fail $QT run nope.yaml --all
step db-in-missing-folder fail $QT run starter.yaml --all --db "no/such/folder/x.db"

# --- Ollama not running yet: errors must say how to fix it
step models-no-server fail $QT models
step run-no-server fail $QT run starter.yaml --all

# --- start Ollama
case "$RUNNER_OS" in
  Linux) (curl -fsSL https://ollama.com/install.sh | sh) >"$OUT/logs/install-ollama.log" 2>&1 ;;
  macOS) brew install ollama >"$OUT/logs/install-ollama.log" 2>&1 ;;
  Windows)
    gh release download -R ollama/ollama -p 'ollama-windows-amd64.zip' -D "$RUNNER_TEMP/ollama-dl" \
      >"$OUT/logs/install-ollama.log" 2>&1
    unzip_to "$RUNNER_TEMP/ollama-dl/ollama-windows-amd64.zip" "$RUNNER_TEMP/ollama" \
      >>"$OUT/logs/install-ollama.log" 2>&1
    export PATH="$RUNNER_TEMP/ollama:$PATH"
    ;;
esac
if ! ollama_up; then
  (ollama serve >"$OUT/logs/ollama-serve.log" 2>&1 &)
fi
for _ in $(seq 60); do ollama_up && break; sleep 2; done
step ollama-version ok ollama --version
step pull-m1 ok ollama pull $M1
step pull-m2 ok ollama pull $M2

step models ok $QT models
step db-in-missing-folder-up fail $QT run smoke.yaml --models $M2 --db "no/such/folder/x.db"
step run-unknown-model fail $QT run starter.yaml --models $M1,no-such-model:1b
step run-smoke ok $QT run smoke.yaml --models $M1,$M2 --repeats 1 --no-think
step run-smoke-cached ok $QT run smoke.yaml --models $M1,$M2 --repeats 1 --no-think
step run-starter ok $QT run starter.yaml --models $M1,$M2 --repeats 1 --no-think
step run-developer ok $QT run developer.yaml --models $M1 --no-think
cp "$HERE/unicode.yaml" "ünïcode suite.yaml"
step run-unicode ok $QT run "ünïcode suite.yaml" --models $M1,$M2 --no-think
sed "s/JUDGE_MODEL/$M1/" "$HERE/judge-mini.yaml" >judge-mini.yaml
step run-judge ok $QT run judge-mini.yaml --models $M2 --no-think
step run-think ok $QT run smoke.yaml --models $M1 --repeats 1 --think --no-cache

# Ctrl-C in the middle of a run: partial results are kept and the next run works.
# Job control (set -m) so the background run doesn't start with Ctrl-C ignored.
if [[ $RUNNER_OS != Windows ]]; then
  step interrupt fail bash -c "set -m; $QT run starter.yaml --models $M1 --repeats 2 --no-think --no-cache & pid=\$!; sleep 25; kill -INT \$pid; wait \$pid"
  step after-interrupt ok $QT report --out after-interrupt.html
fi

mkdir -p "rapports ü"
step report ok $QT report --out "rapports ü/report.html"
step report-max-memory ok $QT report --max-memory 0.5 --out report-mem.html
step report-bad-id fail $QT report no-such-run
RUNS=$($PY -c "import sqlite3; print(' '.join(r[0] for r in sqlite3.connect('quanterpretation.db').execute(\"select id from runs where suite_name='smoke' order by rowid limit 2\")))")
step compare ok $QT compare $RUNS
step compare-bad fail $QT compare nope1 nope2

# --- llama.cpp, serving the same model file Ollama downloaded
LC="$RUNNER_TEMP/llamacpp"
mkdir -p "$LC"
case "$RUNNER_OS" in
  Linux) PATTERN='bin-ubuntu-x64\.(zip|tar\.gz)$' ;;
  macOS) PATTERN='bin-macos-arm64\.(zip|tar\.gz)$' ;;
  Windows) PATTERN='bin-win-cpu-x64\.zip$' ;;
esac
# The newest release can be a placeholder, or still building: use the newest with our build.
ASSET="" TAG=""
for t in $(gh release list -R ggml-org/llama.cpp --limit 10 --json tagName -q '.[].tagName'); do
  ASSET=$(gh release view -R ggml-org/llama.cpp "$t" --json assets -q '.assets[].name' | grep -E "$PATTERN" | head -1)
  [[ -n $ASSET ]] && TAG=$t && break
done
echo "llama.cpp asset: $TAG $ASSET" >"$OUT/logs/install-llamacpp.log"
if [[ -n $ASSET ]] && gh release download -R ggml-org/llama.cpp "$TAG" -p "$ASSET" -D "$LC" >>"$OUT/logs/install-llamacpp.log" 2>&1; then
  (cd "$LC" && if [[ $ASSET == *.zip ]]; then unzip_to "$ASSET" .; else tar xzf "$ASSET"; fi)
  chmod -R +x "$LC" 2>/dev/null  # zipfile drops the executable bit
  SERVER=$(find "$LC" -name 'llama-server' -o -name 'llama-server.exe' | head -1)
  GGUF=$(ollama show $M1 --modelfile | sed -n 's/^FROM //p' | head -1)
  echo "server=$SERVER gguf=$GGUF" >>"$OUT/logs/install-llamacpp.log"
  ("$SERVER" -m "$GGUF" --port 8080 -c 4096 >"$OUT/logs/llama-server.log" 2>&1 &)
  for _ in $(seq 60); do curl -fsS http://localhost:8080/health >/dev/null 2>&1 && break; sleep 2; done
  step lc-models ok $QT models --backend llamacpp
  step lc-run-smoke ok $QT run smoke.yaml --backend llamacpp --all --repeats 1 --no-think
  step lc-run-unicode ok $QT run "ünïcode suite.yaml" --backend llamacpp --all --no-think
  step lc-report ok $QT report --out lc-report.html
else
  printf 'llamacpp-setup\t1\tok\t0\tSETUP-FAILED\n' >>"$SUMMARY"
fi

# --- Python-level probes
step probe-env ok $PY "$HERE/probe.py" env
step probe-scorer ok $PY "$HERE/probe.py" scorer
step probe-db ok $PY "$HERE/probe.py" db quanterpretation.db

cp -r ./*.html "rapports ü" quanterpretation.db "$OUT/" 2>/dev/null
echo "=== SUMMARY ($RUNNER_OS) ==="
column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
