#!/usr/bin/env bash
# Run in a disposable checkout. No sudo, installs to the checkout's private venv only.
set -euo pipefail
cd "$(dirname "$0")/../.."
BASE=53793ba893ca399ae56749899d674c384e4a6484
LLAMA=a7a98e0fffed794396b3fbad4dcdbbc184963645
export MODEL="${MODEL:-$HOME/.hermes/cache/models/qwen2.5-0.5b-instruct-q4_0.gguf}"
export BLOODINFER_MODEL="$MODEL"
export PATH="$HOME/.blood/bin:$PATH"
if [[ -z ${BLOOD_CC:-} && -x $HOME/.local/clang18/bin/clang ]]; then
  export BLOOD_CC="$HOME/.local/clang18/bin/clang"
fi
export BLOOD_CPU=native BLOOD_JOBS="${BLOOD_JOBS:-2}" BLOOD_THREADS="${BLOOD_THREADS:-4}"
python3 -c 'import sys; assert sys.version_info >= (3,11)'
for tool in blood git g++ taskset sha256sum "${BLOOD_CC:-clang}"; do command -v "$tool"; done
blood --version | grep -F 'blood 0.0.28 '
git cat-file -e "$BASE^{commit}"
echo "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed  $MODEL" | sha256sum -c -
# Keep build trees outside the Blood source root.
D=$(mktemp -d "${TMPDIR:-/tmp}/bloodinference.XXXXXXXX")
echo "Results in $D"
python3 -m venv "$D/venv"
PY="$D/venv/bin/python"
"$PY" -m pip install 'numpy>=2.3,<3' gguf==0.19.0 threadpoolctl==3.6.0 cmake ninja
export PATH="$D/venv/bin:$PATH"
{
  blood --version
  "${BLOOD_CC:-clang}" --version
  g++ --version
  "$PY" -m pip freeze
  sha256sum *.blood bench/cpu/*.{py,cpp,txt,json}
} >"$D/versions.txt"
blood pkg fetch
blood check
blood lint
BLOOD_NO_VERDICT_CACHE=1 blood test --engine native --release
blood build bloodinfer.main --release --opt 3 -o "$D/bloodinfer"
"$PY" bench/cpu/http_edges.py "$D/bloodinfer" bench/tiny.gguf
"$PY" bench/cpu/stream_check.py "$D/bloodinfer" "$MODEL" --qwen > "$D/stream.json"
"$D/bloodinfer" gen --model "$MODEL" --prompt 'Name three fruits.' --max-new 32 --rep 1 --temp 0 --json --mmap >"$D/mapped.json"
"$PY" -c 'import json,sys; assert json.load(open(sys.argv[1]))["ids"] == json.load(open("bench/cpu/trace.json"))["trace"]' "$D/mapped.json"

# Keep the checkout's CLI intact. Only replace main() in temporary build trees.
mkdir "$D/base" "$D/candidate"
git archive "$BASE" | tar -x -C "$D/base"
cp *.blood package.lock blood-lint.json "$D/candidate/"
for version in base candidate; do
  dir="$D/$version"
  sed '/^pub fn main()/,$d' "$dir/main.blood" > "$dir/entry.tmp"
  if [[ $version == base ]]; then
    tail -n+2 bench/cpu/replay.blood.txt >> "$dir/entry.tmp"
    exe=old
  else
    tail -n+2 bench/cpu/replay.blood.txt | sed 's/std.sys.Host }/std.sys.Host, std.tasks.PoolTasks }/;s/s.step(m, prompt\[i\])/s.advance(m, prompt[i], i + 1 == prompt.len())/' >> "$dir/entry.tmp"
    grep -Fq 's.advance(m,' "$dir/entry.tmp"
    exe=new
  fi
  mv "$dir/entry.tmp" "$dir/main.blood"
  (cd "$dir"; blood build bloodinfer.main --release --opt 3 -o "$D/$exe")
done
git clone --depth 1 --branch b6500 https://github.com/ggml-org/llama.cpp.git "$D/llama"
[[ $(git -C "$D/llama" rev-parse HEAD) = "$LLAMA" ]]
cmake -S "$D/llama" -B "$D/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$D/build" --target llama -j "$BLOOD_JOBS"
g++ -std=c++17 -O3 -I"$D/llama/include" -I"$D/llama/ggml/include" bench/cpu/llama_trace.cpp \
  -L"$D/build/bin" -lllama -o "$D/llama_trace"
export LD_LIBRARY_PATH="$D/build/bin:${LD_LIBRARY_PATH:-}"
read -ra counts <<<"${COUNTS:-1 4 8}"
"$PY" bench/cpu/compare.py "$MODEL" "$D" "$D/results.json" --threads "${counts[@]}" --runs "${RUNS:-3}" 2>"$D/engines.log"
echo "Results in $D/results.json"
