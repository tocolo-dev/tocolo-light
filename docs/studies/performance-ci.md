# Comparing tokenizer performance across CPUs

Run **Paired performance** manually on the default branch, or set the repository variable `ENABLE_PAIRED_PERFORMANCE=true` for a Tuesday run at 09:31 UTC. The [workflow](../../.github/workflows/performance.yml) compares that branch's head with its first parent on separate [GitHub-hosted x86-64 and ARM64 Linux runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners). Both libraries in a pair use one host, one compiler, `ffi,parallel`, two Rayon workers and the candidate's Python ctypes binding. The workflow accepts no arbitrary revision. A weekly run compares only the latest commit with its parent.

## Reproduce locally

Set `BASE` and `CANDIDATE` to two trusted native library paths built with the same features and compiler. From a source checkout, prepare the verified cache once. Skip the fetch loop when working offline with a populated cache.

```sh
mkdir -p target/performance
tool=scripts/verification/compare_performance.py
python3 "$tool" --extended --list-assets >target/performance/models.txt
while IFS= read -r id; do
  python3 scripts/fetch_tokenizer.py "$id" --cache target/verification/assets
done <target/performance/models.txt
export PYTHONPATH=bindings/python RAYON_NUM_THREADS=2
python3 "$tool" "$BASE" "$CANDIDATE" --extended --startup --output target/performance/normal.json
python3 "$tool" "$BASE" "$CANDIDATE" --extended --startup --candidate-first --output target/performance/reversed.json
```

## Interpret the reports

The default suite exercises GPT-4o, Qwen4 35B, Qwen3.8 27B and Claude Opus 5.5 on the same short prompt, mixed languages, code, JSON and concurrent calls. It also compares single-user framing on Qwen4 Max, Qwen3.8 Flash, Claude Haiku 5.5 and Fable 5.2. Two detailed Messages cases cover a long code input on Opus 5.5 and a three-turn English and Korean conversation on Sonnet 5.5. These request checks compare complete local results, including quality and warnings. They do not measure hosted usage.

The extended suite keeps [Qwen2.5-Max](qwen-recount.md) and Qwen3 8B as historical controls. Its repeated nine-word sentence is sensitive to randomized hash table layout. Use natural inputs and multiple processes to weigh a change there. It also adds WordPiece, Unigram, Metaspace BPE and SentencePiece. Short multilingual queries and Korean documentation exercise embedding and speech tokenizers. The query and document cases measure raw text counts, including for speech checkpoints. No audio is decoded. The registry's method and quality identify each actual route. Models can share an algorithm while using different vocabularies, normalization and special tokens.

The two JSON files reverse library loading order. Both retain baseline in column zero. Each row records the workload hash, engine, task, raw text count, operation result, five rounds of twelve paired trials and per-call median and p95 times. Calls include binding overhead. The empty scalar control measures an integer-returning call with minimal tokenizer work. Use it to spot client or scheduling noise. The concurrent case times eight calls on four client threads.

A changed count, method, quality, unit, sampled token total or budget answer fails the check. A slowdown above 3% in at least three quarters of rounds raises an advisory. Reproduce flags across load orders on the same hardware before attributing a slowdown to an engine. Runner models and load vary. Compare each candidate to its paired baseline on that runner.

BPE lookups use randomized hash tables. Every trial on one counter shares its table layout. For a small or inconsistent change, repeat the comparison in fresh processes and run the same test on two separate copies of one library to measure normal variation.

On macOS and Linux, `--startup` launches a fresh interpreter for each engine and library. It records time spent opening the counter and counting the first short query, with peak process RSS before and after. This includes library loading and the interpreter. File system caches can already be warm. One observation per run helps diagnose large changes. Repeat it before drawing conclusions.

## Editing performance

With the current Python wheel installed, run `python3 scripts/verification/recount_speed.py --model gpt-4o --model Qwen/Qwen4-35B-A3B --model claude-opus-5-5 --cache target/verification/assets`. The default document is this checkout’s `src/lib.rs`. Pass `--document` for other UTF-8 files. The script checks the complete count against ordinary counting before reporting paired timings for initial indexing, identical input, middle edits and edits at the end. It includes the cost of passing the whole text over the binding. The first revision and unsupported tokenizers may cost more than an ordinary count.
