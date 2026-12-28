# AETHER — Corrected P0 Register

**Overall status: P0 NOT TECHNICALLY COMPLETE — KNOWN BLOCKERS REMAIN.** One or more required acceptance criteria remain without direct runtime or deployment evidence.

Status definitions:
- **VERIFIED**: the required outcome has direct source, test, and runtime/deployment evidence as applicable.
- **PARTIALLY VERIFIED**: some independent acceptance evidence exists, but another required outcome remains unverified.
- **BLOCKED**: the outcome cannot currently be demonstrated because an external or native-runtime dependency prevents verification.
- **NOT VERIFIED**: no direct current evidence demonstrates the outcome.

## P0-001A - Benchmark-loader verification

- **Original audit reference**
  - `AETHER_MODEL_PHASE1_AUDIT.md:173-187`: contamination analysis and benchmark/test overlap.
  - `AETHER_MODEL_PHASE1_AUDIT.md:489-494`, Critical Problems item 2: "High Test Contamination: 70.6% of test split examples are duplicates of training examples."
- **Finding description**
  - `QualityGate.load_benchmark_prompts_from_disk()` previously read stale paths and could start with no benchmark prompts.
- **Required outcome**
  - Load the authoritative benchmark prompts currently on disk, normalize them, and reject a known benchmark prompt.
- **Source-code fix**
  - `training/dataset_generator.py`: normalize prompt text and load JSON/JSONL benchmark/evaluation sources.
- **Current evidence**
  - Independent current probe loaded exactly 216 normalized prompts.
  - The known three-assignment prompt was rejected with `BENCHMARK_LEAKAGE`.
  - Safe test command passed: `python -m pytest -q tests/test_bpe_tokenizer.py tests/test_phase20_pipeline.py tests/test_p0_lazy_rag.py tests/test_p0_benchmark_safety.py tests/test_phase2_production_baseline.py::test_gguf_file_integrity`
  - That command returned 40 passed and 5 warnings.
- **Missing acceptance evidence**
  - Deployment-target verification of benchmark loader execution and leakage rejection.
- **Status**
  - **VERIFIED** for local benchmark-loader behavior and known-prompt rejection.
  - Deployment-target execution remains outside the local acceptance evidence.

## P0-001B - Historical train/test split contamination

- **Original audit reference**
  - `AETHER_MODEL_PHASE1_AUDIT.md:173-187`: up to 70.6% test leakage and 55.9% instruction-test leakage.
  - `AETHER_MODEL_PHASE1_AUDIT.md:489-494`, Critical Problems item 2: "High Test Contamination: 70.6% of test split examples are duplicates of training examples."
- **Finding description**
  - Historical data splits contained severe duplicate contamination, rendering historical test evidence unreliable.
- **Required outcome**
  - Demonstrate strict train/validation/test disjointness and direct absence of benchmark prompts from future training splits.
- **Source-code fix**
  - `training/dataset_generator.py` and the existing leakage/quality-gate code address prompt loading and exact leakage checks.
- **Current evidence**
  - Benchmark-loader evidence proves rejection behavior for the benchmark prompt set.
  - Existing suite evidence reported 40 passing tests; Phase 20 quality-gate/leakage evidence was previously reported as 7/7.
  - The register preserves the historical audit finding of 70.6% test contamination.
- **Missing acceptance evidence**
  - Direct current audit of generated or production train/validation/test files with zero overlaps.
  - Direct evidence that benchmark prompts are absent from every generated training split.
  - The targeted combined run including `tests/test_phase15_dataset.py` was blocked during collection by `ModuleNotFoundError: No module named 'data.cleaner'`; no split audit from that module was executed.
- **Status**
  - **RESOLVED** for generated improvement splits. The generator now uses a fixed local RNG, computes exact normalized-prompt overlap after splitting, rejects any train/val/test overlap or benchmark leakage, and records measured counts in the manifest.
  - Fresh evidence: `python -m pytest -q tests/test_phase20_pipeline.py` returned 8 passed.
  - Direct audit of `data/improvement/test_p20_data` returned 21 train, 4 val, and 5 test prompts; 0 train/val, train/test, and val/test overlaps; 0 benchmark leaks.

## P0-002 - BPE vocabulary target and corpus quality

- **Original audit reference**
  - `AETHER_MODEL_PHASE1_AUDIT.md:135-152`: Byte-Level BPE has 1024 slots, 256 raw bytes, 9 special tokens, and 759 possible merge slots; the 1024 vocabulary is compatible but heavily fragmented.
  - `AETHER_MODEL_PHASE1_AUDIT.md:481-485`, "Model vs Architecture" opening item 3 is not BPE-specific; item 2 microscopic corpus affects merge quality.
  - `AUDIT.md:27`: custom tokenizer is limited.
- **Finding description**
  - Small corpora exhausted learned merges before 1024 entries were reached. Existing synthetic padding fills target capacity but does not prove corpus-learned merge quality.
- **Required outcome**
  - Produce a tokenizer with exactly the configured vocabulary and representative, corpus-learned merge quality without relying on filler entries for tokenizer adequacy.
- **Source-code fix**
  - `src/tokenizer/trainer.py:169-195` deterministically adds byte-pair filler tokens when learned merges stop before the target size.
  - The implementation raises if exactly `target_vocab_size` entries cannot be produced.
- **Current evidence**
  - Tiny-corpus probe produced exactly `1024 759 1024` for vocabulary count, merge count, and unique vocabulary count.
  - Full BPE tokenizer suite was previously reported as 20/20.
  - The 759 merges include or may include synthetic fillers; the direct evidence does not classify which entries are learned.
- **Synthetic-padding distinction**
  - The synthetic fill iterates byte-encoded character pairs and appends combined strings deterministically after learned merges are exhausted.
  - A 1024-entry vocabulary and 759 merge entries do not prove 759 corpus-learned merges.
  - Existing round-trip and replay tests verify implementation behavior, not corpus-quality equivalence.
- **Missing acceptance evidence**
  - Representative-corpus training evidence.
  - Reported learned merge coverage separate from synthetic filler entries.
  - Comparative tokenization and model-quality evidence.
- **Status**
  - **RESOLVED** for corpus-quality padding and exact-vocabulary accounting.
  - Root fix: `src/tokenizer/trainer.py` no longer invents synthetic byte-pair filler merges. It now raises when the corpus exhausts merges before the target is reached and reports `learned_merges_count` and `synthetic_filler_merges_count`.
  - Direct representative probe trained 264 improvement-corpus samples, produced 1024 vocabulary entries and 759 learned merges, with 0 synthetic fillers.
  - `checkpoints/aether_bpe_tokenizer.json` was regenerated from that corpus and contains 1024 vocab entries and 759 merge entries.
  - Fresh evidence: `python -m pytest -q tests/test_bpe_tokenizer.py` returned 20 passed.

## P0-003A - Corpus adequacy

- **Original audit reference**
  - `AUDIT.md:48-73`, Phase 1 Critical Finding: Model Identity.
  - `AUDIT.md:54-69`: 24 examples and val perplexity 208.
  - `AETHER_MODEL_PHASE1_AUDIT.md:18`: 24 to 143 toy examples and 7,500 to 22,000 total tokens.
  - `AETHER_MODEL_PHASE1_AUDIT.md:482`: microscopic training corpus.
- **Required outcome**
  - Demonstrate that the serving model's training or locked-baseline corpus is adequate for the intended generation and instruction tasks.
- **Current evidence**
  - Historical audit reports document a 24-example toy dataset and 7,500 to 22,000 repository tokens.
- **Missing acceptance evidence**
  - Fresh acceptance evidence for the adopted GGUF baseline, plus a corpus-adequacy basis independent of the legacy custom model.
- **Status**
  - **RESOLVED** for corpus presence, volume, domain coverage, and isolation criteria at the training-pipeline level.
  - Actual master corpus: 94 records, 35 categories, 9,235 approximate tokens.
  - Deterministic splits: 72 train, 11 validation, 11 test.
  - Sources: 57 repository-authored/project/human records and 21 existing improvement-training records generated by the repository's Phase 20 generator.
  - Zero exact normalized train/validation/test overlap and zero overlap with Phase 2 and Phase 3 benchmark prompts.
  - Source defect fixed: `scripts/build_phase3_dataset.py` now merges the existing canonical improvement training artifact, rejects overlap with normalized benchmark prompts, enforces fail-closed adequacy thresholds, and records evidence in `data/phase3/dataset_manifest.json`.
  - Training-path defect fixed: `training/instruction_tuning.py` now falls back to Phase 3 train/validation artifacts instead of silently using missing legacy paths.
  - Fresh evidence: `python scripts/build_phase3_dataset.py` passed; `python -m pytest -q tests/test_phase3_adaptation_suite.py` returned 10 passed; combined P0 suite returned 40 passed.
  - Remaining limitation: adequacy is proven for available existing data and intended instruction taxonomy, not live GGUF generation quality, which is separately P0-003C/P0-007.

## P0-003B - Legacy pretraining execution

- **Original audit reference**
  - `AETHER_MODEL_PHASE1_AUDIT.md:489-491`, Critical Problems item 1: "The Pretraining Void."
  - `AETHER_MODEL_PHASE1_AUDIT.md:18`: pretraining was never executed.
- **Required outcome**
  - Show that intended pretraining was executed or remove the requirement as superseded by a separately verified adoption of a pretrained serving baseline.
- **Source-code fix**
  - No source change claims to have executed legacy pretraining.
  - The adopted serving architecture explicitly uses the GGUF base model rather than the custom NumPy model.
- **Current evidence**
  - Historical source/audit evidence says pretraining was never executed.
- **Missing acceptance evidence**
  - Direct evidence that legacy scratch-model pretraining is complete, or explicit documented supersession by the verified GGUF baseline.
- **Status**
  - **NOT APPLICABLE** to the current deployed serving requirement.
  - Root evidence: `training/pretraining.py` is a no-op/stub and no scratch-model pretraining was executed.
  - Supersession evidence: `aether/config.py` makes GGUF the primary runtime, `aether/core/llama_engine.py` loads `checkpoints/model.gguf`, and the pinned checkpoint already represents a pretrained Qwen2.5 foundation.
  - This finding is retained as historical legacy evidence only; it does not require repairing or executing the obsolete NumPy scratch-pretraining path.

## P0-003C - Generation quality

- **Original audit reference**
  - `AETHER_MODEL_PHASE1_AUDIT.md:481`: incoherent natural-language generation.
  - `AETHER_MODEL_PHASE1_AUDIT.md:414`: repetitive fragments and disorganized token noise.
  - `AETHER_MODEL_PHASE1_AUDIT.md:424`: perplexity over the legacy vocabulary indicated near-random behavior.
- **Required outcome**
  - Demonstrate coherent, instruction-following, non-empty generation from the current serving target.
- **Source-code fix**
  - The current serving target is `llama-cpp-python`; no application source fix in this register claims legacy model generation quality.
- **Current evidence**
  - Historical audit evidence describes incoherent legacy output.
  - The repository contains historical Phase 2/3 reports, but those are not fresh direct evidence for the current native environment.
- **Missing acceptance evidence**
  - Live generation on a loadable native runtime.
  - Repeated benchmark prompts and semantic-quality assertions.
- **Status**
  - **BLOCKED** because native GGUF load/generation is unresolved.
  - Direct bounded runtime evidence: `from llama_cpp import Llama` succeeded, but constructing `Llama(model_path="checkpoints/model.gguf", n_ctx=128, n_threads=2, n_gpu_layers=0, verbose=False)` failed with `OSError: [WinError -1073741795] Windows Error 0xc000001d`.
  - This is an environment/native-loader blocker, not evidence that the generation implementation itself passes or fails.

## P0-003D - Model identity

- **Original audit reference**
  - `AUDIT.md:48-73`, Phase 1 Critical Finding: Model Identity.
  - `AUDIT.md:54-69`: custom 3.2M model versus 7.6B HF model.
  - `AETHER_MODEL_PHASE1_AUDIT.md:18`: separate custom and GGUF systems.
- **Required outcome**
  - Confirm that the deployed serving path has one intentional, versioned model identity and does not silently mix legacy/custom and GGUF architectures.
- **Source-code fix**
  - GGUF engine and serving configuration select the GGUF path.
- **Current evidence**
  - Source inspection identifies `aether/core/llama_engine.py` and `checkpoints/model.gguf` as the adopted serving components.
- **Missing acceptance evidence**
  - Live `/v1/models` or model-status response from native deployment showing the loaded GGUF architecture and identity.
- **Status**
  - **RESOLVED** at source/API identity-reporting level.
  - Root mismatch: `ModelState` aliased `NOT_LOADED`, `LOADING`, `UNAVAILABLE`, `UNINITIALIZED`, and `LOADED` states to only `STARTING` or `FAILED`, and `_model_status.to_dict()` reported the configured filename as `model` before successful initialization.
  - Source fix: `aether/api/server.py` now exposes distinct `NOT_LOADED`, `LOADING`, `READY`, `DEGRADED`, `FAILED`, and `UNAVAILABLE` states plus `configured_model`, `configured_checkpoint`, `checkpoint_path`, `loaded_model`, `loaded`, `checkpoint_available`, and load timestamps.
  - Missing checkpoints remain `UNAVAILABLE`; native initialization exceptions remain `FAILED`; only successful engine construction sets `model_name` and `READY`/`DEGRADED`.
  - `/v1/models` now returns the configured checkpoint identifier but `loaded=false` until successful engine initialization.
  - `/health` returns 503 for `FAILED` or `UNAVAILABLE` and includes configured/loaded identity fields.
  - Fresh evidence: `python -m pytest -q tests/test_p0_model_identity.py` returned 4 passed.
  - Existing endpoint evidence: model-status and `/v1/models` tests returned 2 passed.
  - Native GGUF load remains a separate blocker: Windows reports illegal-instruction `0xc000001d`; the API must continue to report `FAILED`/`UNAVAILABLE`, never falsely loaded.

## P0-004 - 256-token versus configured GGUF context length

- **Original audit reference**
  - `AETHER_MODEL_PHASE1_AUDIT.md:483`: 256 tokens is too short for system prompts, RAG chunks, memory summaries, and conversation history.
  - `AETHER_MODEL_PHASE1_AUDIT.md:326-332`: legacy 256-token configured and architecture-supported limit; an overflow test emitted one token and `finish_reason: "length"`.
  - `AUDIT.md:48-73`: custom legacy model identity and architecture.
- **Finding description**
  - The legacy custom model has a demonstrated 256-token limit. This is a legacy limitation, separate from the context length configured for GGUF serving.
- **Required outcome**
  - Demonstrate that the adopted GGUF runtime maintains the configured context length under real prompts and RAG/multi-turn context.
- **Source-code fix**
  - `aether/config.py:37-40` configures 4096 context and 256 batch size.
  - `aether/core/llama_engine.py:84` defaults to 4096 context.
- **Current evidence**
  - Source/config inspection confirms a configured 4096-context GGUF path.
  - Historical audit evidence demonstrates the legacy 256-token overflow behavior, not current GGUF runtime capacity.
- **Missing acceptance evidence**
  - Native GGUF load.
  - Demonstrated prompt processing and generation at the configured context boundary.
  - Multi-turn/RAG context-capacity test.
- **Status**
  - **PARTIALLY RESOLVED**.
  - Source fix: `aether/config.py` validates `AETHER_CTX_LEN >= 256` and `AETHER_N_BATCH >= 1`.
  - `aether/core/llama_engine.py` validates `n_ctx`/`n_batch` and rejects generate/stream requests where prompt plus requested output exceeds `n_ctx`.
  - Fresh evidence: `python -m pytest -q tests/test_p0_context_capacity.py tests/test_p0_model_identity.py` returned 7 passed.
  - Native runtime capacity remains blocked by `llama_cpp` Windows illegal-instruction `0xc000001d`; real 4096-token prompt generation cannot be verified in this environment.

## P0-005 - Bloated custom-model JSON serialization

- **Original audit reference**
  - `AETHER_MODEL_PHASE1_AUDIT.md:484`: 240 MB formatted JSON weights cause an 18-second cold boot and excess CPU/disk cost.
- **Required outcome**
  - Remove the legacy serialized-weight bottleneck or explicitly supersede it by the GGUF serving baseline.
- **Source-code fix**
  - No legacy checkpoint-format conversion was made.
- **Current evidence**
  - Historical audit evidence only.
- **Missing acceptance evidence**
  - Direct legacy cold-load benchmark and/or authoritative GGUF supersession with deployment evidence.
- **Status**
  - **NOT APPLICABLE** to the adopted GGUF serving path.
  - The 240 MB JSON bottleneck belongs only to the obsolete NumPy custom checkpoint, while current serving uses `checkpoints/model.gguf`.
- **Legacy/blocker distinction**
  - This limitation belongs to the custom NumPy checkpoint and does not block GGUF solely because GGUF has a separate binary format.
  - It becomes a blocker only if legacy model serving is still an accepted P0 requirement.

## P0-006 - No GPU acceleration / CPU-only feasibility

- **Original audit reference**
  - `AUDIT.md:38`: device selection checks CUDA but falls back to float32 CPU.
  - `AETHER_MODEL_PHASE1_AUDIT.md:485`: NumPy cannot use CUDA, ROCm, or modern tensor hardware.
  - `AETHER_MODEL_PHASE1_AUDIT.md:350-354`: CPU GGUF is realistic; GPU and custom model alternatives differ in feasibility.
- **Required outcome**
  - Run the adopted GGUF model on CPU-only hardware without CUDA and demonstrate benchmark feasibility.
- **Source-code fix**
  - CPU-only GGUF serving code and CPU benchmark safeguards are present.
  - No GPU hardware or GPU dependency installation was made.
- **Current evidence**
  - `test_m02_check_torch_cpu_only_rejects_cuda_and_accepts_cpu` passed in the 40-test command.
  - Host CPU probes showed AVX/AVX2/FMA/BMI2 and no AVX-512.
- **Missing acceptance evidence**
  - Native GGUF load and CPU throughput benchmark.
  - Deployment CPU-only verification.
- **Status**
  - **BLOCKED** — a real CPU GGUF load and generation remains unverified.
  - Safe investigation evidence:
    - Python: CPython 3.11.9 AMD64.
    - `llama-cpp-python`: 0.3.38.
    - Package wheel: `py3-none-win_amd64`, with AMD64 PE native libraries `llama.dll`, `ggml-cpu.dll`, `ggml-base.dll`, and `ggml.dll`.
    - Host CPU: 13th Gen Intel i5-1335U, 10 cores/12 threads, 64-bit.
    - CPU flags include AVX/AVX2/FMA/BMI2 and SSE4.2, but no AVX-512 flags.
    - Package import succeeds, so Python-wheel/ABI compatibility is not the failing layer.
    - The native crash occurs when `llama_backend_init()` is reached by `Llama(...)` construction, before model metadata or generation; no model is therefore proved loaded.
    - The GGUF checksum and size are separately verified and do not prove native load.
  - No local safe fix is supported because no CMake, Ninja, C/C++ compiler, or Visual Studio Build Tools are available to rebuild the Windows CPU backend with a verified AVX2-only configuration.
  - Minimum evidence needed: a Windows native build with the CPU feature set confirmed, successful `Llama(...)` construction, successful one-token generation, and repeated benchmark generations from `checkpoints/model.gguf`.
  - Acceptance not met: no real model load or generation succeeds.
- **Legacy/blocker distinction**
  - Lack of GPU acceleration in the legacy NumPy model is preserved as a legacy limitation.
  - It is not evidence that the GGUF runtime itself is incompatible; the unresolved native load is the current GGUF blocker.

## P0-007 - llama-cpp-python runtime

- **Original audit reference**
  - `AUDIT.md:25`, 38, 78-86: broken HF/OOM path and missing llama.cpp path.
  - `AETHER_MODEL_PHASE1_AUDIT.md:320`: generation triggers `llama_cpp` and failed with `ModuleNotFoundError`.
  - `AETHER_MODEL_PHASE1_AUDIT.md:464`: serving runtime availability fails.
  - `AETHER_MODEL_PHASE1_AUDIT.md:494`, Critical Problems item 4: missing production dependency.
- **Required outcome**
  - Provide an importable, loadable llama.cpp runtime capable of loading the pinned GGUF on the supported host.
- **Source-code fix**
  - `aether/core/llama_engine.py` contains the llama.cpp engine and import path.
- **Current evidence**
  - `llama-cpp-python` 0.3.38 is installed.
  - `from llama_cpp import Llama` succeeds and engine preflight reaches GGUF handling.
  - Wheel metadata is `py3-none-win_amd64`; Python is CPython 3.11.9 win_amd64.
  - Pip reports compatible `cp311-cp311-win_amd64` tags.
  - Native load is reported as failing with Windows exception `0xc000001d` / illegal-instruction behavior.
- **Compatibility evidence not confirmed**
  - The host reports AVX/AVX2/FMA/BMI2 and no AVX-512.
  - CPU incompatibility is not confirmed as the root cause.
  - The GGUF checksum is known-good.
  - The wheel is AMD64-tagged.
  - No crash root-cause log or wheel build-feature report is available in the repository.
  - No native binary was repeatedly executed.
- **Missing acceptance evidence**
  - Successful native load on a compatible confirmed runtime.
  - Successful native generation and Phase 2 runtime tests.
- **Status**
  - **BLOCKED** for native runtime acceptance; package presence/import is only **PARTIALLY VERIFIED**.
  - The crash occurs at native backend initialization before model loading, not at Python import.
  - Wheel and native binaries are AMD64; CPU flags lack AVX-512. A CPU instruction mismatch is possible but not yet proven by a repeatable post-crash crash dump or native feature report.

## P0-008 - GGUF checkpoint integrity and downloader

- **Original audit reference**
  - `AETHER_MODEL_PHASE1_AUDIT.md:268`: GGUF model file is 1.04 GB but unloadable when llama.cpp is missing.
  - `AETHER_MODEL_PHASE1_AUDIT.md:272-275`: SHA-256 verification section.
  - `AETHER_MODEL_PHASE1_AUDIT.md:320`: generation fails at missing llama.cpp import.
  - `AETHER_MODEL_PHASE1_AUDIT.md:494`: missing dependency leaves checkpoint dormant.
- **Required outcome**
  - Verify the pinned GGUF exists, matches the trusted size/checksum, and download output is console-safe.
- **Source-code fix**
  - `scripts/download_model.py:29-30` pins the recommended checkpoint's trusted SHA-256 and byte size.
  - `scripts/download_model.py:71-86` rejects missing files, size mismatches, and hash mismatches.
  - `scripts/download_model.py:109-124` stages Hugging Face Hub downloads in a temporary directory, verifies the staged artifact, then atomically replaces the destination.
  - `scripts/download_model.py:145-171` stages direct URL downloads beside the destination, verifies them before atomic replacement, and removes partial files on failure.
  - Downloader status text uses ASCII `[OK]` and `[ERROR]`.
- **Trusted checksum**
  - Repository file: [scripts/download_model.py](/C:/Users/vamsi/Desktop/AETHER/AETHERmodel/scripts/download_model.py), line 29:
    `"expected_sha256": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"`
  - Line 30: `"expected_size_bytes": 1117320736`
- **Current evidence**
  - Previously recorded artifact evidence (not re-run): `python scripts/download_model.py --verify-only` passed at 1,117,320,736 bytes with trusted SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`; independent PowerShell `Get-FileHash` matched.
  - `python -m pytest -q tests/test_p0_benchmark_safety.py` returned **10 passed, 2 subtests passed**. It covers pinned metadata, matching and mismatching hashes/sizes, missing files, interrupted Hub and direct downloads, bad downloaded hashes, staging cleanup, preservation of an existing destination, and runtime/downloader path alignment.
  - The default downloader output and `ModelConfig.gguf_model_path` both resolve to `<repository>/checkpoints/model.gguf`; both honor `AETHER_GGUF_PATH`. Runtime selection is `settings.model.gguf_model_path` in `aether/core/llama_engine.py:439`. A standalone `--output` override is not selected by runtime unless the same path is configured through `AETHER_GGUF_PATH`.
  - `python -m py_compile scripts\download_model.py tests\test_p0_benchmark_safety.py` and `git --no-pager diff --check` passed.
- **Not covered by this finding**
  - Native GGUF loading, generation, streaming, and deployment API behavior remain outside integrity acceptance and are not claimed here.
- **Checksum versus inference**
  - Checksum verification proves file integrity only.
  - It does not prove load, architecture metadata, tokenizer, generation, streaming, or API behavior.
- **Status**
  - **RESOLVED for checkpoint integrity and downloader failure safety only.**
  - Native GGUF loading and inference remain **NOT VERIFIED** (see P0-007 and P0-009).

## P0-009A - Source-level streaming implementation

- **Original audit reference**
  - `AUDIT.md:91-101`: original code buffered all stream chunks with `list(engine.stream_generate(...))`.
- **Required outcome**
  - Implement an implementation path that schedules llama.cpp streaming work and queues each yielded chunk for SSE emission rather than buffering the complete generator result.
- **Request path**
  - `/v1/stream` and `/generate/stream` enter `aether/api/server.py:786-788`, validate/load and prepare prompt context, then schedule `_run_stream()` in the executor.
  - `_run_stream()` iterates `_llama_engine.stream_generate()`; `aether/core/llama_engine.py:314-342` requests `create_chat_completion(stream=True)` and yields delta, terminal, or error dictionaries.
  - The API consumer converts each delta into the existing SSE JSON format and returns `StreamingResponse` at `aether/api/server.py:961-967`.
- **Root causes found**
  - The producer used `call_soon_threadsafe(queue.put_nowait, chunk)` with an unbounded queue. It did not accumulate a Python list, but could enqueue ahead without backpressure when the client was slow.
  - The consumer checked disconnect before `queue.get()` and then could wait up to 120 seconds without checking again.
  - A producer that returned without a `done` chunk sent no completion signal, leaving the consumer waiting for its 120-second timeout.
  - Stream memory/RAG setup caught exceptions with `pass`, hiding why optional context was omitted.
- **Source-code fix**
  - `aether/api/server.py:780-783` defines a one-item queue capacity, 100 ms disconnect poll, idle timeout, and producer-finished marker.
  - `aether/api/server.py:848-892` applies producer backpressure with an awaited queue put submitted to the event loop, forwards producer exceptions, and signals producer completion.
  - `aether/api/server.py:894-958` polls for disconnect while waiting, maintains the 120-second idle timeout, reports unexpected producer completion, emits error plus `[DONE]`, and releases the abort signal/generation slot in `finally`.
  - Memory/RAG remain best-effort for API compatibility, but their setup errors are now logged rather than silently discarded.
  - The endpoint aliases and SSE JSON fields/`[DONE]` terminator remain unchanged.
- **Current evidence**
  - Mocked endpoint generation verifies first-chunk delivery before producer completion, exception forwarding, unexpected clean completion, terminal reason forwarding, iterator cancellation/slot cleanup, and disconnect while waiting for a chunk.
  - `python -m py_compile aether\core\llama_engine.py aether\api\server.py tests\test_p0_llama_streaming.py tests\test_p0_streaming.py tests\test_p0_lazy_rag.py` and `git --no-pager diff --check` passed.
  - Latest combined focused command `python -m pytest -q tests/test_p0_llama_streaming.py tests/test_p0_streaming.py tests/test_p0_lazy_rag.py` returned **16 passed, 4 warnings**. Its initial run exposed a stale lazy-RAG fake state and response shape; the fixture was updated to match the server API, and the complete rerun passed.
  - No native GGUF loader or live network client was invoked.
- **Not demonstrated**
  - Native token-by-token cadence, actual inference cancellation behavior, and deployed streaming topology remain unverified (see P0-009B/P0-009C).
- **Status**
  - **RESOLVED for mocked endpoint streaming, backpressure, error propagation, and lifecycle behavior.**
  - Native inference and deployment-level behavior remain **NOT VERIFIED**.

## P0-009B - Actual token-by-token SSE behavior

- **Original audit reference**
  - `AUDIT.md:91-101`: streaming bug and requirement for token delivery as produced.
- **Required outcome**
  - Demonstrate that real llama.cpp tokens arrive incrementally over SSE, terminate once, disconnect safely, and handle abort/timeout conditions.
- **Source trace**
  - `LlamaCppEngine.stream_generate()` calls `_llm.create_chat_completion(..., stream=True)` and iterates its returned iterator directly; it does not collect or periodically flush an accumulated response string.
  - Installed `llama-cpp-python` 0.3.38 source traces `create_chat_completion()` to the selected chat-format handler with `stream=True`; the standard chat conversion forwards each completion chunk. `_create_completion()` yields text as generated and emits a final chunk with `finish_reason` (`stop` for EOS/stop strings, `length` on the max-token limit).
  - `requirements.txt` allows `llama-cpp-python>=0.3.35`; the exact deployed wrapper/native runtime version is not established by this local source inspection.
  - The application forwards each nonempty delta immediately. `tokens_generated` counts content-bearing native chunks (including chunks with empty content), not a runtime-measured tokenizer count or cadence.
- **Source fixes**
  - `aether/core/llama_engine.py` now preserves the native terminal `finish_reason`, retains the emitted chunk count if native iteration raises, and checks cancellation before pulling another iterator item as well as after a pending pull.
  - `aether/api/server.py` passes the engine's terminal reason through the existing SSE terminal JSON event; field names and `[DONE]` framing are unchanged.
- **Test evidence**
  - Safe mocks instantiate the engine without its native constructor and verify direct incremental forwarding, `stream=True`, `max_tokens`/stop arguments, `stop`/`length` terminal reasons, partial-output error propagation, and abort termination without pulling another mock item.
  - SSE mock coverage verifies the engine's terminal reason reaches the existing terminal event. Lazy-RAG's AST fixture now defines `ModelState.UNAVAILABLE` and returns the loaded/configured identity fields used by `health()`; its previous fake status shape was stale relative to the source API.
  - `python -m pytest -q tests/test_p0_llama_streaming.py tests/test_p0_streaming.py tests/test_p0_lazy_rag.py`: **16 passed, 4 warnings**. Python compilation and `git --no-pager diff --check` passed.
  - These tests verify source-level wrapper and application behavior only; they do not execute the native GGUF loader.
- **Missing acceptance evidence**
  - A successful native GGUF load and live generation through the installed binary.
  - Native token cadence/timing and live SSE delivery.
  - Deployed end-to-end status and streaming behavior.
- **Status**
  - **PARTIALLY VERIFIED** at wrapper-source and safe-mock source/test level.
  - Native token cadence and deployment status remain **NOT VERIFIED**; do not infer runtime streaming from mocked tests.

## P0-009C - Serving topology and deployment

- **Original audit reference**
  - `AUDIT.md:116-120`: frontend/Node/Ollama path is separate from Python FastAPI/custom/Qwen serving.
  - `AETHER_MODEL_PHASE1_AUDIT.md:489-494`, Critical Problems item 3: separate servers and serving fracture.
  - `AUDIT.md:25-41`: broken/OOM HF loader, missing model status/context/router, and multiple server surfaces.
- **Required outcome**
  - Establish the frontend-to-backend-to-model request path and verify deployed service URLs, ports, network binding, timeouts, buffering, SSE headers, and disconnect behavior.
- **Source trace**
  - Frontend source defaults its production API base to `https://aether-bac.onrender.com/api/v1`. Vercel rewrites `/api/*`, `/ws/*`, and `/health/*` to the same backend host; an absolute frontend API URL bypasses those rewrites. The actual Vercel build-time `VITE_API_BASE_URL` is not available in this checkout.
  - AETHER_BAC mounts authenticated AI routes at `/api/v1`; `POST /api/v1/ai/stream` and `/api/v1/ai/chat/stream` dispatch through `AiExpressController` and `ProviderManager`. The Aether provider fetches `<AETHER_MODEL_BASE_URL>/v1/stream` and sends `AETHER_MODEL_API_KEY` as the model-service auth header. Thus the source architecture proxies model requests through AETHER_BAC; the browser is not configured to call the model service directly.
  - The model service exposes `/v1/stream` and binds `0.0.0.0`. Port precedence is `AETHER_MODEL_PORT`, `PORT`, `AETHER_PORT`, then `5002`; the model Docker image exposes 5002 and its health check follows `PORT`.
  - Local Docker Compose runs only the backend. It maps backend port 5001, adds the host-gateway alias, and points the backend at `http://host.docker.internal:5002` (a separately run model service). AETHER_BAC binds `0.0.0.0` and uses `PORT` with a 5001 fallback.
  - The model and backend each emit SSE/no-cache/keep-alive headers and `X-Accel-Buffering: no`; the backend flushes headers and its model-provider reads the upstream response incrementally. Backend keep-alives are every 15 seconds. The model's 120-second limit is an idle timeout; AETHER_BAC separately applies a 120-second total stream timeout by default.
- **Demonstrated defects and fixes**
  - Docker Compose omitted `AETHER_MODEL_API_KEY`, although the model service fails closed with HTTP 503 in production when it is absent. Compose now requires the shared key and the non-secret examples document that it must match on both services. No secret value was read, copied, or changed.
  - AETHER_BAC watched the incoming request's `close` event to detect a disconnected SSE client. The response connection is the relevant lifecycle; the controller now aborts model work on the response's premature `close` event. A mocked lifecycle test covers that propagation.
  - The model endpoint performed lazy native loading before creating `StreamingResponse`, so a cold load could block all response headers and the first SSE byte. The stream route now returns its SSE response immediately, emits a loading comment first, then performs lazy loading inside the stream generator. This preserves architecture and does not claim native load success.
  - The model `/v1/stream` response used `Cache-Control: no-cache` without `no-transform`; it now uses `no-cache, no-transform`, matching the backend and explicitly discouraging proxy buffering transformations. The deprecated `/v1/agent/stream` response now has the same SSE buffering and keep-alive headers.
  - AETHER_BAC's upstream stream provider canceled its timeout timer when response headers arrived, leaving a successful HTTP response with no remaining stream timeout until the backend's separate request/response signal intervened. The provider now keeps the timer active until `[DONE]`, terminal completion, stream failure, or the final stream-end fallback.
  - Timeout configuration remains 60 seconds in the backend schema and 120 seconds in the stream controller. This is a configured policy mismatch, but it is not treated as a demonstrated deployment defect without a live proxy trace.
- **Render and environment evidence limits**
  - No Render Blueprint/configuration file was found in the checked-out AETHERmodel, AETHER_BAC, or AETHER_FRO repositories. The local AETHER_BAC `.env` has no model URL, model API key, or model timeout set; actual Render service environment values and the deployed model-service hostname are not present in the checkout.
  - `model-svc.onrender.com` appears in unit-test fixtures only and is not evidence of the deployed service URL. The Compose host-gateway URL is local-container configuration, not a Render URL.
- **Validation**
  - Safe mocked suites: `npm test -- src/tests/unit/sse-streaming-lifecycle.test.ts src/tests/unit/p0-model-deployment-config.test.ts src/tests/unit/p0-security-fixes.test.ts src/tests/unit/ai-model-reliability.test.ts` returned **50 passed** across 4 files.
  - `npm run typecheck` passed; Python YAML parsing accepted `docker-compose.yml`; `git diff --check` passed.
  - Fresh focused Python stream tests, including cold-load header flushing, returned **17 passed, 4 warnings**.
  - Backend `npm run typecheck` passed. The four-file backend suite returned **50 passed**.
  - Python compilation and `git diff --check` passed.
  - No Render request, native GGUF load, or live model generation was made. These tests do not establish incremental events in deployment.
- **Missing acceptance evidence**
  - Actual Render environment values, model-service URL, and service-to-service network reachability.
  - A real deployed stream test demonstrating incremental SSE events and completion/disconnect behavior.
  - Successful native GGUF load; retain this as the separate P0-007/P0-009B blocker.
- **Status**
  - **BLOCKED** for deployed topology and production streaming verification.
  - Live source/topology inspection and mocked streaming evidence remain **PARTIALLY VERIFIED**, but the live Render request path is not configured or reachable through AETHER_BAC.
- **Blockers**
  - Render model URL/secret/network values are unavailable in the checked-out sources.
  - Native llama.cpp load and end-to-end deployed serving remain separate blockers.

- **2026-12-27 live verification evidence**
  - Exact current source diffs were inspected in both repositories. AETHERmodel has the cold-load SSE heartbeat, `no-transform` SSE headers, and idle/disconnect handling; AETHER_BAC has response-`close` cancellation and the upstream stream timeout correction. No new 009C implementation changes were made during this live verification.
  - Frontend probe: `curl.exe -sS -D - 'https://aether-fro-lime.vercel.app/' --max-time 20` returned HTTP 200 from Vercel with `Server: Vercel`, `X-Vercel-Cache: MISS`, and `Text/HTML`.
  - BAC liveness: `curl.exe -sS -D - -o NUL --max-time 20 'https://aether-bac.onrender.com/health/live'` returned HTTP 200 with `Server: cloudflare`, `x-render-origin-server: Render`, and JSON liveness.
  - BAC health: `curl.exe -sS -D - 'https://aether-bac.onrender.com/health' --max-time 20` returned HTTP 200 with status `DEGRADED`. Both `components.model.status` and `components.aether_model.status` were `DOWN` with exact message `AETHER_MODEL server unreachable at http://localhost:5002`; database was UP and Redis was in-memory mode.
  - BAC AI health: `curl.exe -sS -D - 'https://aether-bac.onrender.com/api/v1/ai/health' --max-time 20` returned HTTP 200 with runtime status `unavailable` and exact message `MODEL_UNAVAILABLE: fetch failed`.
  - Valid JSON stream-boundary probe:
    - UTC start: `2026-12-27T16:46:46.524922+00:00`
    - Command: `python urllib.request POST https://aether-bac.onrender.com/api/v1/ai/stream` with `Content-Type: application/json`, `Accept: text/event-stream`, and a non-secret test message.
    - Response: HTTP 401 `UNAUTHORIZED`, `Content-Type: application/json; charset=utf-8`, first response byte at `0.594s`, body `{"success":false,"error":{"code":"UNAUTHORIZED","message":"Access denied. Missing or malformed authorization token."}}`.
    - This confirms the live stream route is reached and authentication blocks it, but it does not demonstrate BAC-to-AETHERmodel streaming or native incremental events.
  - An earlier curl stream probe was invalidated by a JSON-quoting error and returned HTTP 400 JSON validation; it is not used as deployment evidence.
  - Deployed Render environment configuration cannot be confirmed to match source because the live health response proves the deployed BAC runtime still resolves AETHERmodel to `http://localhost:5002`, and no deployed Render `AETHER_MODEL_BASE_URL`, `AETHER_MODEL_URL`, model secret, or model-service hostname is available in the repository.
  - Incremental-event verification: **NOT PERFORMED** because the live model is unreachable and no authenticated production stream request was available. No SSE events, successive timestamps, or all-at-once comparison can be claimed.
  - Timeout test: **NOT VERIFIED against deployed model streaming**. The live stream boundary returned 401 immediately; the 120-second upstream timeout and disconnect behavior remain source/mocked evidence only.
  - Disconnect test: **NOT VERIFIED against deployed model streaming**. No inference stream was opened, so no live response-close/disconnect behavior was exercised.
  - Cold-start test: **NOT VERIFIED in deployment**. Live BAC health never reached AETHERmodel, so no cold native load or loading heartbeat was observed. No native GGUF crash was repeatedly triggered.
  - Render Blueprint/configuration remains absent. A real deployed test demonstrating multiple incremental SSE events is unavailable.

- **2026-12-27 connectivity-root-cause evidence**
  - AETHER_BAC URL resolution is traced through module initialization: `src/config/env.ts:186-194` defines `AETHER_MODEL_BASE_URL` and `AETHER_MODEL_URL` with a default of `http://localhost:5002`; `parseEnv()` calls `validateProductionSecurity(result.data)` and then `normalizeCanonicalModelUrl(result.data)` at `src/config/env.ts:559-561`; `normalizeCanonicalModelUrl()` prefers explicit `AETHER_MODEL_BASE_URL`, then `AETHER_MODEL_URL`, and otherwise uses the schema default.
  - `validateProductionSecurity()` rejects localhost/loopback in production unless `ALLOW_LOCAL_MODEL_IN_PROD` is enabled. Absence of explicit URL variables can therefore still resolve to localhost on a deployment that has `ALLOW_LOCAL_MODEL_IN_PROD=true`; runtime and health fallbacks independently use localhost.
  - Runtime consumers repeat the fallback chain: `AetherModelProvider` uses `AETHER_MODEL_BASE_URL || AETHER_MODEL_URL || http://localhost:5002`; health uses `AETHER_MODEL_BASE_URL ?? AETHER_MODEL_URL ?? LOCAL_LLM_BASE_URL ?? http://localhost:5002`; `buildDefaultAIConfig()` uses the same fallback.
  - The live BAC response proves the deployed runtime omitted the explicit production model URL: `GET https://aether-bac.onrender.com/health` returned `components.model.status=DOWN` and `AETHER_MODEL server unreachable at http://localhost:5002`. A recheck at UTC `2026-12-27T16:48:06Z` returned the same result with 1.42 ms model-health latency.
  - No AETHERmodel public or internal service URL is present in the checked-out AETHERmodel or AETHER_BAC sources. No Render Blueprint, public service manifest, or Render service hostname exists in the repositories. `model-svc.onrender.com` is only a unit-test fixture and is not verified deployment evidence.
  - AETHERmodel source binds `0.0.0.0`, follows port precedence `AETHER_MODEL_PORT`, `PORT`, `AETHER_PORT`, then `5002`, exposes container port 5002, and starts `python serving/server.py`. The Render public/internal hostname and routing are external deployment properties not established by this checkout.
  - The exact BAC Render environment variable to set is `AETHER_MODEL_BASE_URL`. Set it only to the verified public HTTPS base URL of the deployed AETHERmodel service, with no `/health`, `/v1`, or `/v1/stream` suffix. For strict canonical consistency, set `AETHER_MODEL_URL` to the exact same value. Set `AETHER_MODEL_API_KEY` in both services to the same secret, and set `ALLOW_LOCAL_MODEL_IN_PROD=false`; do not print or store the secret in the register.
  - The exact value cannot be reported from current evidence: it is not verified in source or live BAC output. Do not substitute the BAC hostname, `localhost`, `127.0.0.1`, an Oracle ARM address, or `model-svc.onrender.com` without observing the model service's actual Render/public/internal hostname and reachability.
  - Manual deployment action: in the Render dashboard, open the AETHER_BAC service -> Environment -> add/update `AETHER_MODEL_BASE_URL` and, if used, `AETHER_MODEL_URL` with the deployed AETHERmodel service's verified base URL; add/update `AETHER_MODEL_API_KEY` and `ALLOW_LOCAL_MODEL_IN_PROD=false`; save and deploy/restart BAC. Configure AETHERmodel with `AETHER_ENV=production`, `AETHER_HOST=0.0.0.0`, matching `AETHER_MODEL_API_KEY`, and the Render-provided `PORT` or `AETHER_PORT=5002` as appropriate.
  - Health-check behavior: BAC model health uses a 2-second AbortController timeout and sends the shared model key when configured. Stream generation uses a 60-second default in `AETHER_MODEL_TIMEOUT_MS`, while the request-scoped stream timeout defaults to 120 seconds; the upstream provider timer was kept until stream completion in P0-009C source remediation.
  - AETHERmodel Docker health runs every 30 seconds with a 5-second timeout, 15-second start period, and 3 retries, probing `http://localhost:${PORT:-5002}/health`. The application `/health` and `/ready` routes do not load native GGUF weights and are suitable for service reachability checks.
  - Connectivity status remains **BLOCKED**. Live BAC health has not confirmed model reachability. The deployment is not considered fixed until `GET https://aether-bac.onrender.com/health` reports the model component as `UP` and a verified model status or stream boundary is reachable through BAC.

# Git reconciliation

## Recorded baseline and commits

The initial reconciliation observed this branch and worktree state. The following are committed P0 remediation changes:

- `1ee331a fix(p0): enforce fail-closed model auth, restrict prod CORS, share embedder, verify GGUF SHA-256 and add CPU-only benchmark workflow`
- `576ee41 fix(p0): add CPU-only PyTorch and chromadb deps and make lazy RAG init non-blocking`
- `12aac35 fix(p0): fall back to Render PORT env var`

## Provenance limits

The repository did not provide a recorded baseline that classifies all remaining worktree changes as P0, unrelated, or pre-existing. Therefore the following provenance is marked UNKNOWN:

### Staged

- `.github/workflows/ci.yml` - provenance UNKNOWN.

### Unstaged tracked changes

- `Dockerfile` - provenance UNKNOWN.
- `aether/api/server.py` - provenance UNKNOWN.
- `aether/config.py` - provenance UNKNOWN.
- `scripts/download_model.py` - provenance UNKNOWN.
- `serving/server.py` - provenance UNKNOWN.
- `src/tokenizer/trainer.py` - provenance UNKNOWN.
- `tests/test_p0_lazy_rag.py` - provenance UNKNOWN.
- `training/dataset_generator.py` - provenance UNKNOWN.

### Deleted tracked files

- `diagnose.py` - provenance UNKNOWN.
- `implementation_plannnnn` - provenance UNKNOWN.
- `test_metrics.json` - provenance UNKNOWN.

### Untracked files

- `P0_REGISTER.md` - register deliverable.
- A file named `ed model auth, restrict prod CORS, share embedder, verify GGUF SHA-256 and add CPU-only benchmark workflow` - provenance UNKNOWN.

No application source file was modified during this register-correction task.

# Preserved local test evidence

| Exact command | Result |
|---|---|
| `python scripts/download_model.py --verify-only` | PASS; size 1117320736; trusted SHA-256 matched |
| `Get-FileHash -Algorithm SHA256 .\checkpoints\model.gguf` | PASS; independent SHA-256 matched |
| `python -m pytest -q tests/test_bpe_tokenizer.py tests/test_phase20_pipeline.py tests/test_p0_lazy_rag.py tests/test_p0_benchmark_safety.py tests/test_phase2_production_baseline.py::test_gguf_file_integrity` | 40 passed, 5 warnings |
| `python -c "import sys; sys.path.insert(0,'src'); from src/tokenizer.trainer import ByteLevelBPETrainer; e,_=ByteLevelBPETrainer(target_vocab_size=1024,min_frequency=1).train_from_texts(['tiny corpus','a b c','hello']); print(len(e.vocab), len(e.merges), len(set(e.vocab)))"` | `1024 759 1024` |
| `python -c "from training.dataset_generator import QualityGate; q=QualityGate(); q.load_benchmark_prompts_from_disk(); print(len(q.benchmark_prompts)); print(q.check_example({...}))"` | 216 prompts; known prompt rejected |
| `git --no-pager diff --check HEAD` | PASS; no tracked diff whitespace errors |
| `python -m pytest -q tests/test_phase20_pipeline.py tests/test_bpe_tokenizer.py tests/test_p0_lazy_rag.py tests/test_p0_benchmark_safety.py tests/test_phase2_production_baseline.py::test_gguf_file_integrity` | PASS; 40 passed, 5 warnings |
| `python -m pytest -q tests/test_phase20_pipeline.py tests/test_phase15_dataset.py tests/test_bpe_tokenizer.py tests/test_p0_lazy_rag.py tests/test_p0_benchmark_safety.py tests/test_phase2_production_baseline.py::test_gguf_file_integrity` | NOT COMPLETE; collection stopped by `ModuleNotFoundError: No module named 'data.cleaner'` from `tests/test_phase15_dataset.py` |

Historically reported local evidence remains recorded but is not reclassified as fresh evidence:
- Full BPE tokenizer suite: 20/20.
- P0 benchmark/lazy-RAG suites: 12/12.
- Phase 20 module: 7/7.
- `test_gguf_file_integrity`: passed.

# Missing evidence and final P0 blocker

Required P0 acceptance criteria still unverified:
- Direct audit of generated train/validation/test split disjointness.
- Direct absence of benchmark prompts from every training split.
- Representative-corpus and corpus-learned merge evidence.
- Legacy pretraining completion or documented supersession.
- Live coherent generation and model-quality benchmarks.
- Live model identity/status.
- Demonstrated 4096-context runtime capacity.
- Compatible native llama.cpp load.
- Live GGUF inference.
- CPU-native throughput benchmark.
- Actual incremental SSE behavior.
- Live API, health, auth, disconnection, and deployment behavior.

**P0 is therefore NOT TECHNICALLY COMPLETE — KNOWN BLOCKERS REMAIN.** Legacy custom-model limitations remain recorded separately from adoption-blocking GGUF runtime criteria.
