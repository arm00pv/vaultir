# VaultIR (`v0.5.0`) — Score-Calibrated Hybrid Vector (4×-Unrolled `int8`) + BM25 + Auto-Triple Temporal Graph-RAG + MRL (Native Blood)

[![CI](https://github.com/arm00pv/vaultir/actions/workflows/ci.yml/badge.svg)](https://github.com/arm00pv/vaultir/actions/workflows/ci.yml)
[![Language: Blood](https://img.shields.io/badge/language-Blood%20v0.0.24-dc2626.svg)](https://blood-lang.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**VaultIR** is Pillar #2 of the native Blood AI agent infrastructure stack alongside **[`ZapD`](https://github.com/arm00pv/zapd)**, **[`CageMCP`](https://github.com/arm00pv/cagemcp)**, **[`BloodTok`](https://github.com/arm00pv/bloodtok)**, and **[`PulseNet`](https://github.com/arm00pv/pulsenet)** (`Pulse-Embed-v2.2`).

## What's New in `v0.5.0`
- **Zero-Float Integer-Scaled Score-Calibrated Hybrid Fusion (`src/engine.blood`):** Upgrades pure RRF by fusing rank-robust RRF (`k=60`) with exact integer-scaled BM25 min-max normalization + positive neural cosine margin (`[0..1000]`) — delivering **`+3.27` NDCG@10 on Official BEIR SciFact (`58.24` = `94.5%` of `137M` `nomic-embed-text`!)** and **`29.26` on Official BEIR NFCorpus (`88.7%` of `137M` `nomic-embed-text`!)** paired with `Pulse-Embed-v2.2` (`23.08 MiB`, zero pre-training!).

## What's New in `v0.4.0`
- **Automatic Zero-Regex `(Subject, Predicate, Object)` Knowledge-Graph Triple Extraction (`src/engine.blood`):** Every `upsert` automatically extracts typed relational triples (`uses`, `depends_on`, `runs_on`, `connects_to`, `owns`, `created`, `replaces`, `supports`, `manages`, `builds`) into the temporal graph — enabling instant 2–4 hop Graph-RAG discovery without manual tagging or LLM extraction!
- **Matryoshka MRL Embedding Client (`--embed-dimensions`, `src/embed_client.blood`):** Requests `128 / 256 / 384 / 512 / 768`-D vectors natively from **`PulseNet v1.1.0`** (`:8796/api/embed`) and quantizes to symmetric `int8` (`12×` smaller than `768-D FP32`!).
- **4×-Unrolled Pure-Blood `int8` Cosine Kernel (`src/vector.blood`):** Zero C, zero `std.Unsafe`, formally verified via `pkg/verify` — fused with `Pulse-Embed-v1.1` RRF to reach **`51.96` `NDCG@10` (`68.9%` `R@10`) on Official BEIR SciFact** (`84.3%` of `137M` `nomic-embed-text` at `15.1×` smaller footprint!).

## What's New in `v0.3.0`
- **Typed Temporal Knowledge-Graph Triples & Multi-Hop BFS Graph-RAG (`src/engine.blood`):** Store & query `(subject, predicate, object, timestamp_secs, weight_milli)` edges (`POST /v1/graph/add`, `POST /v1/graph/query` with 1–4 hop BFS traversal) + automatic zero-regex `(Subject, Predicate, Object)` triple extraction on every `upsert` + `.vir v2` BLAKE3 persistence (backward-compatible with `.vir v1`).
- **100% Pure-Blood End-to-End Neural RAG (`--embed-model` & `--embed-port`):** Works seamlessly across `vaultir index`, `vaultir query`, and `vaultir serve` with native Blood **`Pulse-Embed`** (`:8796`) or Ollama (`/api/embed`).

It compiles to a **single zero-dependency native executable (`vaultir` / `vaultir.exe`)** and a **zero-`Unsafe` C-ABI shared library (`vaultir.dll` / `libvaultir.so` / `libvaultir.dylib` + `vaultir.h`)** combining:

- **Code-Aware Okapi BM25 Inverted Index (`src/bm25.blood`):** Automatically splits `camelCase`, `snake_case`, file paths, and prose for high-recall hybrid code + natural-language search.
- **Scalar-Quantized `int8` Vector Engine (`src/vector.blood`):** 4x RAM-compressed `f32 -> i8` quantization + exact integer cosine similarity (`[-1000..1000]`) + built-in 128-D zero-dependency semantic feature embedder (works completely offline with zero external embedding API!).
- **Temporal Episodic Graph + Reciprocal Rank Fusion (`src/engine.blood`):** Links multi-session memories via automatic entity extraction + 1-hop graph boost + hyperbolic half-life temporal recency + TTL expiration pruning.
- **KV-Cache-Safe `ctxir` `MemorySlice` Output (`src/chunk.blood`):** Emits retrieved memories strictly sorted by deterministic BLAKE3 chunk ID (`MemoryOrdering::SortById`) with exact `ctxir:prefix:v1` cumulative prefix hashes so RAG retrieval **never shuffles blocks and never busts KV prefix caches**!
- **BLAKE3-Authenticated Binary Persistence (`*.vir`):** Single-file `.vir` vault snapshots verified with a trailing 32-byte BLAKE3-256 integrity digest (formally proven against single-bit tampering via `pkg/verify`).
- **Native MCP Server (`vaultir mcp`) & HTTP/1.1 Explorer UI (`vaultir serve`):** Plugs directly into Antigravity, Claude Code, Cursor, or any MCP host over JSON-RPC 2.0 `stdio` (`vault_remember`, `vault_search`, `vault_forget`, `vault_stats`), or serves a dark glassmorphic live Memory Explorer at `http://127.0.0.1:8792/ui`.

---

## Quickstart

```powershell
# Typecheck, lint (0 findings), and run unit + 400 pkg/verify formal proofs
blood pkg lock
blood check --all-errors
blood lint
blood test --show-output

# Build standalone CLI & zero-Unsafe C-ABI shared library
blood build vaultir.cli.main -o dist\vaultir.exe
blood build vaultir --emit cdylib --emit-header dist\vaultir.h -o dist\vaultir.dll

# Run LoCoMo episodic + code-symbol benchmark
.\dist\vaultir.exe bench

# Recursively index ANY codebase into a single BLAKE3-verified .vir vault (< 0.7s for 693 chunks!)
.\dist\vaultir.exe index C:\path\to\repo --out repo.vir --scope workspace

# Query a saved .vir vault & emit deterministic SortById ctxir MemorySlice blocks (~50 ms cold load!)
.\dist\vaultir.exe query repo.vir "verify_greedy_lossless rollback_len" --top-k 5 --json

# Start HTTP/1.1 server + live Memory Explorer UI
.\dist\vaultir.exe serve --port 8792 --vault repo.vir

# Or attach as a native MCP stdio server in Cursor / Claude Code / Antigravity
.\dist\vaultir.exe mcp --vault repo.vir

# Install Python SDK
pip install -e .
```

## Measured Live End-to-End "Holy Trinity" Result (`python python/holy_trinity_bench.py`)

Running **100% pure Blood** (`VaultIR v0.2.0` + `ZapD v1.4.0` proxy + `ZapD` lossless decode) against local Ollama (`lfm3:latest`) on the real `ZapD` repository:
- **VaultIR Codebase Index (`vaultir index`):** `44` files / `693` chunks indexed into `890.0 KiB` BLAKE3-256 `.vir` in **`684.5 ms`**
- **VaultIR Cold Load + Hybrid RRF Query (`vaultir query`):** **`50.0 ms`** emitting deterministic `ctxir:prefix:v1` `MemorySlice` blocks
- **ZapD Auto-Healing Proxy + Lossless Copy-Zap Decode:** `6` volatile lines auto-healed + **`2.24x`** lossless decode (`112` tokens in `50` passes, `100%` exact)
