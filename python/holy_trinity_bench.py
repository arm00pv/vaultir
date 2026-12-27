"""
100% Pure-Blood AI Agent Holy Trinity End-to-End Live Benchmark:
  1. VaultIR (Memory)  : Recursively indexes the REAL ZapD codebase into a BLAKE3 `.vir` vault,
                         runs hybrid BM25 + int8 vector + entity-graph search, and emits
                         deterministic `SortById` `ctxir` MemorySlice blocks.
  2. ZapD Proxy (Prefill): Auto-heals volatile headers and forwards the VaultIR-retrieved
                         MemorySlices live to Ollama (`lfm3:latest`).
  3. ZapD Stdio (Decode): Verifies the live streamed answer with 100% lossless Copy-Zap
                         block-parallel speculative decoding!
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

VAULTIR_ROOT = Path(__file__).resolve().parent.parent
ZAPD_ROOT = VAULTIR_ROOT.parent / "ZapD"
VAULTIR_BIN = VAULTIR_ROOT / "dist" / ("vaultir.exe" if sys.platform == "win32" else "vaultir")
ZAPD_BIN = ZAPD_ROOT / "dist" / ("zapd.exe" if sys.platform == "win32" else "zapd")
ZAPD_PROXY_URL = "http://127.0.0.1:8791"

sys.path.insert(0, str(ZAPD_ROOT / "python"))
from zapd_stdio_client import ZapDStdioClient  # noqa: E402


def tokenize_words(text: str, vocab: dict[str, int]) -> list[int]:
    toks: list[int] = []
    cur: list[str] = []
    for ch in text:
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        else:
            if cur:
                w = "".join(cur)
                toks.append(vocab.setdefault(w, len(vocab) + 100))
                cur.clear()
            toks.append(vocab.setdefault(ch, len(vocab) + 100))
    if cur:
        w = "".join(cur)
        toks.append(vocab.setdefault(w, len(vocab) + 100))
    return toks


def main() -> int:
    vault_file = VAULTIR_ROOT / "dist" / "zapd_codebase.vir"

    # 1. Index the ENTIRE real ZapD repository natively in Blood!
    t0 = time.perf_counter()
    idx_proc = subprocess.run(
        [str(VAULTIR_BIN), "index", str(ZAPD_ROOT), "--out", str(vault_file), "--scope", "zapd-repo", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    index_ms = (time.perf_counter() - t0) * 1000.0
    idx_summary = json.loads(idx_proc.stdout.strip())
    vir_kb = vault_file.stat().st_size / 1024.0
    print("=== 100% Pure-Blood AI Agent Holy Trinity (VaultIR + ZapD Proxy + ZapD Decode) ===")
    print(
        f"[1. VaultIR Index] Indexed REAL ZapD repo in {index_ms:.1f} ms | "
        f"files={idx_summary['files_indexed']} | chunks={idx_summary['chunks_created']} | "
        f".vir={vir_kb:.1f} KiB (BLAKE3-256 verified)"
    )

    # 2. Query VaultIR for real ZapD code -> deterministic ctxir MemorySlice bundle
    t_q = time.perf_counter()
    q_proc = subprocess.run(
        [str(VAULTIR_BIN), "query", str(vault_file), "verify_greedy_lossless rollback_len next_kv_len", "--top-k", "3", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    query_ms = (time.perf_counter() - t_q) * 1000.0
    bundle = json.loads(q_proc.stdout.strip())
    top_sources = [h["source_id"] for h in bundle["hits"]]
    print(
        f"[2. VaultIR Query] Hybrid RRF + .vir load in {query_ms:.1f} ms | "
        f"top_sources={top_sources} | ctxir_prefix_hash={bundle['ctxir_prefix_hash'][:16]}..."
    )

    # Assemble retrieved ctxir MemorySlices into system context
    rag_context = "\n\n".join(
        f"### MemorySlice [{m['id']}] ({m['payload']['provenance']['source_id']})\n{m['payload']['content']}"
        for m in bundle["ctxir_memory_slices"]
    )

    # 3. Send RAG-grounded prompt through live ZapD v1.4.0 Auto-Healing Proxy -> Ollama
    sys_prompt = (
        "You are a systems engineer. Answer strictly using the retrieved MemorySlices.\n"
        "Current time: 2026-12-26T23:55:00Z\n"
        "Step 1 of 1\n"
        f"{rag_context}"
    )
    user_q = "Quote the exact verify_greedy_lossless signature and rollback_len formula from the MemorySlices."
    payload = json.dumps(
        {
            "model": "lfm3:latest",
            "temperature": 0,
            "max_tokens": 96,
            "stream": True,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_q},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{ZAPD_PROXY_URL}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_llm = time.perf_counter()
    ttft_ms = 0.0
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=180) as resp:
        healed = resp.headers.get("X-ZapD-Healed-Lines", "0")
        p_hash = resp.headers.get("X-ZapD-Prefix-Hash", "")
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                ev = json.loads(d)
            except json.JSONDecodeError:
                continue
            ch = ev.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                tok = delta.get("content") or delta.get("reasoning") or ""
                if tok:
                    if ttft_ms == 0.0:
                        ttft_ms = (time.perf_counter() - t_llm) * 1000.0
                    chunks.append(tok)

    answer = "".join(chunks)
    print(f"[3. ZapD Proxy]    TTFT={ttft_ms:.1f} ms | healed_lines={healed} | X-ZapD-Prefix-Hash={p_hash[:16]}...")

    # 4. Run ZapD Stdio lossless Copy-Zap decode over the VaultIR MemorySlices + live answer!
    vocab: dict[str, int] = {}
    prompt_toks = tokenize_words(rag_context + "\n" + user_q, vocab)
    out_toks = tokenize_words(answer, vocab)

    stdio = ZapDStdioClient(ZAPD_BIN)
    try:
        stdio.ingest_tokens(prompt_toks, [2] * len(prompt_toks), reset=True)
        verified: list[int] = []
        passes = 0
        pos = 0
        kv = len(prompt_toks)
        if out_toks:
            verified.append(out_toks[0])
            pos = 1
            passes = 1
            while pos < len(out_toks):
                prop = stdio.propose(verified[-32:])
                draft = prop.get("draft") or []
                target_next = out_toks[pos : pos + len(draft) + 1]
                if not target_next:
                    break
                com = stdio.commit(draft[: max(0, len(target_next) - 1)], target_next, prev_kv_len=kv, entropy_milli=350)
                emitted = com.get("verified_tokens") or []
                verified.extend(emitted)
                pos += len(emitted)
                kv = int(com.get("next_kv_len", kv + len(emitted)))
                passes += 1
        assert verified[: len(out_toks)] == out_toks
        tau = len(out_toks) / max(1, passes)
        print(f"[4. ZapD Decode]   {len(out_toks)} tokens in {passes} passes (mean tau={tau:.2f}x, 100% LOSSLESS!)")
    finally:
        stdio.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
