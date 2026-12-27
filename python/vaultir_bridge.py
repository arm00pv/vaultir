"""
Zero-Dependency Python Bridge & HTTP Client for Native Blood `VaultIR`.
"""

from __future__ import annotations

import ctypes
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, List, Optional, Sequence


def _default_lib_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    name = "vaultir.dll" if sys.platform == "win32" else ("libvaultir.dylib" if sys.platform == "darwin" else "libvaultir.so")
    cand = root / "dist" / name
    if cand.exists():
        return cand
    return Path.home() / "AppData" / "Local" / "Programs" / "ZapD" / "bin" / name


class VaultIRNative:
    """Zero-Unsafe C-ABI ctypes wrapper over Blood-compiled `vaultir.dll` / `libvaultir.so`."""

    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        path = Path(lib_path) if lib_path else _default_lib_path()
        self._lib = ctypes.CDLL(str(path))
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_size = ctypes.c_size_t

        self._lib.vaultir_cosine_i8_milli.argtypes = [c_i8_p, c_size, c_i8_p, c_size]
        self._lib.vaultir_cosine_i8_milli.restype = ctypes.c_int32

        self._lib.vaultir_quantize_f32_to_i8.argtypes = [c_f32_p, c_size, c_i8_p, c_size]
        self._lib.vaultir_quantize_f32_to_i8.restype = ctypes.c_uint64

        self._lib.vaultir_embed_text_128_i8.argtypes = [c_u8_p, c_size, c_i8_p, c_size]
        self._lib.vaultir_embed_text_128_i8.restype = ctypes.c_uint64

        self._lib.vaultir_chunk_id.argtypes = [c_u8_p, c_size, c_u8_p, c_size, c_u8_p, c_size, c_u8_p, c_size]
        self._lib.vaultir_chunk_id.restype = ctypes.c_uint64

    def quantize_f32(self, vec: Sequence[float]) -> List[int]:
        n = len(vec)
        src = (ctypes.c_float * n)(*vec)
        out = (ctypes.c_int8 * n)()
        w = int(self._lib.vaultir_quantize_f32_to_i8(src, n, out, n))
        return [int(out[i]) for i in range(w)]

    def cosine_i8_milli(self, a: Sequence[int], b: Sequence[int]) -> int:
        aa = (ctypes.c_int8 * len(a))(*a)
        bb = (ctypes.c_int8 * len(b))(*b)
        return int(self._lib.vaultir_cosine_i8_milli(aa, len(a), bb, len(b)))

    def embed_text_128_i8(self, text: str) -> List[int]:
        tb = text.encode("utf-8")
        arr = (ctypes.c_uint8 * len(tb)).from_buffer_copy(tb) if tb else None
        out = (ctypes.c_int8 * 128)()
        w = int(self._lib.vaultir_embed_text_128_i8(arr, len(tb), out, 128))
        return [int(out[i]) for i in range(w)]

    def chunk_id(self, scope: str, source_id: str, content: str) -> str:
        sb, rb, cb = scope.encode("utf-8"), source_id.encode("utf-8"), content.encode("utf-8")
        out = (ctypes.c_uint8 * 24)()
        w = int(
            self._lib.vaultir_chunk_id(
                (ctypes.c_uint8 * len(sb)).from_buffer_copy(sb), len(sb),
                (ctypes.c_uint8 * len(rb)).from_buffer_copy(rb), len(rb),
                (ctypes.c_uint8 * len(cb)).from_buffer_copy(cb), len(cb),
                out, 24,
            )
        )
        return bytes(out[:w]).decode("ascii")


class VaultIRClient:
    """Zero-dependency HTTP/1.1 client for `vaultir serve`."""

    def __init__(self, base_url: str = "http://127.0.0.1:8792") -> None:
        self.base_url = base_url.rstrip("/")

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def remember(self, content: str, *, scope: str = "default", source_id: str = "py", embedding_f32: Optional[List[float]] = None) -> dict[str, Any]:
        body: dict[str, Any] = {"content": content, "scope": scope, "source_id": source_id}
        if embedding_f32 is not None:
            body["embedding_f32"] = embedding_f32
        return self._post("/v1/remember", body)

    def search(self, query: str, *, scope: Optional[str] = None, top_k: int = 5, query_embedding_f32: Optional[List[float]] = None) -> dict[str, Any]:
        body: dict[str, Any] = {"query": query, "top_k": top_k}
        if scope is not None:
            body["scope"] = scope
        if query_embedding_f32 is not None:
            body["query_embedding_f32"] = query_embedding_f32
        return self._post("/v1/search", body)
