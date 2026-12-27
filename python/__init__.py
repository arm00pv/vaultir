"""VaultIR Python SDK — Zero-Unsafe C-ABI ctypes bridge & HTTP client for native Blood VaultIR."""

from __future__ import annotations

__version__ = "0.2.0"

from .vaultir_bridge import VaultIRClient, VaultIRNative

__all__ = ["__version__", "VaultIRNative", "VaultIRClient"]
