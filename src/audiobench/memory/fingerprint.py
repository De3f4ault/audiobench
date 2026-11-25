"""Text fingerprinting for near-duplicate detection in the expression graph.

Uses MinHash with 128 permutations over 3-character shingles to produce a compact
similarity-preserving signature per expression chunk.

Design decisions:
  - 3-character shingles (not word shingles): robust to punctuation and whitespace
    differences across different audio editions of the same underlying text.
  - 128 permutations: low collision probability (~1/128 per bit), 128-byte signature.
  - Jaccard threshold 0.85: catches verbatim and near-verbatim reproduction; allows
    genuine paraphrase through (paraphrase may represent independent thought).
  - Minimum content length 120 chars: boilerplate and filler chunks have too few
    3-char shingles for reliable Jaccard estimation. NULL is stored for short chunks;
    NULL means "unknown", not "independent" — clique filter treats NULL conservatively.
  - Storage: space-separated decimal integers (ints 0..2^32-1), one per permutation.
    Human-readable and debuggable without binary blob decoding.

Usage:
    from audiobench.memory.fingerprint import compute_minhash, minhash_similar

    fp = compute_minhash(content)          # str | None
    if minhash_similar(fp_a, fp_b):        # True if Jaccard >= 0.85
        # treat as textually identical
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

# Minimum character length to fingerprint.
# Chunks shorter than this have too few 3-char shingles for reliable estimation.
MIN_FINGERPRINT_LENGTH: int = 120

# Number of MinHash permutations (hash functions).
# 128 gives ~1% estimation error for Jaccard values in [0.5, 1.0].
NUM_PERMUTATIONS: int = 128

# Jaccard similarity threshold above which two chunks are treated as textual duplicates.
SIMILARITY_THRESHOLD: float = 0.85

# Mersenne prime for the universal hash family a*x + b mod p mod m.
_LARGE_PRIME: int = (1 << 61) - 1
_MAX_HASH: int = (1 << 32) - 1

# Pre-generate 128 (a, b) coefficient pairs deterministically from a fixed seed.
# These are the MinHash "permutations" — fixed for the lifetime of the application.
_COEFFICIENTS: list[tuple[int, int]] = []


def _init_coefficients() -> None:
    """Generate 128 deterministic (a, b) coefficient pairs for the hash family."""
    global _COEFFICIENTS
    if _COEFFICIENTS:
        return
    seed_bytes = b"audiobench-minhash-v1"
    pairs: list[tuple[int, int]] = []
    for i in range(NUM_PERMUTATIONS):
        h = hashlib.sha256(seed_bytes + i.to_bytes(4, "little")).digest()
        a = int.from_bytes(h[:8], "little") % _LARGE_PRIME or 1
        b = int.from_bytes(h[8:16], "little") % _LARGE_PRIME
        pairs.append((a, b))
    _COEFFICIENTS = pairs


_init_coefficients()

# Pre-compute numpy arrays of coefficients for vectorized compute_minhash.
if _NUMPY_AVAILABLE:
    _A_NP = np.array([a for a, _ in _COEFFICIENTS], dtype=np.int64)
    _B_NP = np.array([b for _, b in _COEFFICIENTS], dtype=np.int64)
else:
    _A_NP = _B_NP = None


def _normalize(text: str) -> str:
    """Lowercase, unicode-normalize, and collapse whitespace for consistent shingling."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _shingle_hashes(text: str, k: int = 3) -> list[int]:
    """Return k-char shingle hashes as a list, using fast ord-based FNV-1a hashing."""
    n = len(text)
    if n < k:
        return []
    # FNV-1a over the bytes of each k-gram — fast and low-collision for our purpose.
    FNV_OFFSET = 2166136261
    FNV_PRIME = 16777619
    MOD = _MAX_HASH + 1
    seen: set[int] = set()
    for i in range(n - k + 1):
        h = FNV_OFFSET
        for c in text[i:i + k]:
            h = ((h ^ ord(c)) * FNV_PRIME) & 0xFFFFFFFF
        seen.add(h % MOD)
    return list(seen)


def _shingles(text: str, k: int = 3) -> set[int]:
    """Return the set of k-character shingle hashes for text (compat shim)."""
    return set(_shingle_hashes(text, k))


def compute_minhash(content: str) -> str | None:
    """Return the MinHash signature for content as a space-separated int string.

    Returns None if content is too short to fingerprint reliably (< MIN_FINGERPRINT_LENGTH
    characters after normalization). None means provenance is unknown, not independent.

    Uses numpy-vectorized MinHash when numpy is available (~15× faster than pure Python).

    Args:
        content: Raw text content of an expression chunk.

    Returns:
        A space-separated string of 128 integers (the MinHash signature), or None.
    """
    normalized = _normalize(content)
    if len(normalized) < MIN_FINGERPRINT_LENGTH:
        return None

    hashes = _shingle_hashes(normalized, k=3)
    if not hashes:
        return None

    if _NUMPY_AVAILABLE:
        # Vectorized path: shape (NUM_PERMUTATIONS, len(hashes))
        # For each permutation i, min_j (A[i]*hashes[j] + B[i]) mod p
        x = np.array(hashes, dtype=np.int64)                            # (S,)
        # Chunk to avoid huge intermediate arrays on long documents
        CHUNK = 2000
        mins = np.full(NUM_PERMUTATIONS, _LARGE_PRIME, dtype=np.int64)
        for start in range(0, len(x), CHUNK):
            xc = x[start:start + CHUNK]                                 # (C,)
            vals = (_A_NP[:, None] * xc[None, :] + _B_NP[:, None]) % _LARGE_PRIME  # (P, C)
            chunk_mins = vals.min(axis=1)                               # (P,)
            np.minimum(mins, chunk_mins, out=mins)
        signature = (mins % (_MAX_HASH + 1)).tolist()
    else:
        # Pure Python fallback
        signature = []
        for a, b in _COEFFICIENTS:
            min_hash = _LARGE_PRIME
            for x in hashes:
                val = (a * x + b) % _LARGE_PRIME
                if val < min_hash:
                    min_hash = val
            signature.append(min_hash % (_MAX_HASH + 1))

    return " ".join(str(v) for v in signature)


def minhash_similar(fp_a: str | None, fp_b: str | None, threshold: float = SIMILARITY_THRESHOLD) -> bool:
    """Return True if the two MinHash signatures estimate Jaccard >= threshold.

    If either fingerprint is None (unknown provenance), returns False — unknown
    provenance is treated conservatively: we do not assert independence or identity.

    Args:
        fp_a: MinHash signature string from compute_minhash(), or None.
        fp_b: MinHash signature string from compute_minhash(), or None.
        threshold: Jaccard similarity threshold (default 0.85).

    Returns:
        True if estimated Jaccard similarity >= threshold.
    """
    if fp_a is None or fp_b is None:
        return False
    try:
        sigs_a = list(map(int, fp_a.split()))
        sigs_b = list(map(int, fp_b.split()))
    except (ValueError, AttributeError):
        return False

    if len(sigs_a) != NUM_PERMUTATIONS or len(sigs_b) != NUM_PERMUTATIONS:
        return False

    matches = sum(1 for a, b in zip(sigs_a, sigs_b) if a == b)
    estimated_jaccard = matches / NUM_PERMUTATIONS
    return estimated_jaccard >= threshold
