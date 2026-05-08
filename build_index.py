"""Embed chunks via Portkey and build a FAISS index.

Reads chunks.json (produced by ingest.py), embeds each chunk using
text-embedding-3-small via the NYU Portkey gateway, L2-normalizes the
vectors, and writes:
  - index/r02pro.faiss   (FAISS IndexFlatIP)
  - index/r02pro.parquet (chunk metadata aligned by row index)
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import re
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from portkey_ai import Portkey
from tqdm import tqdm

from config import EMBED_DIM, EMBED_MODEL, PORTKEY_BASE_URL, portkey_api_key

RATE_LIMIT_HINT = re.compile(r"retry after (\d+)\s*seconds?", re.IGNORECASE)


def _to_float_vector(raw) -> list[float]:
    """Coerce one item.embedding to list[float], handling base64 fallback."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        # Azure/Portkey sometimes returns base64-encoded float32 buffers.
        decoded = base64.b64decode(raw)
        return np.frombuffer(decoded, dtype=np.float32).tolist()
    raise TypeError(f"Unexpected embedding type: {type(raw)}")


def embed_batch(client: Portkey, batch: list[str]) -> np.ndarray:
    """Embed a batch of strings; returns a float32 (n, EMBED_DIM) array."""
    response = client.embeddings.create(
        input=batch,
        model=EMBED_MODEL,
        encoding_format="float",  # avoid base64 round-trip when supported
    )
    vectors = [_to_float_vector(item.embedding) for item in response.data]
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.shape[1] != EMBED_DIM:
        raise RuntimeError(
            f"Unexpected embedding dim {arr.shape[1]}; expected {EMBED_DIM}"
        )
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


RATE_LIMIT_FLOOR = 20.0  # seconds; ignore short server hints, S0 dev tier is tight


def _is_rate_limit(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg or "rate limit" in msg.lower() or "RateLimitReached" in msg


def _wait_for_retry(exc: Exception, attempt: int) -> float:
    """Pick a wait time for the next retry attempt."""
    if _is_rate_limit(exc):
        m = RATE_LIMIT_HINT.search(str(exc))
        hint = int(m.group(1)) if m else 0
        # Floor of 20s on rate limits; the dev tenant resets slowly.
        return max(RATE_LIMIT_FLOOR, hint + 5) + random.random() * 3
    return min(30, 2**attempt) + random.random()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="chunks.json")
    parser.add_argument("--out-dir", default="index")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inputs per embedding call (smaller = friendlier to tight rate limits)",
    )
    parser.add_argument(
        "--inter-batch-sleep",
        type=float,
        default=6.0,
        help=(
            "Seconds to sleep between batches. Default 6s targets ~10 RPM, "
            "which is roughly the empirical ceiling on the NYU dev tenant for "
            "text-embedding-3-small. Lower this on a higher-quota deployment."
        ),
    )
    args = parser.parse_args()

    chunks_path = Path(args.chunks)
    if not chunks_path.exists():
        raise SystemExit(f"chunks.json not found at {chunks_path}; run ingest.py first")

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(chunks)} chunks from {chunks_path}")

    client = Portkey(base_url=PORTKEY_BASE_URL, api_key=portkey_api_key())

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_vectors: list[np.ndarray] = []
    texts = [c["text"] for c in chunks]

    # Adaptive throttle: each 429 we hit slows the inter-batch pace for the
    # rest of the run. The dev tenant evidently has a low RPM cap, so once
    # we know we're being throttled, stay throttled.
    inter_batch = args.inter_batch_sleep
    rate_limited_seen = False

    for i in tqdm(range(0, len(texts), args.batch_size), desc="embedding"):
        batch = texts[i : i + args.batch_size]
        for attempt in range(6):
            try:
                vectors = embed_batch(client, batch)
                break
            except Exception as e:
                wait = _wait_for_retry(e, attempt)
                if _is_rate_limit(e) and not rate_limited_seen:
                    inter_batch = max(inter_batch, 8.0)
                    rate_limited_seen = True
                    print(
                        f"\n  rate limit detected; bumping inter-batch sleep "
                        f"to {inter_batch:.1f}s for the rest of the run"
                    )
                err_label = "429 rate limit" if _is_rate_limit(e) else type(e).__name__
                print(
                    f"\n  batch {i} attempt {attempt + 1}/6 failed ({err_label}); "
                    f"sleeping {wait:.1f}s"
                )
                time.sleep(wait)
        else:
            raise SystemExit(f"Embedding failed for batch starting at {i}")
        all_vectors.append(vectors)
        if inter_batch > 0:
            time.sleep(inter_batch)

    matrix = np.vstack(all_vectors).astype(np.float32)
    print(f"Embedded matrix shape: {matrix.shape}")

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(matrix)

    faiss_path = out_dir / "r02pro.faiss"
    parquet_path = out_dir / "r02pro.parquet"

    faiss.write_index(index, str(faiss_path))
    pd.DataFrame(chunks).to_parquet(parquet_path, index=False)

    print(f"Wrote {faiss_path} ({faiss_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Wrote {parquet_path} ({parquet_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
