"""Shared configuration."""

import os

PORTKEY_BASE_URL = "https://ai-gateway.apps.cloud.rt.nyu.edu/v1"
EMBED_MODEL = "@text-embedding-3-small/text-embedding-3-small"
EMBED_DIM = 1536
CHAT_MODEL = "@gpt-4o/gpt-4o"

# Chunking parameters (character-based; ~4 chars per token).
CHUNK_TARGET_CHARS = 2400
CHUNK_MIN_CHARS = 200
CHUNK_OVERLAP_CHARS = 200

# Retrieval parameters.
TOP_K = 5
CONTEXT_CHAR_BUDGET = 9000


def portkey_api_key() -> str:
    key = os.environ.get("PORTKEY_API_KEY")
    if not key:
        raise RuntimeError(
            "PORTKEY_API_KEY is not set. Run: export PORTKEY_API_KEY='...'"
        )
    return key
