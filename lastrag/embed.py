"""embeddinggemma-2 (text-only), with document embeddings cached on disk."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from .cache import Cache, make_key

MODEL = "google/embeddinggemma-2"
MAX_TOKENS = 2048  # the model allows 8k; this is what fits in 4 GB of VRAM
CACHE = Path(__file__).resolve().parent.parent / "indexes" / "embeddings"


@lru_cache(maxsize=1)
def model():
    import torch
    from sentence_transformers import SentenceTransformer

    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float32
    m = SentenceTransformer(
        MODEL,
        device="cuda" if cuda else "cpu",
        model_kwargs={"torch_dtype": dtype},
        config_kwargs={"vision_config": None, "audio_config": None},
    )
    m.max_seq_length = MAX_TOKENS
    return m


def doc_text(title: str, body: str) -> str:
    return f"title: {title or 'none'} | text: {body}"


def embed_queries(
    queries: list[str], prompt: str = "SearchQuery", dim: int = 768
) -> np.ndarray:
    return (
        model()
        .encode(
            queries,
            prompt_name=prompt,
            truncate_dim=dim,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        .astype(np.float32)
    )


def embed_query(query: str, cache: Cache | None) -> tuple[np.ndarray, bool]:
    """The query's vector, and whether it came from the cache."""
    if cache is None:
        return embed_queries([query])[0], False
    key = make_key(MODEL, "SearchQuery", query)
    vector = cache.get_vector("query_embedding", key)
    if vector is not None:
        return vector, True
    vector = embed_queries([query])[0]
    cache.put_vector("query_embedding", key, vector)
    return vector, False


def embed_passages(texts: list[str]) -> np.ndarray:
    """Document vectors for a few short texts, without embed_docs' file cache."""
    return (
        model()
        .encode(
            [doc_text("", text) for text in texts],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        .astype(np.float32)
    )


def embed_docs(texts: list[str], dim: int = 768, batch_size: int = 8) -> np.ndarray:
    """Embeds documents, reusing a cached .npy when the exact same texts were seen before."""
    key = hashlib.sha256(
        "\x00".join([MODEL, str(MAX_TOKENS), *texts]).encode()
    ).hexdigest()[:16]
    path = CACHE / f"{key}.npy"
    if path.exists():
        full = np.load(path)
    else:
        full = (
            model()
            .encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
            .astype(np.float32)
        )
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, full)
    if dim == full.shape[1]:
        return full
    cut = full[:, :dim]
    return cut / np.linalg.norm(cut, axis=1, keepdims=True)
