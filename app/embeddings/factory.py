"""Pick the embedder implementation from settings.

``embedding_provider = "openai"`` (default) uses the OpenAI embeddings API;
``"local"`` runs fastembed in-process. Callers depend on the `Embedder`
contract only, so the choice is made in one place.
"""

from __future__ import annotations

from app.config import Settings
from app.embeddings.base import Embedder


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "local":
        from app.embeddings.local_embedder import LocalEmbedder

        return LocalEmbedder.from_settings(settings)

    from app.embeddings.openai_embedder import OpenAIEmbedder

    return OpenAIEmbedder.from_settings(settings)
