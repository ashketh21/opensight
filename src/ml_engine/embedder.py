"""Semantic Text Embedder for Arctic OSINT reports.

Supports high-accuracy transformer models (all-MiniLM-L6-v2) with
fast, zero-download TF-IDF / LSA fallback for air-gapped CPU edge nodes.
"""

from __future__ import annotations

import logging
from typing import List, Optional
import numpy as np

logger = logging.getLogger(__name__)


class SemanticEmbedder:
    """Generates L2-normalized dense embedding vectors for article titles and snippets."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dimension: int = 128):
        self.model_name = model_name
        self.dimension = dimension
        self._transformer_model = None
        self._use_transformer = False

        self._initialize_model()

    def _initialize_model(self) -> None:
        """Attempt to load SentenceTransformer; fallback to scikit-learn TF-IDF / LSA."""
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._transformer_model = SentenceTransformer(self.model_name)
            self._use_transformer = True
            logger.info(f"Loaded SentenceTransformer model: {self.model_name}")
        except ImportError:
            logger.info("sentence-transformers not installed; utilizing scikit-learn TF-IDF/LSA embedder.")
            self._use_transformer = False
        except Exception as exc:
            logger.warning(f"Could not load {self.model_name} ({exc}); falling back to TF-IDF/LSA embedder.")
            self._use_transformer = False

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Encode a list of text strings into an L2-normalized numpy array of shape (N, D).

        Args:
            texts: List of strings (e.g. article titles or snippets).

        Returns:
            Normalized 2D numpy array of embeddings.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        if self._use_transformer and self._transformer_model is not None:
            raw_embeddings = self._transformer_model.encode(
                texts, show_progress_bar=False, normalize_embeddings=True
            )
            return np.array(raw_embeddings, dtype=np.float32)

        return self._embed_tfidf_lsa(texts)

    def _embed_tfidf_lsa(self, texts: List[str]) -> np.ndarray:
        """CPU-optimized TF-IDF with TruncatedSVD and L2 normalization."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize

        vectorizer = TfidfVectorizer(
            max_features=512,
            ngram_range=(1, 2),
            stop_words="english",
            token_pattern=r"(?u)\b\w[\w-]+\b",
        )

        try:
            tfidf_matrix = vectorizer.fit_transform(texts)
            n_samples, n_features = tfidf_matrix.shape

            # If fewer features than target dimension, adjust SVD components
            n_components = min(self.dimension, n_features - 1) if n_features > 2 else 2
            n_components = min(n_components, n_samples - 1) if n_samples > 1 else 1

            if n_components >= 2 and n_features > n_components:
                svd = TruncatedSVD(n_components=n_components, random_state=42)
                dense_emb = svd.fit_transform(tfidf_matrix)
            else:
                dense_emb = tfidf_matrix.toarray()

            # Ensure L2 normalization
            normalized = normalize(dense_emb, norm="l2", axis=1)
            return np.array(normalized, dtype=np.float32)

        except Exception as exc:
            logger.warning(f"TF-IDF/LSA embedding failed ({exc}); using deterministic hash fallback.")
            return self._hash_embeddings(texts)

    def _hash_embeddings(self, texts: List[str]) -> np.ndarray:
        """Deterministic feature hashing fallback for extreme edge cases."""
        from sklearn.feature_extraction import FeatureHasher
        from sklearn.preprocessing import normalize

        hasher = FeatureHasher(n_features=self.dimension, input_type="string")
        # Split tokens
        token_lists = [t.lower().split() for t in texts]
        matrix = hasher.transform(token_lists).toarray()
        return np.array(normalize(matrix, norm="l2", axis=1), dtype=np.float32)
