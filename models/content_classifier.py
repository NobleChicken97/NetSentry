from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from config.settings import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).with_name("trained") / "content_classifier.joblib"


class ContentClassifier:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self._model_path = Path(model_path)
        self._classifier: Any | None = None
        self._encoder: Any | None = None
        self._fake_label = "fake"
        self._load()

    @property
    def available(self) -> bool:
        return self._classifier is not None and self._encoder is not None

    def _load(self) -> None:
        if not self._model_path.is_file():
            return
        try:
            import joblib
            from sentence_transformers import SentenceTransformer

            artifact = joblib.load(self._model_path)
            if isinstance(artifact, dict):
                classifier = artifact.get("classifier")
                model_name = artifact.get("model_name", EMBEDDING_MODEL)
                self._fake_label = artifact.get("fake_label", "fake")
            else:
                classifier = artifact
                model_name = EMBEDDING_MODEL
            if classifier is None:
                return
            self._classifier = classifier
            self._encoder = SentenceTransformer(model_name)
        except Exception as exc:
            logger.warning("Content classifier unavailable (%s); heuristic fallback active", exc)
            self._classifier = None
            self._encoder = None

    def score(self, text: str) -> float | None:
        classifier = self._classifier
        encoder = self._encoder
        if classifier is None or encoder is None or not text.strip():
            return None
        try:
            vectors = encoder.encode(
                [text],
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            probabilities = classifier.predict_proba(vectors)[0]
            classes = list(classifier.classes_)
            if self._fake_label in classes:
                fake_index = classes.index(self._fake_label)
            elif len(classes) == 2:
                fake_index = 1
            else:
                return None
            return max(0.0, min(float(probabilities[fake_index]), 1.0))
        except Exception as exc:
            logger.warning("Content classifier scoring failed (%s); heuristic fallback active", exc)
            return None
