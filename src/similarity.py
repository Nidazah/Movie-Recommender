import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Tuple

class SimilarityEngine:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.similarity_matrix: np.ndarray = np.array([])

    def fit(self, texts: list[str]) -> None:
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.similarity_matrix = cosine_similarity(tfidf_matrix)

    def get_scores(self, idx: int) -> Tuple[np.ndarray, list[int]]:
        scores = self.similarity_matrix[idx]
        ranked_indices = np.argsort(scores)[::-1]
        return scores, ranked_indices.tolist()