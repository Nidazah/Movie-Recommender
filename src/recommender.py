import pandas as pd
from .data_loader import MovieDataLoader
from .similarity import SimilarityEngine
from typing import Optional

class MovieRecommender:
    def __init__(self, csv_path: str):
        self.loader = MovieDataLoader(csv_path)
        self.similarity_engine = SimilarityEngine()
        self.df: Optional[pd.DataFrame] = None

    def build(self) -> None:
        self.df = self.loader.load()
        self.similarity_engine.fit(self.df["combined_text"].tolist())

    def recommend(self, title: str, top_n: int = 5) -> pd.DataFrame:
        if self.df is None:
            raise RuntimeError("Call .build() first.")
        
        match = self.df[self.df["title"].str.lower() == title.lower()]
        if match.empty:
            raise ValueError(f"Movie '{title}' not found in dataset.")
        
        idx = match.index[0]
        scores, ranked = self.similarity_engine.get_scores(idx)
        
        results = []
        for i in ranked:
            if i == idx or scores[i] == 0.0:
                continue
            results.append({
                "title": self.df.iloc[i]["title"],
                "genres": self.df.iloc[i]["genres"].replace(" ", ", "),
                "similarity_score": round(float(scores[i]), 4),
                "rating": self.df.iloc[i]["rating"]
            })
            if len(results) >= top_n:
                break
                
        return pd.DataFrame(results)