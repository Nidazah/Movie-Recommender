import pandas as pd
from pathlib import Path
from typing import Optional

class MovieDataLoader:
    def __init__(self, csv_path: str):
        self.path = Path(csv_path)
        self.df: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        
        self.df = pd.read_csv(self.path)
        self._preprocess()
        return self.df

    def _preprocess(self) -> None:
        assert self.df is not None
        self.df["genres"] = self.df["genres"].str.replace("|", " ", regex=False).str.lower()
        self.df["combined_text"] = self.df["genres"] + " " + self.df["overview"].str.lower()
        self.df.dropna(subset=["combined_text"], inplace=True)
        self.df.reset_index(drop=True, inplace=True)