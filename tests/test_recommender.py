import pytest
from src.recommender import MovieRecommender

@pytest.fixture
def recommender():
    rec = MovieRecommender("data/movies.csv")
    rec.build()
    return rec

def test_recommendation_returns_dataframe(recommender):
    df = recommender.recommend("The Matrix", top_n=3)
    assert not df.empty
    assert "similarity_score" in df.columns
    assert df.iloc[0]["similarity_score"] > 0

def test_invalid_movie_raises_error(recommender):
    with pytest.raises(ValueError):
        recommender.recommend("NonExistentMovie")