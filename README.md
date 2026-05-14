# Movie Recommender

A content-based movie recommendation engine that uses **TF-IDF vectorization** and **cosine similarity** to suggest films based on genre and plot descriptions — no user ratings or collaborative filtering required.

---

## Project Overview

Movie Recommender analyzes the textual content of movies (genres, plot descriptions) and finds similar films by computing how close they are in a high-dimensional vector space. Given a movie title, the engine returns the top N most similar recommendations ranked by content similarity score.

**How it works:**
```
Movie Dataset → Text Preprocessing → TF-IDF Vectorization → Cosine Similarity Matrix → Top-N Recommendations
```

The project follows a clean, modular structure with source code (`src/`), data (`data/`), and tests (`tests/`) kept separate — production-ready organization from the start.

---

## Problem It Solves

Recommendation systems typically require large user interaction datasets (ratings, watch history) that are hard to collect. This engine takes a different approach:

- **No ratings needed** — works purely on movie content (plot + genre text)
- **Cold start friendly** — can recommend for any movie in the dataset, even brand new ones with zero views
- **Transparent logic** — similarity is mathematically interpretable, not a black box neural network
- **Lightweight** — runs entirely offline with no external API calls or cloud dependencies

This makes it ideal as a portfolio project demonstrating NLP fundamentals, text vectorization, and similarity search — skills directly applicable to real-world search and recommendation systems.

---

## Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `pandas` | ≥ 2.0 | Dataset loading and manipulation |
| `scikit-learn` | ≥ 1.3 | TF-IDF vectorizer & cosine similarity |
| `numpy` | ≥ 1.24 | Matrix operations |

**Core Concepts:**
- **TF-IDF (Term Frequency–Inverse Document Frequency)** — converts movie descriptions into numerical vectors, weighting rare but meaningful words higher
- **Cosine Similarity** — measures the angle between two vectors to determine how similar two movies are, regardless of description length

---

## How to Run

### Prerequisites
- Python 3.8+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Nidazah/Movie-Recommender.git
cd Movie-Recommender

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the recommender
python src/recommender.py
```

### Example Output

```
 Movies similar to "Inception":
1. Interstellar         — Similarity: 0.847
2. The Matrix           — Similarity: 0.812
3. Shutter Island       — Similarity: 0.789
4. Memento              — Similarity: 0.761
5. Tenet                — Similarity: 0.743
```

### Project Structure

```
Movie-Recommender/
├── data/               # Movie dataset (CSV)
├── src/                # Core recommender logic
├── tests/              # Unit tests
├── requirements.txt    # Python dependencies
└── .gitignore
```

---

## Future Improvements

- [ ] **Hybrid Filtering** — Combine content-based similarity with collaborative filtering (user ratings) for stronger recommendations
- [ ] **TMDB / IMDb API Integration** — Pull live movie data including posters, ratings, and release info instead of a static CSV
- [ ] **Flask Web Interface** — Build a browser-based UI where users type a movie and get recommendations with poster thumbnails
- [ ] **Expanded Feature Set** — Include cast, director, and keywords alongside genre/plot for richer similarity matching
- [ ] **Fuzzy Title Search** — Handle typos and partial movie names gracefully when querying
- [ ] **Dockerize** — Package into a Docker container for one-command deployment
- [ ] **Evaluation Metrics** — Add precision/recall scoring using known recommendation benchmarks

---

## Author

**Nida** — [@Nidazah](https://github.com/Nidazah)

> Built as part of an AI/ML portfolio. Demonstrates applied NLP — TF-IDF vectorization, cosine similarity, and content-based filtering from scratch.
