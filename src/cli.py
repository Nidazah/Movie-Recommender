import argparse
from pathlib import Path
from .recommender import MovieRecommender

def main():
    parser = argparse.ArgumentParser(description="🍿 Smart Movie Recommender")
    parser.add_argument("title", help="Movie title to find recommendations for")
    parser.add_argument("-n", "--top", type=int, default=5, help="Number of recommendations")
    parser.add_argument("-d", "--data", type=str, default="data/movies.csv", help="Path to dataset")
    args = parser.parse_args()

    recommender = MovieRecommender(args.data)
    recommender.build()
    
    print(f"\n🎬 Recommendations for: {args.title}")
    print("="*50)
    results = recommender.recommend(args.title, top_n=args.top)
    print(results.to_string(index=False))

if __name__ == "__main__":
    main()