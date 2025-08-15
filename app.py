"""
Movie Recommender (Content-Based on Genres)
-------------------------------------------
- MovieLens (ml-latest-small) se movies.csv auto-download hota hai.
- Genres ko TF-IDF se vectorize karke cosine similarity se Top-5 similar movies nikalta hai.
- Fuzzy title matching (difflib) use hoti hai.
"""
import os
import io
import sys
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import difflib  # for fuzzy title matching
except Exception:
    difflib = None

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__) if "__file__" in globals() else ".", "data")
os.makedirs(DATA_DIR, exist_ok=True)
MOVIES_CSV_PATH = os.path.join(DATA_DIR, "movies.csv")

def _download_movielens_movies_csv(dest_csv_path: str = MOVIES_CSV_PATH) -> str:
    """Download the MovieLens zip and extract movies.csv into DATA_DIR."""
    if os.path.exists(dest_csv_path):
        return dest_csv_path

    import requests
    print("[INFO] Downloading MovieLens (ml-latest-small) ...")
    r = requests.get(MOVIELENS_URL, timeout=60)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    with z.open("ml-latest-small/movies.csv") as f_in, open(dest_csv_path, "wb") as f_out:
        f_out.write(f_in.read())
    print("[INFO] Downloaded & extracted movies.csv ->", dest_csv_path)
    return dest_csv_path

def load_movies(csv_path: str = MOVIES_CSV_PATH) -> pd.DataFrame:
    """Load MovieLens movies.csv (movieId, title, genres)."""
    if not os.path.exists(csv_path):
        _download_movielens_movies_csv(csv_path)
    df = pd.read_csv(csv_path)
    df["genres"] = df["genres"].fillna("")
    df["title"] = df["title"].fillna("")
    return df

def build_model(df: pd.DataFrame):
    """Build TF-IDF on genres and return (vectorizer, tfidf_matrix, cosine_sim)."""
    genre_corpus = df["genres"].replace("(no genres listed)", "", regex=False).str.replace("|", " ", regex=False)
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    tfidf_matrix = vectorizer.fit_transform(genre_corpus)
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return vectorizer, tfidf_matrix, cosine_sim

def _best_title_match(user_title: str, known_titles: pd.Series) -> str:
    """Return closest matching title (difflib), else simple contains fallback."""
    titles = known_titles.tolist()
    if difflib is not None:
        matches = difflib.get_close_matches(user_title, titles, n=1, cutoff=0.4)
        if matches:
            return matches[0]
    user_lower = user_title.lower().strip()
    for t in titles:
        if user_lower in t.lower():
            return t
    return ""

def recommend_titles(df: pd.DataFrame, cosine_sim: np.ndarray, title_query: str, top_n: int = 5) -> pd.DataFrame:
    """Given a query title, return Top-N similar movies (title + genres)."""
    if df.empty:
        raise ValueError("Empty movies DataFrame.")
    best_title = _best_title_match(title_query, df["title"])
    if not best_title:
        raise ValueError(f"Could not find a movie similar to: '{title_query}'. Try a different spelling.")
    idx = df.index[df["title"] == best_title][0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx]
    top_indices = [i for i, _ in sim_scores[:top_n]]
    result = df.loc[top_indices, ["title", "genres"]].copy()
    result.insert(0, "query_match", best_title)
    result.reset_index(drop=True, inplace=True)
    return result

def _print_cli_result(df: pd.DataFrame):
    if df is None or df.empty:
        print("No recommendations found.")
        return
    match_title = df.loc[0, "query_match"]
    print(f"\nBecause you searched for: {match_title}\nTop {len(df)} similar movies:")
    for i, row in df.iterrows():
        print(f"{i+1}. {row['title']}  |  Genres: {row['genres']}")

if __name__ == "__main__":
    # Usage:
    #   python movie_recommender.py "Toy Story (1995)"
    # or just run and type a title when prompted.
    if len(sys.argv) > 1:
        title = " ".join(sys.argv[1:])
    else:
        try:
            title = input("Enter a movie title: ").strip()
        except EOFError:
            title = "Toy Story (1995)"

    try:
        df_movies = load_movies()
        _, _, cos_sim = build_model(df_movies)
        recs_df = recommend_titles(df_movies, cos_sim, title, top_n=5)
        _print_cli_result(recs_df)
    except Exception as e:
        print("Error:", e)
        sys.exit(1)
