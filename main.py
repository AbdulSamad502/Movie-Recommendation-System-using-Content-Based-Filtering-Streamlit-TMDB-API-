"""
Movie Recommendation System with Model Persistence (Pickle)

- Loads precomputed model if available
- Otherwise builds model and saves it
"""

# ==============================
# Imports
# ==============================
import numpy as np
import pandas as pd
import ast
import pickle
import os

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer


# ==============================
# File Paths
# ==============================
MODEL_FILE = "model.pkl"


# ==============================
# Helper Functions
# ==============================
def extract_names(text):
    return [i['name'] for i in ast.literal_eval(text)]


def extract_top_cast(text, limit=3):
    names = []
    for i, item in enumerate(ast.literal_eval(text)):
        if i < limit:
            names.append(item['name'])
    return names


def extract_director(text):
    for item in ast.literal_eval(text):
        if item['job'] == 'Director':
            return [item['name']]
    return []


def stem_text(text):
    ps = PorterStemmer()
    return " ".join([ps.stem(word) for word in text.split()])


# ==============================
# Build Model (Only if needed)
# ==============================
def build_and_save_model():
    print("🔄 Training model... (first time only)")

    movies = pd.read_csv("tmdb_5000_movies.csv", low_memory=False)
    credits = pd.read_csv("tmdb_5000_credits.csv", engine='python', on_bad_lines='skip')

    movies = movies.merge(credits, on='title')
    movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    movies.dropna(inplace=True)

    # Transformations
    movies['genres'] = movies['genres'].apply(extract_names)
    movies['keywords'] = movies['keywords'].apply(extract_names)
    movies['cast'] = movies['cast'].apply(extract_top_cast)
    movies['crew'] = movies['crew'].apply(extract_director)
    movies['overview'] = movies['overview'].apply(lambda x: x.split())

    for col in ['genres', 'keywords', 'cast', 'crew']:
        movies[col] = movies[col].apply(lambda x: [i.replace(" ", "") for i in x])

    movies['tags'] = (
        movies['overview'] +
        movies['genres'] +
        movies['keywords'] +
        movies['cast'] +
        movies['crew']
    )

    new_df = movies[['movie_id', 'title', 'tags']].copy()
    new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x).lower())
    new_df['tags'] = new_df['tags'].apply(stem_text)

    # Vectorization
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(new_df['tags']).toarray()

    # Similarity
    similarity = cosine_similarity(vectors)

    # Save everything needed
    data = {
        "dataframe": new_df,
        "similarity": similarity
    }

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(data, f)

    print("✅ Model trained and saved as model.pkl")

    return new_df, similarity


# ==============================
# Load Model (Fast)
# ==============================
def load_model():
    print("⚡ Loading pre-trained model...")

    with open(MODEL_FILE, "rb") as f:
        data = pickle.load(f)

    return data["dataframe"], data["similarity"]


# ==============================
# Get Model (Smart Loader)
# ==============================
def get_model():
    if os.path.exists(MODEL_FILE):
        return load_model()
    else:
        return build_and_save_model()


# ==============================
# Recommendation Function
# ==============================
def recommend(movie_title, new_df, similarity, top_n=5):
    try:
        movie_index = new_df[new_df['title'] == movie_title].index[0]
    except IndexError:
        print(f"❌ Movie '{movie_title}' not found.")
        return

    distances = similarity[movie_index]
    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:top_n + 1]

    print(f"\n🎬 Top {top_n} recommendations for '{movie_title}':\n")
    for i, (idx, _) in enumerate(movie_list, start=1):
        print(f"{i}. {new_df.iloc[idx].title}")


# ==============================
# Main
# ==============================
if __name__ == "__main__":
    new_df, similarity = get_model()
    