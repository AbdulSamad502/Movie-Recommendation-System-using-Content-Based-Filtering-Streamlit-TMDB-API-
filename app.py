"""
Movie Recommendation System (Streamlit App)

Features:
- Loads pre-trained model (model.pkl)
- Recommends similar movies
- Fetches posters using TMDB API
- Uses caching for fast performance
- Handles API/network errors gracefully
"""

# ==============================
# Imports
# ==============================
import streamlit as st
import pickle
import requests
import os

# ==============================
# Load Model
# ==============================
model = pickle.load(open('model.pkl', 'rb'))

new_df = model['dataframe']
similarity = model['similarity']


# ==============================
# TMDB API Setup
# ==============================

API_KEY = "f73bb47c793dd0f9ef1544e080c70736"


# ==============================
# Fetch Poster (with caching + error handling)
# ==============================
@st.cache_data
def fetch_poster(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"

    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()

        data = response.json()
        poster_path = data.get('poster_path')

        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"

    except requests.exceptions.RequestException:
        return None

    return None


# ==============================
# Recommendation Function
# ==============================
def recommend(movie):
    movie_index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    names = []
    posters = []

    for i in movies_list:
        movie_id = new_df.iloc[i[0]].movie_id
        names.append(new_df.iloc[i[0]].title)
        posters.append(fetch_poster(movie_id))

    return names, posters


# ==============================
# Streamlit UI
# ==============================
st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("🎬 Movie Recommendation System")

selected_movie = st.selectbox(
    "Choose a movie",
    new_df['title'].values
)

# ==============================
# Button Action
# ==============================
if st.button("Recommend"):

    with st.spinner("Fetching recommendations..."):
        names, posters = recommend(selected_movie)

    st.subheader("Top Recommendations:")

    cols = st.columns(5)

    for i in range(5):
        with cols[i]:
            st.caption(names[i])

            if posters[i]:
                st.image(posters[i])
            else:
                st.write("No Image Available")