import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import streamlit as st

# Application Configuration
st.set_page_config(page_title="TMDB Movie Recommender", page_icon="🎬", layout="wide")

TAG_WEIGHT = 0.70
RELEASE_WEIGHT = 0.15
RUNTIME_WEIGHT = 0.10
POPULARITY_WEIGHT = 0.05

DATA_DIR = Path(__file__).parent           # represents the folder of the current file
MOVIES_PATH = DATA_DIR/"movies_data.pkl"   # searches the pickle file in the same folder
TFIDF_PATH = DATA_DIR/"tfidf_matrix.pkl"

# Load pickled model artifacts
@st.cache_resource
def load_artifacts():
    with open(MOVIES_PATH, "rb") as f: # loads the movie data
        movies = pickle.load(f)
    with open(TFIDF_PATH, "rb") as f: # loads the TFID matrix
        tfidf_matrix = pickle.load(f)
        
    movies = movies.reset_index(drop=True)

    # Validate if the no of movies is same as the rows of TFID matrix
    if len(movies) != tfidf_matrix.shape[0]:
        raise ValueError("The number of movies does not match the number of TF-IDF rows.")

    # Validate if any of the required columns are missing from the dataframe
    required_columns = {"movie_id", "title", "popularity_log", "release_year", "runtime"}
    missing = required_columns.difference(movies.columns)
    if missing:
        raise ValueError(f"movies_data.pkl is missing columns: {sorted(missing)}")

    return movies, tfidf_matrix

# Call the function and store the returned objects in two variables
movies, tfidf_matrix = load_artifacts()

# Use NumPy arrays for fast positional calculations
movie_ids = movies["movie_id"].to_numpy()
titles = movies["title"].fillna("Untitled").astype(str).to_numpy()
popularity_values = pd.to_numeric(movies["popularity_log"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
release_year_values = pd.to_numeric(movies["release_year"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
runtime_values = pd.to_numeric(movies["runtime"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)

# Function to calculate similarity between one movie's numerical features with allother movies
def numeric_similarity(selected_movie_features, other_movie_features):
    return 1-np.abs(selected_movie_features-other_movie_features)

# Recommendation Function
def get_recommendations(movie_index, n):
    content_score = (tfidf_matrix @ tfidf_matrix[movie_index].T).toarray().ravel().astype(np.float32)
    runtime_score = numeric_similarity(runtime_values[movie_index], runtime_values)
    release_score = numeric_similarity(release_year_values[movie_index], release_year_values)
    final_score = (TAG_WEIGHT*content_score + RELEASE_WEIGHT*release_score + RUNTIME_WEIGHT*runtime_score 
                   + POPULARITY_WEIGHT*popularity_values)

    final_score[movie_index] = -np.inf # Do not recommend the selected movie itself
    top_indices = np.argpartition(final_score, -n)[-n:] # Partial selection: select top N movies
    top_indices = top_indices[np.argsort(final_score[top_indices])[::-1]] # Sort only the selected N movies

    return [{"index": int(idx), "movie_id": int(movie_ids[idx]), "title": titles[idx], 
             "release_year": int(release_year_values[idx]) if release_year_values[idx] > 0 else None,
             "score": float(final_score[idx])} for idx in top_indices]

# TMDB poster lookup
@st.cache_data(ttl=24*60*60, show_spinner=False)
def get_tmdb_poster(movie_id, api_key):
    if not api_key:
        return None
    url = f"https://api.themoviedb.org/3/movie/{int(movie_id)}"
    try:
        response = requests.get(url, params={"api_key": api_key}, timeout=10)
        response.raise_for_status()
        movie_details = response.json()
        poster_path = movie_details.get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except requests.RequestException:
        return None
    return None

# Build the Streamlit UI
st.title("🎬 TMDB Movie Recommender")
st.write("Select a movie to discover five similar movies using the Machine Learning Model.")

def movie_label(index):
    return titles[index]
movie_options = list(range(len(movies)))

selected_index = st.selectbox("Choose a movie", options=movie_options, format_func=movie_label, index=None,
                              placeholder="Start typing a movie title...")

if selected_index is not None:
    no_of_movies = 5  # Change the value for getting more or less recommendations
    selected_movie = movies.iloc[selected_index]
    tmdb_api_key = st.secrets.get("TMDB_API_KEY", "")
    input_poster = get_tmdb_poster(selected_movie["movie_id"], tmdb_api_key)
    
    if input_poster:
        st.image(input_poster, width=160)
    else:
        st.write("Poster unavailable")

    if st.button(f"Recommend {no_of_movies} movies", type="primary"):
        st.subheader(f"Recommendations for: {selected_movie['title']}")
        with st.spinner("Finding similar movies..."):
            recommendations = get_recommendations(selected_index, no_of_movies) 
        tmdb_api_key = st.secrets.get("TMDB_API_KEY", "")
        if not tmdb_api_key:
            st.info("To display TMDB posters, add your TMDB API key to secrets.toml")
            
        columns = st.columns(no_of_movies)
        for rank, recommendation in enumerate(recommendations, start=1):
            with columns[rank - 1]:
                poster_url = get_tmdb_poster(recommendation["movie_id"], tmdb_api_key)
                if poster_url:
                    st.image(poster_url, width=160)
                else:
                    with st.container(height=240, border=True):
                        st.write("Poster unavailable")
                st.markdown(f"**{rank}. {recommendation['title']}**") # displays the recommended movie title
                if recommendation["release_year"]:
                    st.caption(str(recommendation["release_year"])) # display the release year if available
                st.metric("Similarity:", f"{recommendation['score'] * 100:.1f}%") # displays the weighted score

# Show a Disclaimer
st.divider()
st.caption("Disclaimer: Recommendations are generated by a machine learning model and are provided for informational and entertainment purposes only. This application is not intended for commercial use.")
