# Load saved recommendation data and build the Streamlit application
import streamlit as st
import pandas as pd
import pickle
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

# Load saved movie and recommendation data
movies = pd.read_csv("models/movies.csv")

with open("models/recommendation_data.pkl", "rb") as file:
    data = pickle.load(file)

cosine_sim = data["cosine_sim"]
user_movie_matrix = data["user_movie_matrix"]
knn_model = data["knn_model"]

# Prepare the rating matrix for KNN recommendations
user_movie_sparse = csr_matrix(user_movie_matrix.fillna(0).values)

# Create the Streamlit page
st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬")
st.title("🎬 Movie Recommendation System")
# Display a short project description
st.markdown(
    "A Hybrid Recommendation System using Content-Based "
    "and Collaborative Filtering."
)
st.write("Discover movies you might enjoy!")

# Let the user select a movie and enter a user ID
movie_title = st.selectbox("Select a movie", movies["title"].tolist())
user_id = st.number_input("Enter User ID", min_value=1, max_value=943, value=1)

# Generate recommendations when the button is clicked
if st.button("Recommend Movies"):

    matches = movies.index[movies["title"] == movie_title]
    movie_index = matches[0]
    movie_id = movies.iloc[movie_index]["movie_id"]

    content_scores = pd.Series(cosine_sim[movie_index], index=movies["movie_id"])

    user_index = user_movie_matrix.index.get_loc(user_id)

    distances, indices = knn_model.kneighbors(
        user_movie_sparse[user_index], n_neighbors=6
    )

    similar_users = user_movie_matrix.index[indices.flatten()[1:]]
    average_ratings = user_movie_matrix.loc[similar_users].mean(axis=0)

    collaborative_scores = (average_ratings - 1) / 4

    hybrid_scores = (
        0.5 * content_scores
        + 0.5 * collaborative_scores.reindex(content_scores.index).fillna(0)
    )

    rated_movies = user_movie_matrix.loc[user_id].dropna().index
    hybrid_scores = hybrid_scores.drop(index=movie_id, errors="ignore")
    hybrid_scores = hybrid_scores.drop(index=rated_movies, errors="ignore")

    top_movies = hybrid_scores.sort_values(ascending=False).head(5)

    # Display the recommended movie titles and genres
    recommendations = movies[movies["movie_id"].isin(top_movies.index)]
    st.subheader("Recommended Movies")
    st.dataframe(recommendations[["title", "genres"]])
