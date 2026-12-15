
# Build a modern dark cinematic movie recommendation application
import streamlit as st
import pandas as pd
import pickle
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

# Configure the Streamlit page
st.set_page_config(
    page_title="CineMatch | Movie Recommendations",
    page_icon="🎬",
    layout="wide"
)

# Add custom CSS styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #090909, #171717);
    color: white;
}
header {visibility: hidden;}

.main-title {
    font-size: 48px;
    font-weight: 800;
    color: #f5c542;
    text-align: center;
    margin-top: 20px;
}
.subtitle {
    text-align: center;
    color: #bdbdbd;
    font-size: 17px;
    margin-bottom: 35px;
}
.section-title {
    color: #f5c542;
    font-size: 25px;
    font-weight: bold;
    margin-top: 25px;
}
.movie-card {
    background: #222222;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #393939;
    min-height: 145px;
    margin-bottom: 15px;
}
.movie-card h3 {
    color: #f5c542;
    font-size: 18px;
}
.movie-card p {
    color: #cccccc;
    font-size: 13px;
}
div.stButton > button {
    background: #f5c542;
    color: #111111;
    border-radius: 9px;
    border: none;
    font-weight: bold;
    height: 45px;
    width: 100%;
}
div.stButton > button:hover {
    background: #ffffff;
    color: #111111;
}
</style>
""", unsafe_allow_html=True)

# Load the saved movie dataset and recommendation models
@st.cache_resource
def load_data():
    movie_data = pd.read_csv("models/movies.csv")

    with open("models/recommendation_data.pkl", "rb") as file:
        saved_data = pickle.load(file)

    return movie_data, saved_data

movies, data = load_data()

cosine_sim = data["cosine_sim"]
user_movie_matrix = data["user_movie_matrix"]
knn_model = data["knn_model"]

user_movie_sparse = csr_matrix(user_movie_matrix.fillna(0).values)

# Display the application heading
st.markdown(
    '<div class="main-title">🎬 CineMatch</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Discover movies that match your taste.</div>',
    unsafe_allow_html=True
)

# Create the movie selection and user input section
st.markdown(
    '<div class="section-title">Find Your Next Movie</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns([3, 1])

with col1:
    movie_title = st.selectbox(
        "Choose a movie",
        sorted(movies["title"].dropna().unique())
    )

with col2:
    user_id = st.number_input(
        "MovieLens User ID",
        min_value=1,
        max_value=943,
        value=1,
        step=1
    )

# Generate hybrid movie recommendations
if st.button("✨ Recommend Movies"):

    if user_id not in user_movie_matrix.index:
        st.error("User ID not found. Please enter a valid user ID.")

    else:
        movie_matches = movies.index[
            movies["title"] == movie_title
        ]

        movie_index = movie_matches[0]
        movie_id = movies.iloc[movie_index]["movie_id"]

        # Calculate content-based similarity scores
        content_scores = pd.Series(
            cosine_sim[movie_index],
            index=movies["movie_id"]
        )

        # Find similar users using KNN
        user_index = user_movie_matrix.index.get_loc(user_id)

        distances, indices = knn_model.kneighbors(
            user_movie_sparse[user_index],
            n_neighbors=6
        )

        similar_users = user_movie_matrix.index[
            indices.flatten()[1:]
        ]

        average_ratings = user_movie_matrix.loc[
            similar_users
        ].mean(axis=0)

        # Combine content and collaborative scores
        collaborative_scores = (average_ratings - 1) / 4

        hybrid_scores = (
            0.5 * content_scores
            + 0.5 * collaborative_scores.reindex(
                content_scores.index
            ).fillna(0)
        )

        # Exclude selected and previously rated movies
        rated_movies = user_movie_matrix.loc[user_id].dropna().index

        hybrid_scores = hybrid_scores.drop(
            index=movie_id, errors="ignore"
        )

        hybrid_scores = hybrid_scores.drop(
            index=rated_movies, errors="ignore"
        )

        top_movies = hybrid_scores.sort_values(
            ascending=False
        ).head(5)

        # Display recommendation cards
        recommendations = movies[
            movies["movie_id"].isin(top_movies.index)
        ]

        # Preserve the recommendation ranking
        recommendations = recommendations.set_index(
            "movie_id"
        ).loc[top_movies.index].reset_index()

        st.markdown(
            '<div class="section-title">⭐ Recommended For You</div>',
            unsafe_allow_html=True
        )

        columns = st.columns(5)

        for column, (_, movie) in zip(
            columns, recommendations.iterrows()
        ):
            with column:
                st.markdown(
                    f"""
                    <div class="movie-card">
                        <h3>🎥 {movie['title']}</h3>
                        <p>{movie['genres']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

# Display project information
st.divider()

st.markdown(
    '<div class="section-title">About CineMatch</div>',
    unsafe_allow_html=True
)

st.write("""
CineMatch is a Hybrid Movie Recommendation System that combines
Content-Based Filtering and Collaborative Filtering to suggest
movies based on movie genres and user rating patterns.
""")

info1, info2, info3 = st.columns(3)

info1.metric("Dataset", "MovieLens 100K")
info2.metric("Movies", "1,682")
info3.metric("Recommendation Methods", "2")

st.caption("Built with Python | Pandas | Scikit-learn | Streamlit")
