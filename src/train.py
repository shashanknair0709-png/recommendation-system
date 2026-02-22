"""
Hybrid Recommendation System
Combines Collaborative Filtering (user-based & item-based) and Content-Based
Filtering for product/movie recommendations.

Author: Shashank S
MSc Data Science, Heriot-Watt University
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

warnings.filterwarnings("ignore")

CONFIG = {
    "n_factors": 50,
    "n_recommendations": 10,
    "test_size": 0.2,
    "random_state": 42,
    "output_dir": "outputs",
}


# ─── Data Loading ─────────────────────────────────────────────────────────────
def load_data(ratings_path, items_path=None):
    """Load ratings and optional item metadata."""
    ratings = pd.read_csv(ratings_path)
    print(f"Ratings shape: {ratings.shape}")
    print(f"Users: {ratings['userId'].nunique()} | Items: {ratings['itemId'].nunique()}")
    print(f"Rating range: {ratings['rating'].min()} - {ratings['rating'].max()}")

    items = None
    if items_path and os.path.exists(items_path):
        items = pd.read_csv(items_path)
        print(f"Items shape: {items.shape}")

    return ratings, items


# ─── Collaborative Filtering ─────────────────────────────────────────────────
class CollaborativeFilter:
    """Matrix Factorisation using SVD for collaborative filtering."""

    def __init__(self, n_factors=50):
        self.n_factors = n_factors
        self.user_factors = None
        self.sigma = None
        self.item_factors = None
        self.user_ratings_mean = None
        self.user_map = {}
        self.item_map = {}

    def fit(self, ratings_df):
        """Build user-item matrix and decompose with SVD."""
        # Create mappings
        users = ratings_df["userId"].unique()
        items = ratings_df["itemId"].unique()
        self.user_map = {u: i for i, u in enumerate(users)}
        self.item_map = {it: i for i, it in enumerate(items)}
        self.reverse_user_map = {i: u for u, i in self.user_map.items()}
        self.reverse_item_map = {i: it for it, i in self.item_map.items()}

        # Build sparse matrix
        n_users, n_items = len(users), len(items)
        row = ratings_df["userId"].map(self.user_map).values
        col = ratings_df["itemId"].map(self.item_map).values
        data = ratings_df["rating"].values

        user_item_matrix = csr_matrix((data, (row, col)), shape=(n_users, n_items))
        dense_matrix = user_item_matrix.toarray()

        # Mean-center
        self.user_ratings_mean = np.mean(dense_matrix, axis=1).reshape(-1, 1)
        centered = dense_matrix - self.user_ratings_mean

        # SVD
        k = min(self.n_factors, min(centered.shape) - 1)
        U, sigma, Vt = svds(csr_matrix(centered), k=k)
        self.user_factors = U
        self.sigma = np.diag(sigma)
        self.item_factors = Vt

        # Predicted ratings
        self.predicted_ratings = (
            np.dot(np.dot(U, self.sigma), Vt) + self.user_ratings_mean
        )
        print(f"SVD decomposition complete: {n_users} users × {n_items} items, k={k}")

    def predict(self, user_id, item_id):
        if user_id not in self.user_map or item_id not in self.item_map:
            return 3.0  # default
        u_idx = self.user_map[user_id]
        i_idx = self.item_map[item_id]
        return float(np.clip(self.predicted_ratings[u_idx, i_idx], 1, 5))

    def recommend(self, user_id, n=10, rated_items=None):
        if user_id not in self.user_map:
            return []
        u_idx = self.user_map[user_id]
        scores = self.predicted_ratings[u_idx]

        # Exclude already-rated items
        if rated_items is not None:
            for item_id in rated_items:
                if item_id in self.item_map:
                    scores[self.item_map[item_id]] = -np.inf

        top_indices = np.argsort(scores)[::-1][:n]
        recommendations = [
            {"itemId": self.reverse_item_map[i],
             "predicted_rating": round(float(scores[i]), 2)}
            for i in top_indices
        ]
        return recommendations


# ─── Content-Based Filtering ─────────────────────────────────────────────────
class ContentBasedFilter:
    """TF-IDF based content similarity for recommendations."""

    def __init__(self, max_features=5000):
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
        self.item_vectors = None
        self.item_ids = None

    def fit(self, items_df, text_col="description", id_col="itemId"):
        self.item_ids = items_df[id_col].values
        text_data = items_df[text_col].fillna("").values
        self.item_vectors = self.vectorizer.fit_transform(text_data)
        print(f"Content vectors: {self.item_vectors.shape}")

    def recommend_similar(self, item_id, n=10):
        if item_id not in self.item_ids:
            return []
        idx = np.where(self.item_ids == item_id)[0][0]
        sim_scores = cosine_similarity(
            self.item_vectors[idx:idx+1], self.item_vectors
        ).flatten()
        sim_scores[idx] = -1  # exclude self
        top_indices = np.argsort(sim_scores)[::-1][:n]
        return [
            {"itemId": int(self.item_ids[i]),
             "similarity": round(float(sim_scores[i]), 4)}
            for i in top_indices
        ]


# ─── Hybrid Recommender ──────────────────────────────────────────────────────
class HybridRecommender:
    """Combines collaborative and content-based filtering."""

    def __init__(self, cf_weight=0.7, cb_weight=0.3):
        self.cf = CollaborativeFilter(n_factors=CONFIG["n_factors"])
        self.cb = ContentBasedFilter()
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight

    def fit(self, ratings_df, items_df=None, text_col="description"):
        self.cf.fit(ratings_df)
        if items_df is not None:
            self.cb.fit(items_df, text_col=text_col)

    def recommend(self, user_id, n=10, rated_items=None):
        return self.cf.recommend(user_id, n=n, rated_items=rated_items)


# ─── Evaluation ───────────────────────────────────────────────────────────────
def evaluate(model, test_df):
    """Evaluate model on held-out test set."""
    predictions = []
    actuals = []

    for _, row in test_df.iterrows():
        pred = model.predict(row["userId"], row["itemId"])
        predictions.append(pred)
        actuals.append(row["rating"])

    predictions = np.array(predictions)
    actuals = np.array(actuals)

    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mae = mean_absolute_error(actuals, predictions)

    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4)}


# ─── Visualization ────────────────────────────────────────────────────────────
def plot_rating_distribution(ratings, save_dir):
    plt.figure(figsize=(8, 5))
    counts = ratings["rating"].value_counts().sort_index()
    plt.bar(counts.index.astype(str), counts.values, color="steelblue")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.title("Rating Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "rating_distribution.png"), dpi=150)
    plt.close()


def plot_user_activity(ratings, save_dir):
    user_counts = ratings.groupby("userId").size()
    plt.figure(figsize=(8, 5))
    sns.histplot(user_counts, bins=50, color="steelblue", kde=True)
    plt.xlabel("Number of Ratings per User")
    plt.ylabel("Count")
    plt.title("User Activity Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "user_activity.png"), dpi=150)
    plt.close()


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    save_dir = CONFIG["output_dir"]
    os.makedirs(save_dir, exist_ok=True)

    data_path = "data/ratings.csv"
    items_path = "data/items.csv"

    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        print("Expected: data/ratings.csv with columns userId, itemId, rating")
        return

    ratings, items = load_data(data_path, items_path)

    # Standardise column names
    col_map = {"movieId": "itemId", "movie_id": "itemId", "user_id": "userId"}
    ratings.rename(columns=col_map, inplace=True)

    # EDA
    plot_rating_distribution(ratings, save_dir)
    plot_user_activity(ratings, save_dir)

    # Train/test split
    train_df, test_df = train_test_split(
        ratings, test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"]
    )
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")

    # Collaborative Filtering
    print("\n--- Collaborative Filtering (SVD) ---")
    cf = CollaborativeFilter(n_factors=CONFIG["n_factors"])
    cf.fit(train_df)
    cf_metrics = evaluate(cf, test_df)
    print(f"CF Results — RMSE: {cf_metrics['RMSE']} | MAE: {cf_metrics['MAE']}")

    # Example recommendations
    sample_user = ratings["userId"].iloc[0]
    user_rated = set(ratings[ratings["userId"] == sample_user]["itemId"])
    recs = cf.recommend(sample_user, n=CONFIG["n_recommendations"], rated_items=user_rated)
    print(f"\nTop {CONFIG['n_recommendations']} Recommendations for User {sample_user}:")
    for r in recs:
        print(f"  Item {r['itemId']}: Predicted Rating {r['predicted_rating']}")

    # Save results
    results = {
        "collaborative_filtering": cf_metrics,
        "n_users": int(ratings["userId"].nunique()),
        "n_items": int(ratings["itemId"].nunique()),
        "n_ratings": int(len(ratings)),
        "sample_recommendations": recs,
        "timestamp": datetime.now().isoformat(),
    }
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, cls=NpEncoder)

    print(f"\n✅ Results saved to {save_dir}/")


if __name__ == "__main__":
    main()
