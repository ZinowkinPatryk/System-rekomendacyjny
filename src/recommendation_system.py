import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from database import Database
from user_profiler import UserProfileBuilder


class RecommendationSystem:
    def __init__(self, csv_path: str, db: Database):
        self.db = db
        self.df = pd.read_csv(csv_path)
        self.df, self.tfidf_vectorizer, self.tfidf_matrix = self._build_tfidf(self.df)
        self.knn_model = NearestNeighbors(metric="cosine", algorithm="brute")
        self.knn_model.fit(self.tfidf_matrix)
        self.profiler = UserProfileBuilder(self.db, self.df, self.tfidf_matrix)
        self._cf_matrix = None
        self._cf_game_ids = None

    @staticmethod
    def _build_tfidf(df: pd.DataFrame):
        if "metacritic_score" in df.columns:
            df = df.dropna(subset=["metacritic_score"])
        df["short_description"] = df["short_description"].fillna("")
        genre_col = "genre" if "genre" in df.columns else "genres"
        df[genre_col] = df[genre_col].fillna("")
        df = df.reset_index(drop=True)
        df["combined_features"] = df["short_description"] + " " + df[genre_col]
        vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
        tfidf_matrix = vectorizer.fit_transform(df["combined_features"])
        return df, vectorizer, tfidf_matrix

    def recommend_by_item_similarity(self, game_index: int, top_k: int = 5):
        game_vector = self.tfidf_matrix[game_index]
        sim_scores = cosine_similarity(game_vector, self.tfidf_matrix).flatten()
        sorted_indices = sim_scores.argsort()[::-1]
        top_indices = [idx for idx in sorted_indices if idx != game_index][:top_k]
        scores = [float(sim_scores[idx]) for idx in top_indices]
        return top_indices, scores

    def recommend_by_knn(self, game_index: int, top_k: int = 5):
        game_vector = self.tfidf_matrix[game_index]
        distances, indices = self.knn_model.kneighbors(game_vector, n_neighbors=top_k + 1)
        distances = distances.flatten()
        indices = indices.flatten()
        top_indices, scores = [], []
        for dist, idx in zip(distances, indices):
            if idx != game_index:
                top_indices.append(int(idx))
                scores.append(float(1 - dist))
            if len(top_indices) == top_k:
                break
        return top_indices, scores

    def recommend_for_user_content_based(self, steam_id: int, top_k: int = 5):
        profile = self.profiler.get_or_create_profile(steam_id)
        if not profile:
            return {"status": "error", "message": "USER PROFILE NOT FOUND"}
        user_vec = profile["profile_vector"].reshape(1, -1)
        sim_scores = cosine_similarity(user_vec, self.tfidf_matrix).flatten()
        sorted_indices = sim_scores.argsort()[::-1]
        liked_set = set(profile["liked_games"])
        col_genre = "genre" if "genre" in self.df.columns else "genres"
        results = []
        for idx in sorted_indices:
            app_id = int(self.df.loc[idx, "app_id"])
            if app_id in liked_set:
                continue
            results.append({
                "app_id": app_id,
                "name": self.df.loc[idx, "name"],
                "genre": self.df.loc[idx, col_genre],
                "similarity": round(float(sim_scores[idx]), 4),
            })
            if len(results) == top_k:
                break

        return {"status": "success", "steam_id": steam_id, "results": results}

    def _build_cf_matrix(self):
        rows = self.db.get_data("recommendation")
        if not rows:
            return
        rec_df = pd.DataFrame(rows)
        rec_df["score"] = np.where(rec_df["is_recommended"] == 1, 1.0 + np.log1p(rec_df["hours"]), 0.0)
        pivot = rec_df.pivot_table(index="game_id", columns="steam_id", values="score", fill_value=0.0)
        self._cf_game_ids = list(pivot.index)
        self._cf_matrix = csr_matrix(pivot.values)

    def recommend_by_collaborative(self, app_id: int, top_k: int = 5):
        if self._cf_matrix is None:
            self._build_cf_matrix()
        if not self._cf_game_ids or app_id not in self._cf_game_ids:
            return {"status": "error", "message": "GAME NOT IN CF MATRIX"}
        idx = self._cf_game_ids.index(app_id)
        sim_scores = cosine_similarity(self._cf_matrix[idx], self._cf_matrix).flatten()
        sorted_indices = sim_scores.argsort()[::-1]
        results = []
        for i in sorted_indices:
            if i == idx:
                continue
            rec_app_id = self._cf_game_ids[i]
            game_row = self.df[self.df["app_id"] == rec_app_id]
            name = game_row.iloc[0]["name"] if not game_row.empty else f"AppID {rec_app_id}"
            results.append({
                "app_id": rec_app_id,
                "name": name,
                "similarity": round(float(sim_scores[i]), 4),
            })
            if len(results) == top_k:
                break
        return {"status": "success", "target_app_id": app_id, "results": results}

    def recommendation_list(self, search_query: str, algorithm: str = "knn", top_k: int = 5):
        match = self.df[self.df["name"].str.contains(search_query, case=False, na=False)]
        if match.empty:
            return {"status": "error", "message": "NOT FOUND"}
        game_index = match.index[0]
        exact_name = self.df.loc[game_index, "name"]
        if algorithm == "cosine":
            indices, scores = self.recommend_by_item_similarity(game_index, top_k=top_k)
        elif algorithm == "knn":
            indices, scores = self.recommend_by_knn(game_index, top_k=top_k)
        else:
            return {"status": "error", "message": "WRONG ALGORITHM"}
        col_genre = "genre" if "genre" in self.df.columns else "genres"
        results = [
            {
                "name": self.df.loc[idx, "name"],
                "genre": self.df.loc[idx, col_genre],
                "similarity": round(score, 4),
            }
            for idx, score in zip(indices, scores)
        ]
        return {"status": "success", "target_game": exact_name, "results": results}


if __name__ == "__main__":
    db = Database()
    system = RecommendationSystem("../dataset/dataset_steam.csv", db)
    system.profiler.build_all_profiles(batch_size=500)
    print("\n--- Cosine Similarity ---")
    print(system.recommendation_list("Cyberpunk 2077", algorithm="cosine", top_k=3))
    print("\n--- k-NN ---")
    print(system.recommendation_list("Cyberpunk 2077", algorithm="knn", top_k=3))
    sample_profile = db.get_data("user_profiles", limit=1)
    if sample_profile:
        test_steam_id = sample_profile[0]["steam_id"]
        print(f"\n--- Content-Based dla gracza {test_steam_id} ---")
        print(system.recommend_for_user_content_based(steam_id=test_steam_id, top_k=3))
    print("\n--- Collaborative Filtering ---")
    print(system.recommend_by_collaborative(app_id=1091500, top_k=3))