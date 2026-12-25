import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error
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
        df = df.copy()
        df["short_description"] = df["short_description"].fillna("")
        genre_col = "genre" if "genre" in df.columns else "genres"
        df[genre_col] = df[genre_col].fillna("")
        df = df.reset_index(drop=True)
        df["combined_features"] = df["short_description"] + " " + df[genre_col]
        vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
        tfidf_matrix = vectorizer.fit_transform(df["combined_features"])
        return df, vectorizer, tfidf_matrix

    @staticmethod
    def _calc_metrics(y_true, y_pred) -> dict:
        if len(y_true) == 0:
            return {"samples": 0, "MAE": None, "RMSE": None}
        return {
            "samples": len(y_true),
            "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        }

    def recommend_by_item_similarity(self, game_index: int, top_k: int = 5):
        game_vector = self.tfidf_matrix[game_index]
        sim_scores = cosine_similarity(game_vector, self.tfidf_matrix).flatten()
        sorted_indices = sim_scores.argsort()[::-1]
        top_indices = [int(idx) for idx in sorted_indices if idx != game_index][:top_k]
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
            if i == idx or sim_scores[i] <= 0:
                continue
            rec_app_id = int(self._cf_game_ids[i])
            game_row = self.df[self.df["app_id"] == rec_app_id]
            if not game_row.empty and pd.notnull(game_row.iloc[0]["name"]):
                name = game_row.iloc[0]["name"]
            else:
                db_game = self.db.get_data("games", where={"app_id": rec_app_id}, limit=1)
                name = db_game[0]["name"] if db_game and db_game[0].get("name") else f"AppID {rec_app_id}"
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

    def evaluate_all(self, top_k: int = 5, max_samples: int = 500, seed: int = 42) -> dict:
        rng = np.random.default_rng(seed)
        app_to_idx = self.profiler.app_id_to_idx

        games_rows = self.db.get_data("games")
        db_ratios = {
            int(g["app_id"]): float(g["positive_ratio"]) * 100.0
            for g in games_rows
            if pd.notnull(g.get("app_id")) and pd.notnull(g.get("positive_ratio"))
        }

        if "metacritic_score" in self.df.columns:
            item_scores = pd.to_numeric(
                self.df["metacritic_score"], errors="coerce"
            ).to_numpy(dtype=float, copy=True)
        else:
            item_scores = np.full(len(self.df), np.nan, dtype=float)

        for i, aid in enumerate(self.df["app_id"]):
            if np.isnan(item_scores[i]) and pd.notnull(aid):
                aid_int = int(aid)
                if aid_int in db_ratios:
                    item_scores[i] = db_ratios[aid_int]

        rated_indices = np.where(~np.isnan(item_scores))[0]
        if len(rated_indices) == 0:
            return {"status": "error", "message": "BRAK OCEN DO EWALUACJI"}

        sample_indices = (
            rng.choice(rated_indices, size=min(max_samples, len(rated_indices)), replace=False)
            if max_samples
            else rated_indices
        )

        # 1. Cosine Similarity i 2. k-NN
        cos_true, cos_pred = [], []
        knn_true, knn_pred = [], []
        search_k = min(max(top_k * 10, 50), max(1, len(self.df) - 1))

        for idx in sample_indices:
            idx = int(idx)
            for fn, yt, yp in (
                    (self.recommend_by_item_similarity, cos_true, cos_pred),
                    (self.recommend_by_knn, knn_true, knn_pred),
            ):
                nbr_idxs, sims = fn(idx, top_k=search_k)
                valid_scores, valid_sims = [], []
                for n_idx, sim in zip(nbr_idxs, sims):
                    if sim > 0 and not np.isnan(item_scores[n_idx]):
                        valid_scores.append(item_scores[n_idx])
                        valid_sims.append(sim)
                        if len(valid_scores) == top_k:
                            break
                if valid_sims:
                    yt.append(item_scores[idx])
                    yp.append(float(np.average(valid_scores, weights=valid_sims)))

        # 3. Collaborative Filtering
        if self._cf_matrix is None:
            self._build_cf_matrix()
        cf_true, cf_pred = [], []
        if self._cf_game_ids:
            for app_id in self._cf_game_ids:
                aid_int = int(app_id)
                target_score = db_ratios.get(aid_int)
                if target_score is None and aid_int in app_to_idx and not np.isnan(item_scores[app_to_idx[aid_int]]):
                    target_score = float(item_scores[app_to_idx[aid_int]])
                if target_score is None:
                    continue

                res = self.recommend_by_collaborative(aid_int, top_k=top_k)
                if res.get("status") != "success":
                    continue
                nbr_scores, sims = [], []
                for item in res["results"]:
                    rec_aid = int(item["app_id"])
                    sim = float(item["similarity"])
                    nbr_score = db_ratios.get(rec_aid)
                    if nbr_score is None and rec_aid in app_to_idx and not np.isnan(item_scores[app_to_idx[rec_aid]]):
                        nbr_score = float(item_scores[app_to_idx[rec_aid]])
                    if sim > 0 and nbr_score is not None:
                        nbr_scores.append(nbr_score)
                        sims.append(sim)
                if sims:
                    cf_true.append(target_score)
                    cf_pred.append(float(np.average(nbr_scores, weights=sims)))

        # 4. Content-Based (profil użytkownika — Leave-One-Out)
        cb_true, cb_pred = [], []
        rows = self.db.get_data("recommendation")
        if rows:
            rec_df = pd.DataFrame(rows).drop_duplicates(subset=["steam_id", "game_id"])
            liked_df = rec_df[
                (rec_df["is_recommended"] == 1) & (rec_df["game_id"].isin(app_to_idx))
                ]
            unrated_mask = np.isnan(item_scores)
            for _, group in liked_df.groupby("steam_id"):
                if len(group) < 2:
                    continue
                test_pos = int(rng.integers(len(group)))
                test_gid = int(group.iloc[test_pos]["game_id"])
                target_score = item_scores[app_to_idx[test_gid]]
                if np.isnan(target_score):
                    target_score = db_ratios.get(test_gid, np.nan)
                if np.isnan(target_score):
                    continue

                train_rows = group.drop(group.index[test_pos])
                train_idxs = [app_to_idx[int(g)] for g in train_rows["game_id"]]
                hours = np.clip(
                    pd.to_numeric(train_rows["hours"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                    0.0,
                    None,
                )
                weights = 1.0 + np.log1p(hours)
                profile_vec = np.average(
                    self.tfidf_matrix[train_idxs].toarray(), axis=0, weights=weights
                )
                norm = np.linalg.norm(profile_vec)
                if norm == 0:
                    continue
                profile_vec /= norm

                sim_scores = cosine_similarity(profile_vec.reshape(1, -1), self.tfidf_matrix).flatten()
                sim_scores[unrated_mask] = -1.0
                for t_idx in train_idxs:
                    sim_scores[t_idx] = -1.0

                top_idxs = np.argsort(sim_scores)[::-1][:top_k]
                top_sims = sim_scores[top_idxs]
                pos_mask = top_sims > 0
                if np.any(pos_mask):
                    cb_true.append(float(target_score))
                    cb_pred.append(float(np.average(item_scores[top_idxs[pos_mask]], weights=top_sims[pos_mask])))

        base_true = item_scores[sample_indices]
        base_pred = np.full(len(base_true), float(np.nanmean(item_scores)))

        return {
            "baseline_mean": self._calc_metrics(base_true, base_pred),
            "cosine": self._calc_metrics(cos_true, cos_pred),
            "knn": self._calc_metrics(knn_true, knn_pred),
            "collaborative": self._calc_metrics(cf_true, cf_pred),
            "content_based_user": self._calc_metrics(cb_true, cb_pred),
        }

if __name__ == "__main__":
    db = Database()
    system = RecommendationSystem("../dataset/dataset_steam.csv", db)
    system.profiler.build_all_profiles(batch_size=500)
    system._build_cf_matrix()
    valid_ids = set(system.df["app_id"].dropna().astype(int))
    test_app_id, test_name = None, None

    if system._cf_matrix is not None and system._cf_game_ids:
        sim_mat = cosine_similarity(system._cf_matrix)
        np.fill_diagonal(sim_mat, 0)
        for idx in np.argsort(sim_mat.max(axis=1))[::-1]:
            aid = int(system._cf_game_ids[idx])
            if aid in valid_ids:
                name_val = system.df.loc[system.df["app_id"] == aid, "name"].iloc[0]
                if pd.notnull(name_val):
                    test_app_id = aid
                    test_name = name_val
                    break

    if test_name:
        query = f"^{re.escape(test_name)}$"
        print(f"\n=== Gra testowa: {test_name} (app_id={test_app_id}) ===")
        print("\n--- Cosine Similarity ---")
        print(system.recommendation_list(query, algorithm="cosine", top_k=3))
        print("\n--- k-NN ---")
        print(system.recommendation_list(query, algorithm="knn", top_k=3))
        print("\n--- Collaborative Filtering ---")
        print(system.recommend_by_collaborative(app_id=test_app_id, top_k=3))
    else:
        print("Brak wspólnych gier między CSV a bazą CF.")

    sample_profile = db.get_data("user_profiles", limit=1)
    if sample_profile:
        test_steam_id = sample_profile[0]["steam_id"]
        profile = system.profiler.get_or_create_profile(test_steam_id)
        liked_names = system.df[system.df["app_id"].isin(profile["liked_games"])]["name"].tolist()
        print(f"\n--- Content-Based dla gracza {test_steam_id} ---")
        print("Polubione gry:", liked_names)
        print(system.recommend_for_user_content_based(steam_id=test_steam_id, top_k=3))

    print("\n=== Ocena wszystkich algorytmów (MAE / RMSE, skala 0–100) ===")
    metrics = system.evaluate_all(top_k=5, max_samples=500)
    for algo, vals in metrics.items():
        print(f"{algo:20s} | samples={vals['samples']:4d} | MAE={vals['MAE']} | RMSE={vals['RMSE']}")