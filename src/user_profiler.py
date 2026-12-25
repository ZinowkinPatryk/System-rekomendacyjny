import json
import numpy as np
import pandas as pd


class UserProfileBuilder:
    def __init__(self, db, games_df, tfidf_matrix):
        self.db = db
        self.games_df = games_df
        self.tfidf_matrix = tfidf_matrix
        self.app_id_to_idx = {
            int(row["app_id"]): idx
            for idx, row in games_df.iterrows()
            if pd.notnull(row.get("app_id"))
        }

    def build_and_save_profile(self, steam_id: int) -> dict | None:
        reviews = self.db.get_data("recommendation", where={"steam_id": steam_id})
        if not reviews:
            return None
        liked_ids = []
        vectors = []
        weights = []
        total_hours = 0.0
        for rev in reviews:
            total_hours += float(rev["hours"])
            if rev["is_recommended"] == 1 and rev["game_id"] in self.app_id_to_idx:
                idx = self.app_id_to_idx[rev["game_id"]]
                liked_ids.append(rev["game_id"])
                vectors.append(self.tfidf_matrix[idx].toarray().flatten())
                weights.append(np.log1p(float(rev["hours"])))
        if not vectors:
            return None
        profile_vec = np.average(vectors, axis=0, weights=weights)
        norm = np.linalg.norm(profile_vec)
        if norm > 0:
            profile_vec = profile_vec / norm
        profile_row = {
            "steam_id": steam_id,
            "liked_games": json.dumps(liked_ids),
            "avg_hours": round(total_hours / len(reviews), 2),
            "total_reviews": len(reviews),
            "profile_vector": json.dumps(profile_vec.tolist()),
        }
        self.db.add_data("user_profiles", profile_row)
        return profile_row

    def get_or_create_profile(self, steam_id: int) -> dict | None:
        cached = self.db.get_data("user_profiles", where={"steam_id": steam_id}, limit=1)
        if cached:
            profile = cached[0]
        else:
            profile = self.build_and_save_profile(steam_id)

        if not profile:
            return None
        return {
            "steam_id": profile["steam_id"],
            "liked_games": json.loads(profile["liked_games"]),
            "avg_hours": profile["avg_hours"],
            "total_reviews": profile["total_reviews"],
            "profile_vector": np.array(json.loads(profile["profile_vector"])),
        }

    def build_all_profiles(self, batch_size: int = 500):
        users = self.db.get_data("users")
        batch = []
        for i, user in enumerate(users, start=1):
            steam_id = user["steam_id"]
            if self.db.get_data("user_profiles", where={"steam_id": steam_id}, limit=1):
                continue
            reviews = self.db.get_data("recommendation", where={"steam_id": steam_id})
            if not reviews:
                continue
            liked_ids, vectors, weights = [], [], []
            total_hours = 0.0
            for rev in reviews:
                total_hours += float(rev["hours"])
                if rev["is_recommended"] == 1 and rev["game_id"] in self.app_id_to_idx:
                    idx = self.app_id_to_idx[rev["game_id"]]
                    liked_ids.append(rev["game_id"])
                    vectors.append(self.tfidf_matrix[idx].toarray().flatten())
                    weights.append(np.log1p(float(rev["hours"])))
            if not vectors:
                continue
            profile_vec = np.average(vectors, axis=0, weights=weights)
            norm = np.linalg.norm(profile_vec)
            if norm > 0:
                profile_vec = profile_vec / norm
            batch.append({
                "steam_id": steam_id,
                "liked_games": json.dumps(liked_ids),
                "avg_hours": round(total_hours / len(reviews), 2),
                "total_reviews": len(reviews),
                "profile_vector": json.dumps(profile_vec.tolist()),
            })
            if len(batch) >= batch_size:
                self.db.add_many_data("user_profiles", batch)
                batch.clear()
                print(f"Przetworzono {i}/{len(users)} użytkowników...")
        if batch:
            self.db.add_many_data("user_profiles", batch)
        print("Gotowe — wszystkie profile zapisane w bazie.")

