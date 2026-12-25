import pathlib
import sqlite3
from pathlib import Path
import pandas as pd


class Database:
    ALLOWED_TABLES = {"games", "users", "recommendation", "user_profiles"}

    def __init__(self, name: str = "final", path: str = "../database"):
        self.name = name
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.db_file = self.path / f"{self.name}.db"
        self.create_db(self.db_file)

    @staticmethod
    def create_db(name):
        with sqlite3.connect(name) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS games (
                    app_id INTEGER PRIMARY KEY, 
                    name TEXT NOT NULL,
                    genre TEXT NOT NULL, 
                    platforms TEXT NOT NULL, 
                    release_date DATETIME NOT NULL, 
                    price_pln REAL NOT NULL,
                    positive_reviews INTEGER NOT NULL,
                    negative_reviews INTEGER NOT NULL, 
                    positive_ratio REAL NOT NULL,
                    negative_ratio REAL NOT NULL
                )""")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    steam_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reviews_number INTEGER NOT NULL
                )""")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS recommendation (
                    game_id INTEGER NOT NULL,
                    steam_id INTEGER NOT NULL,
                    helpful INTEGER NOT NULL,
                    funny INTEGER NOT NULL,
                    is_recommended INTEGER NOT NULL,
                    hours REAL NOT NULL,
                    review_id INTEGER PRIMARY KEY,
                    FOREIGN KEY (game_id) REFERENCES games(app_id),
                    FOREIGN KEY (steam_id) REFERENCES users(steam_id)
                )""")
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
            steam_id INTEGER PRIMARY KEY,
            liked_games TEXT NOT NULL,
            avg_hours REAL NOT NULL,
            total_reviews INTEGER NOT NULL,
            profile_vector TEXT NOT NULL,
            FOREIGN KEY (steam_id) REFERENCES users(steam_id))
            """)


    def add_data(self, table_name: str, data_row: dict):
        if table_name not in self.ALLOWED_TABLES:
            raise ValueError(f"WRONG TABLE: {table_name}")
        columns = ", ".join(data_row.keys())
        placeholders = ", ".join(f":{col}" for col in data_row.keys())
        sql = f"INSERT OR IGNORE INTO {table_name} ({columns}) VALUES ({placeholders})"
        with sqlite3.connect(self.db_file) as conn:
            conn.execute(sql, data_row)

    def add_many_data(self, table_name: str, rows: list[dict]):
        if table_name not in self.ALLOWED_TABLES:
            raise ValueError(f"WRONG TABLE: {table_name}")
        if not rows:
            return
        columns = ", ".join(rows[0].keys())
        placeholders = ", ".join(f":{col}" for col in rows[0].keys())
        sql = f"INSERT OR IGNORE INTO {table_name} ({columns}) VALUES ({placeholders})"
        with sqlite3.connect(self.db_file) as conn:
            conn.executemany(sql, rows)

    def get_data(self, table_name: str, where: dict | None = None, limit: int | None = None) -> list[dict]:
        if table_name not in self.ALLOWED_TABLES:
            raise ValueError(f"WRONG TABLE: {table_name}")
        sql = f"SELECT * FROM {table_name}"
        params = {}
        if where:
            conditions = []
            for col in where:
                if not col.isidentifier():
                    raise ValueError(f"Nieprawidłowa nazwa kolumny: {col}")
                conditions.append(f"{col} = :{col}")
            sql += " WHERE " + " AND ".join(conditions)
            params.update(where)
        if limit is not None:
            sql += " LIMIT :_limit"
            params["_limit"] = limit
        with sqlite3.connect(self.db_file) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(sql, params)
            return [dict(row) for row in cursor.fetchall()]


FILE_TO_TABLE = {
    "games_metadata.csv": "games",
    "recommendations.csv": "recommendation",
    "users_information.csv": "users",
}


def get_files(path):
    path = pathlib.Path(path)
    if path.exists():
        return list(path.glob("*.csv"))
    return []


def read_file(pathfile: Path, db_manager: Database, table_name: str):

    df = pd.read_csv(pathfile)
    if "users" in pathfile.name:
        df = df.drop(columns="games_number")
    df = df.where(pd.notnull(df), None)
    rows = df.to_dict(orient="records")
    db_manager.add_many_data(table_name, rows)


if __name__ == "__main__":
    path = "../database/final_data_set"
    files = get_files(path)
    database_manager = Database()
    for file in files:
        table_name = FILE_TO_TABLE.get(file.name)
        if not table_name:
            continue
        read_file(file, database_manager, table_name)
