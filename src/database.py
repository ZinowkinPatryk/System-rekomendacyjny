import sqlite3
from pathlib import Path


class Database:
    def __init__(self, name: str = "testowa", path: str = "../database"):
        self.name = name
        self.path = Path(path)
        self.db_file = self.path / f"{self.name}.db"
        if not self.db_file.is_file():
            self.create_db(self.db_file)

    @staticmethod
    def create_db(name):
        with sqlite3.connect(f"{name}") as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS games (
                app_id INTEGER PRIMARY KEY, 
                name TEXT NOT NULL,
                platforms TEXT NOT NULL, 
                data_release DATETIME NOT NULL, 
                price_pln REAL NOT NULL,
                positive_reviews INTEGER NOT NULL,
                negative_reviews INTEGER NOT NULL, 
                positive_ratio REAL NOT NULL,
                negative_ratio REAL NOT NULL )""")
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
                    FOREIGN KEY (steam_id) REFERENCES users(steam_id))""")
            cursor.execute("""
                        CREATE TABLE IF NOT EXISTS users (
                            steam_id INTEGER PRIMARY KEY AUTOINCREMENT,
                            reviews_number INTEGER NOT NULL)""")

    @staticmethod
    def add_data(db_path, table_name: str, data_row: dict):
        allowed_tables = {"games", "users", "recommendation"}
        if table_name not in allowed_tables:
            raise ValueError(f"WRONG TABLE: {table_name}")
        columns = ", ".join(data_row.keys())
        placeholders = ", ".join(f":{col}" for col in data_row.keys())
        sql = f"INSERT OR IGNORE INTO {table_name} ({columns}) VALUES ({placeholders})"
        with sqlite3.connect(db_path) as conn:
            conn.execute(sql, data_row)

    @staticmethod
    def get_data(db_path, table_name: str, where: dict | None = None, limit: int | None = None,) -> list[dict]:
        allowed_tables = {"games", "users", "recommendation"}
        if table_name not in allowed_tables:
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
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(sql, params)
            return [dict(row) for row in cursor.fetchall()]


if __name__ == "__main__":
    database_manager = Database()
