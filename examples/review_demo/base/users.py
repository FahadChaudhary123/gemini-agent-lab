"""User lookups for the admin API."""
import sqlite3

PAGE_SIZE = 20


def connect(path: str = "app.db") -> sqlite3.Connection:
    return sqlite3.connect(path)


def find_user(db: sqlite3.Connection, email: str):
    if not email:
        raise ValueError("email is required")
    return db.execute("SELECT id, email, name FROM users WHERE email = ?", (email,)).fetchone()


def page_of(items: list, page: int, size: int = PAGE_SIZE) -> list:
    """page 1 = the first `size` items."""
    start = (page - 1) * size
    return items[start:start + size]
