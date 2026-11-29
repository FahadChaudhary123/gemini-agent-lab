import sqlite3

from users import find_user, page_of


def make_db():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, name TEXT)")
    db.execute("INSERT INTO users (email, name) VALUES ('ann@example.com', 'Ann Lee')")
    return db


def test_find_user():
    assert find_user(make_db(), "ann@example.com")[2] == "Ann Lee"


def test_first_page():
    assert page_of(list(range(50)), 1, 20) == list(range(20))
