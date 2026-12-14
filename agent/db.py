"""A small personal-finance database for the agent under test.

Each test case gets its OWN in-memory database (`new_database`). Thus a case cannot see the data of
another case, and the order of the cases does not change a result. This is the same idea as a
throwaway test user in a real product.

The date is fixed (`TODAY`). An agent that reads "kemarin" (yesterday) must give the same date in
every run, or two runs cannot be compared.
"""

import sqlite3
from datetime import date

TODAY = date(2026, 12, 14)

CATEGORIES = ("Makan", "Transportasi", "Belanja", "Tagihan", "Hiburan", "Gaji", "Lainnya")

SCHEMA = """
create table wallets (
    name text primary key
);
create table transactions (
    id integer primary key autoincrement,
    type text not null check (type in ('expense', 'income')),
    amount integer not null check (amount > 0),
    category text not null,
    wallet text not null references wallets(name),
    note text not null default '',
    date text not null
);
"""

DEFAULT_WALLETS = ("BCA", "GoPay", "Cash")

# (type, amount, category, wallet, note, date)
DEFAULT_TRANSACTIONS = (
    ("income", 8_000_000, "Gaji", "BCA", "gaji November", "2026-11-28"),
    ("expense", 25_000, "Makan", "GoPay", "nasi padang", "2026-12-10"),
    ("expense", 18_000, "Transportasi", "GoPay", "gojek ke kantor", "2026-12-11"),
    ("expense", 350_000, "Tagihan", "BCA", "listrik", "2026-12-12"),
    ("expense", 42_000, "Makan", "Cash", "kopi dan roti", "2026-12-13"),
    ("expense", 150_000, "Hiburan", "BCA", "nonton bioskop", "2026-12-13"),
)


def new_database(
    wallets: tuple[str, ...] = DEFAULT_WALLETS,
    transactions: tuple[tuple, ...] = DEFAULT_TRANSACTIONS,
) -> sqlite3.Connection:
    """Makes a new in-memory database with the seed data of one test case."""
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    connection.executemany("insert into wallets (name) values (?)", [(w,) for w in wallets])
    connection.executemany(
        "insert into transactions (type, amount, category, wallet, note, date) "
        "values (?, ?, ?, ?, ?, ?)",
        transactions,
    )
    connection.commit()
    return connection


def all_transactions(connection: sqlite3.Connection) -> list[dict]:
    """All rows, for the checks that read the final state of the database."""
    rows = connection.execute("select * from transactions order by id").fetchall()
    return [dict(row) for row in rows]
