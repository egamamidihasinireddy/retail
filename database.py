"""SQLite persistence layer for Retail Sales and Inventory Analysis."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd

from models import Product, Sale, ValidationError


class RetailDatabase:
    """Manages SQLite storage, product search/update, and DataFrame queries."""

    def __init__(self, db_path: str | Path = "retail.db") -> None:
        self.db_path = Path(db_path)
        self.initialize_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create products and sales tables if they do not already exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS products (
                    product_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    price REAL NOT NULL CHECK (price > 0),
                    stock INTEGER NOT NULL CHECK (stock >= 0),
                    supplier TEXT NOT NULL DEFAULT 'General Supplier'
                );

                CREATE TABLE IF NOT EXISTS sales (
                    sale_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL,
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    sale_date TEXT NOT NULL,
                    discount_pct REAL NOT NULL DEFAULT 0.0 CHECK (discount_pct >= 0 AND discount_pct <= 100),
                    FOREIGN KEY (product_id) REFERENCES products(product_id)
                        ON UPDATE CASCADE
                        ON DELETE RESTRICT
                );
                """
            )

    def reset_tables(self) -> None:
        """Remove all rows from sales and products tables."""
        with self._connect() as conn:
            conn.execute("DELETE FROM sales;")
            conn.execute("DELETE FROM products;")

    def insert_products(
        self,
        products: List[Product],
        logger: Optional[logging.Logger] = None,
    ) -> Tuple[int, int]:
        """Insert valid products while rejecting duplicates."""
        inserted = 0
        skipped = 0
        with self._connect() as conn:
            for product in products:
                try:
                    conn.execute(
                        """
                        INSERT INTO products (product_id, name, category, price, stock, supplier)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            product.product_id,
                            product.name,
                            product.category,
                            product.price,
                            product.stock,
                            product.supplier,
                        ),
                    )
                    inserted += 1
                except sqlite3.IntegrityError:
                    skipped += 1
                    if logger:
                        logger.warning(
                            "Duplicate product skipped: product_id=%s (%s)",
                            product.product_id,
                            product.name,
                        )
        return inserted, skipped

    def insert_sales(
        self,
        sales: List[Sale],
        logger: Optional[logging.Logger] = None,
    ) -> Tuple[int, int]:
        """Insert valid sales whose product_id exists in the products table."""
        inserted = 0
        skipped = 0
        with self._connect() as conn:
            known_ids = {
                row["product_id"]
                for row in conn.execute("SELECT product_id FROM products;").fetchall()
            }
            for sale in sales:
                if sale.product_id not in known_ids:
                    skipped += 1
                    if logger:
                        logger.error(
                            "Sale rejected (unknown product_id): sale_id=%s, product_id=%s",
                            sale.sale_id,
                            sale.product_id,
                        )
                    continue
                try:
                    conn.execute(
                        """
                        INSERT INTO sales (sale_id, product_id, quantity, sale_date, discount_pct)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            sale.sale_id,
                            sale.product_id,
                            sale.quantity,
                            sale.sale_date,
                            sale.discount_pct,
                        ),
                    )
                    inserted += 1
                except sqlite3.IntegrityError:
                    skipped += 1
                    if logger:
                        logger.warning(
                            "Duplicate sale skipped: sale_id=%s",
                            sale.sale_id,
                        )
        return inserted, skipped

    def get_product(self, product_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single product by product_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM products WHERE product_id = ?;",
                (product_id.strip().upper(),),
            ).fetchone()
            return dict(row) if row else None

    def search_products(self, query: str = "") -> List[Dict[str, Any]]:
        """Search products by ID, name, category, or supplier."""
        term = f"%{query.strip()}%"
        with self._connect() as conn:
            if not query.strip():
                rows = conn.execute("SELECT * FROM products ORDER BY product_id;").fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM products
                    WHERE product_id LIKE ?
                       OR name LIKE ?
                       OR category LIKE ?
                       OR supplier LIKE ?
                    ORDER BY product_id;
                    """,
                    (term, term, term, term),
                ).fetchall()
            return [dict(row) for row in rows]

    def update_product(
        self,
        product_id: str,
        price: Optional[float] = None,
        stock: Optional[int] = None,
        supplier: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update price, stock, or supplier for an existing product."""
        pid = product_id.strip().upper()
        existing = self.get_product(pid)
        if not existing:
            raise ValidationError(f"Unknown product_id '{pid}'.")

        new_price = existing["price"] if price is None else float(price)
        new_stock = existing["stock"] if stock is None else int(stock)
        new_supplier = existing["supplier"] if supplier is None else str(supplier).strip()

        if new_price <= 0:
            raise ValidationError("Price must be greater than 0.")
        if new_stock < 0:
            raise ValidationError("Stock cannot be negative.")
        if not new_supplier:
            raise ValidationError("Supplier cannot be empty.")

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE products
                SET price = ?, stock = ?, supplier = ?
                WHERE product_id = ?;
                """,
                (round(new_price, 2), new_stock, new_supplier, pid),
            )
        updated = self.get_product(pid)
        assert updated is not None
        return updated

    def fetch_products_df(self) -> pd.DataFrame:
        """Return all products as a Pandas DataFrame."""
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM products ORDER BY product_id;", conn)

    def fetch_sales_df(self) -> pd.DataFrame:
        """Return all sales joined with product details as a Pandas DataFrame."""
        with self._connect() as conn:
            query = """
                SELECT
                    s.sale_id,
                    s.product_id,
                    p.name AS product_name,
                    p.category,
                    p.price AS unit_price,
                    s.quantity,
                    s.sale_date,
                    s.discount_pct
                FROM sales s
                JOIN products p ON s.product_id = p.product_id
                ORDER BY s.sale_date, s.sale_id;
            """
            return pd.read_sql_query(query, conn)
