"""SQLite persistence layer for Retail Sales and Inventory Analysis."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import logging
import re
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

    def record_bill(
        self,
        items: List[Dict[str, Any]],
        sale_date: Optional[str] = None,
        discount_pct: float = 0.0,
    ) -> Dict[str, Any]:
        """Record a multi-item customer bill atomically and deduct product stock."""
        if not items:
            raise ValidationError("Bill must contain at least one product.")

        bill_date = (sale_date or "").strip() or datetime.now().strftime("%Y-%m-%d")
        try:
            discount = round(float(discount_pct), 2)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"Invalid discount_pct: {discount_pct!r}") from exc
        if discount < 0 or discount > 100:
            raise ValidationError("Discount must be between 0 and 100.")

        merged_qty: Dict[str, int] = {}
        for entry in items:
            pid = str(entry.get("product_id", "")).strip().upper()
            if not pid:
                raise ValidationError("Each bill item requires a product_id.")
            try:
                qty_float = float(entry.get("quantity", 0))
                if not qty_float.is_integer():
                    raise ValueError
                qty = int(qty_float)
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"Invalid quantity for {pid}: {entry.get('quantity')!r}") from exc
            if qty <= 0:
                raise ValidationError(f"Quantity for {pid} must be greater than 0.")
            merged_qty[pid] = merged_qty.get(pid, 0) + qty

        with self._connect() as conn:
            # Generate sequential S-prefixed sale IDs without colliding with existing records.
            existing_ids = conn.execute("SELECT sale_id FROM sales;").fetchall()
            max_num = 1000
            for row in existing_ids:
                match = re.fullmatch(r"S(\d+)", str(row["sale_id"]).upper())
                if match:
                    max_num = max(max_num, int(match.group(1)))

            receipt_items: List[Dict[str, Any]] = []
            gross_total = 0.0
            net_total = 0.0

            for pid, qty in merged_qty.items():
                prod = conn.execute(
                    "SELECT product_id, name, price, stock FROM products WHERE product_id = ?;",
                    (pid,),
                ).fetchone()
                if not prod:
                    raise ValidationError(f"Unknown product_id '{pid}'.")
                available = int(prod["stock"])
                if available < qty:
                    raise ValidationError(
                        f"Insufficient stock for {pid} ({prod['name']}): requested {qty}, available {available}."
                    )

                max_num += 1
                sale_id = f"S{max_num}"
                sale = Sale.from_dict(
                    {
                        "sale_id": sale_id,
                        "product_id": pid,
                        "quantity": qty,
                        "sale_date": bill_date,
                        "discount_pct": discount,
                    }
                )

                conn.execute(
                    """
                    INSERT INTO sales (sale_id, product_id, quantity, sale_date, discount_pct)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (sale.sale_id, sale.product_id, sale.quantity, sale.sale_date, sale.discount_pct),
                )
                conn.execute(
                    "UPDATE products SET stock = stock - ? WHERE product_id = ?;",
                    (sale.quantity, sale.product_id),
                )

                unit_price = float(prod["price"])
                line_gross = round(unit_price * sale.quantity, 2)
                line_net = sale.calculate_revenue(unit_price)
                gross_total = round(gross_total + line_gross, 2)
                net_total = round(net_total + line_net, 2)
                receipt_items.append(
                    {
                        "sale_id": sale.sale_id,
                        "product_id": sale.product_id,
                        "name": prod["name"],
                        "unit_price": unit_price,
                        "quantity": sale.quantity,
                        "gross": line_gross,
                        "net": line_net,
                    }
                )

        return {
            "bill_date": bill_date,
            "discount_pct": discount,
            "items": receipt_items,
            "gross_total": gross_total,
            "discount_total": round(gross_total - net_total, 2),
            "net_total": net_total,
        }

    def fetch_recent_sales(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return recent sales transactions joined with product info, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.sale_id,
                    s.product_id,
                    p.name AS product_name,
                    p.category,
                    p.price AS unit_price,
                    s.quantity,
                    s.sale_date,
                    s.discount_pct,
                    ROUND(p.price * s.quantity * (1.0 - s.discount_pct / 100.0), 2) AS net_revenue
                FROM sales s
                JOIN products p ON s.product_id = p.product_id
                ORDER BY s.sale_date DESC, s.sale_id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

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
