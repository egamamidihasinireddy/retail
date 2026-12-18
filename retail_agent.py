"""Built-in rule- and Pandas-powered retail inventory & sales assistant agent."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from analyzer import RetailAnalyzer
from database import RetailDatabase


DEFAULT_SUGGESTIONS = [
    "Show all inventory",
    "What needs restocking?",
    "Top selling products",
    "Monthly revenue summary",
    "Any processing errors?",
]


class RetailInventoryAgent:
    """Answers natural-language questions about inventory, sales, alerts, and logs."""

    def __init__(
        self,
        db: RetailDatabase,
        analyzer: RetailAnalyzer,
        log_path: str | Path = "retail_errors.log",
    ) -> None:
        self.db = db
        self.analyzer = analyzer
        self.log_path = Path(log_path)

    def answer(self, question: str, reorder_level: int = 15) -> Dict[str, Any]:
        """Interpret a user question and return a structured live response."""
        text = (question or "").strip()
        if not text:
            return self._overview_response(reorder_level)

        q = text.lower()
        products_df = self.db.fetch_products_df()
        analytics = self.analyzer.compute_analytics(reorder_level=reorder_level)

        # 1. Specific product lookup by ID (e.g. P101) or name match
        matched_product = self._find_mentioned_product(q, products_df)
        if matched_product is not None and not self._is_bulk_intent(q):
            return self._product_detail_response(matched_product, analytics, reorder_level)

        # 2. Processing errors / logs
        if any(k in q for k in ("error", "log", "reject", "invalid", "fail", "duplicate")):
            return self._logs_response()

        # 3. Low-stock / reorder / restock recommendations
        if any(k in q for k in ("low", "reorder", "restock", "alert", "shortage", "running out", "critical")):
            return self._low_stock_response(analytics, reorder_level)

        # 4. Top / best / worst / slow-moving products
        if any(k in q for k in ("top", "best", "popular", "most sold", "worst", "least", "slow", "unsold")):
            return self._product_performance_response(q, products_df, analytics)

        # 5. Monthly / revenue / sales / discount / best month
        if any(k in q for k in ("revenue", "month", "sales", "earn", "income", "discount", "profit", "trend")):
            return self._revenue_response(q, analytics)

        # 6. Category or supplier filter (only if a specific category/supplier is mentioned)
        filtered = self._filter_by_category_or_supplier(q, products_df)
        if filtered is not None:
            label, subset_df = filtered
            return self._inventory_table_response(
                title=f"Inventory matching '{label}'",
                df=subset_df,
                reorder_level=reorder_level,
            )

        # 7. Full inventory / stock / valuation / list all
        if any(k in q for k in ("inventory", "stock", "product", "catalog", "all", "list", "value", "worth", "how many")):
            return self._inventory_table_response(
                title="Complete Inventory Overview",
                df=products_df,
                reorder_level=reorder_level,
            )

        # 8. Greeting or general summary fallback
        return self._overview_response(reorder_level, analytics=analytics)

    def _is_bulk_intent(self, q: str) -> bool:
        return any(word in q for word in ("all", "every", "list", "compare", "top", "low"))

    def _find_mentioned_product(self, q: str, products_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        if products_df.empty:
            return None

        # Match explicit product_id like P101
        id_match = re.search(r"\b(p\d+)\b", q, re.IGNORECASE)
        if id_match:
            pid = id_match.group(1).upper()
            hit = products_df[products_df["product_id"] == pid]
            if not hit.empty:
                return hit.iloc[0].to_dict()

        # Match longest overlapping product name tokens (>= 4 chars)
        q_tokens = set(re.findall(r"[a-z0-9]+", q))
        best_score = 0
        best_row: Optional[Dict[str, Any]] = None
        for _, row in products_df.iterrows():
            name_lower = str(row["name"]).lower()
            if name_lower in q:
                return row.to_dict()
            name_tokens = {t for t in re.findall(r"[a-z0-9]+", name_lower) if len(t) >= 4}
            overlap = len(q_tokens & name_tokens)
            if overlap > best_score:
                best_score = overlap
                best_row = row.to_dict()

        return best_row if best_score >= 1 else None

    def _filter_by_category_or_supplier(
        self, q: str, products_df: pd.DataFrame
    ) -> Optional[tuple[str, pd.DataFrame]]:
        if products_df.empty:
            return None

        for col in ("category", "supplier"):
            for value in products_df[col].dropna().unique():
                val_str = str(value)
                tokens = [t for t in re.findall(r"[a-z0-9]+", val_str.lower()) if len(t) >= 4]
                if val_str.lower() in q or any(t in q for t in tokens):
                    subset = products_df[products_df[col] == val_str]
                    return val_str, subset
        return None

    def _overview_response(
        self,
        reorder_level: int,
        analytics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        data = analytics or self.analyzer.compute_analytics(reorder_level=reorder_level)
        s = data["summary"]
        reply = (
            f"Here is your live shop snapshot:\n"
            f"- Catalog: {s['total_products']} products ({s['low_stock_count']} below {reorder_level} units)\n"
            f"- Sales: {s['total_transactions']} valid transactions, {s['total_units_sold']} units sold\n"
            f"- Net Revenue: ₹{s['total_revenue']:,.2f} (₹{s['total_discount']:,.2f} in discounts)\n\n"
            f"Ask me about all inventory, a specific SKU (like P102), suppliers, low stock, monthly revenue, or error logs."
        )
        return {"reply": reply, "items": [], "suggestions": DEFAULT_SUGGESTIONS}

    def _inventory_table_response(
        self,
        title: str,
        df: pd.DataFrame,
        reorder_level: int,
    ) -> Dict[str, Any]:
        if df.empty:
            return {
                "reply": "There are currently no matching products in the SQLite inventory.",
                "items": [],
                "suggestions": DEFAULT_SUGGESTIONS,
            }

        total_units = int(df["stock"].sum())
        total_value = float((df["price"] * df["stock"]).sum())
        low_count = int((df["stock"] < reorder_level).sum())

        items = [
            {
                "id": row["product_id"],
                "label": row["name"],
                "meta": f"{row['category']} • {row['supplier']}",
                "value": f"{int(row['stock'])} in stock · ₹{float(row['price']):,.2f}",
                "alert": int(row["stock"]) < reorder_level,
            }
            for _, row in df.sort_values(by="product_id").iterrows()
        ]
        reply = (
            f"{title}: {len(df)} products, {total_units} total units in stock, "
            f"total stock value ₹{total_value:,.2f} ({low_count} below reorder level {reorder_level})."
        )
        return {
            "reply": reply,
            "items": items,
            "suggestions": ["What needs restocking?", "Top selling products", "Monthly revenue summary"],
        }

    def _product_detail_response(
        self,
        product: Dict[str, Any],
        analytics: Dict[str, Any],
        reorder_level: int,
    ) -> Dict[str, Any]:
        pid = product["product_id"]
        sales_lookup = {r["product_id"]: r for r in analytics["revenue_by_product"]}
        perf = sales_lookup.get(pid)
        units_sold = perf["units_sold"] if perf else 0
        net_rev = perf["net_revenue"] if perf else 0.0
        stock = int(product["stock"])
        status = "LOW STOCK" if stock < reorder_level else "Healthy"

        reply = (
            f"{pid} — {product['name']} ({product['category']})\n"
            f"- Price: ₹{float(product['price']):,.2f} | Stock: {stock} units ({status})\n"
            f"- Supplier: {product['supplier']}\n"
            f"- Sales performance: {units_sold} units sold, ₹{net_rev:,.2f} net revenue"
        )
        return {
            "reply": reply,
            "items": [],
            "suggestions": ["Show all inventory", "What needs restocking?", "Top selling products"],
        }

    def _low_stock_response(self, analytics: Dict[str, Any], reorder_level: int) -> Dict[str, Any]:
        low = analytics["low_stock_products"]
        if not low:
            return {
                "reply": f"All products are stocked at or above your reorder threshold of {reorder_level} units.",
                "items": [],
                "suggestions": ["Show all inventory", "Top selling products"],
            }

        target = reorder_level * 2
        items = [
            {
                "id": p["product_id"],
                "label": p["name"],
                "meta": f"Supplier: {p['supplier']}",
                "value": f"{p['stock']} left (order +{max(1, target - int(p['stock']))})",
                "alert": True,
            }
            for p in low
        ]
        reply = (
            f"Found {len(low)} low-stock items below {reorder_level} units "
            f"(suggested restock brings each item to {target} units):"
        )
        return {
            "reply": reply,
            "items": items,
            "suggestions": ["Show all inventory", "Monthly revenue summary"],
        }

    def _product_performance_response(
        self,
        q: str,
        products_df: pd.DataFrame,
        analytics: Dict[str, Any],
    ) -> Dict[str, Any]:
        rev_rows = analytics["revenue_by_product"]
        if not rev_rows:
            return {
                "reply": "No sales transactions have been recorded yet.",
                "items": [],
                "suggestions": ["Show all inventory"],
            }

        if any(k in q for k in ("worst", "least", "slow", "unsold")):
            sold_ids = {r["product_id"] for r in rev_rows}
            unsold = products_df[~products_df["product_id"].isin(sold_ids)]
            if not unsold.empty:
                items = [
                    {
                        "id": r["product_id"],
                        "label": r["name"],
                        "meta": f"{r['category']} • {int(r['stock'])} in stock",
                        "value": "0 units sold",
                        "alert": False,
                    }
                    for _, r in unsold.iterrows()
                ]
                return {
                    "reply": f"{len(unsold)} product(s) currently have zero recorded sales:",
                    "items": items,
                    "suggestions": ["Top selling products", "Show all inventory"],
                }

            slowest = sorted(rev_rows, key=lambda r: (r["units_sold"], r["net_revenue"]))[:5]
            items = [
                {
                    "id": r["product_id"],
                    "label": r["product_name"],
                    "meta": r["category"],
                    "value": f"{r['units_sold']} units · ₹{r['net_revenue']:,.2f}",
                    "alert": False,
                }
                for r in slowest
            ]
            return {
                "reply": "Slowest-moving products by units sold:",
                "items": items,
                "suggestions": ["Top selling products", "Show all inventory"],
            }

        top = analytics["top_selling_products"]
        items = [
            {
                "id": r["product_id"],
                "label": r["product_name"],
                "meta": r["category"],
                "value": f"{r['units_sold']} units · ₹{r['net_revenue']:,.2f}",
                "alert": False,
            }
            for r in top
        ]
        leader = top[0]
        reply = (
            f"Top {len(top)} best-selling products by units sold "
            f"(Leader: {leader['product_name']} with {leader['units_sold']} units):"
        )
        return {
            "reply": reply,
            "items": items,
            "suggestions": ["Slowest products", "Monthly revenue summary", "What needs restocking?"],
        }

    def _revenue_response(self, q: str, analytics: Dict[str, Any]) -> Dict[str, Any]:
        s = analytics["summary"]
        monthly = analytics["monthly_revenue"]
        if not monthly:
            return {
                "reply": "No sales revenue recorded yet.",
                "items": [],
                "suggestions": ["Show all inventory"],
            }

        best_month = max(monthly, key=lambda m: m["net_revenue"])
        zero_months = [m["month"] for m in monthly if m["net_revenue"] == 0]
        zero_note = f" Zero-sales month(s): {', '.join(zero_months)}." if zero_months else ""

        items = [
            {
                "id": m["month"],
                "label": f"{m['transactions']} transaction(s)",
                "meta": f"{m['units_sold']} units sold",
                "value": f"₹{m['net_revenue']:,.2f}",
                "alert": m["net_revenue"] == 0,
            }
            for m in monthly
        ]
        reply = (
            f"Total net revenue is ₹{s['total_revenue']:,.2f} across {s['total_transactions']} orders "
            f"(gross ₹{s['gross_revenue']:,.2f}, discounts ₹{s['total_discount']:,.2f}). "
            f"Peak month: {best_month['month']} (₹{best_month['net_revenue']:,.2f}).{zero_note}"
        )
        return {
            "reply": reply,
            "items": items,
            "suggestions": ["Top selling products", "What needs restocking?", "Any processing errors?"],
        }

    def _logs_response(self) -> Dict[str, Any]:
        if not self.log_path.exists():
            return {
                "reply": "No processing error log file exists yet.",
                "items": [],
                "suggestions": DEFAULT_SUGGESTIONS,
            }

        lines = [line.strip() for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            return {
                "reply": "No processing errors or rejected rows are currently logged.",
                "items": [],
                "suggestions": DEFAULT_SUGGESTIONS,
            }

        recent = list(reversed(lines[-8:]))
        items = [
            {
                "id": "LOG",
                "label": line.split("] ", 1)[-1].split(" | raw=")[0],
                "meta": line[:19],
                "value": "Logged",
                "alert": "[ERROR]" in line or "[WARNING]" in line,
            }
            for line in recent
        ]
        return {
            "reply": f"Found {len(lines)} logged validation/processing event(s) in retail_errors.log:",
            "items": items,
            "suggestions": ["Show all inventory", "What needs restocking?"],
        }
