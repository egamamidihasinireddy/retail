"""Data ingestion, Pandas analytics, Matplotlib charting, and reporting."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from database import RetailDatabase
from models import Product, Sale, ValidationError


def setup_logger(log_path: str | Path = "retail_errors.log") -> logging.Logger:
    """Configure a file logger for data ingestion and processing errors."""
    logger = logging.getLogger("retail_analyzer")
    logger.setLevel(logging.INFO)
    resolved = str(Path(log_path).resolve())

    # Replace existing file handlers when re-initializing (helpful in tests).
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            handler.close()
            logger.removeHandler(handler)

    file_handler = logging.FileHandler(resolved, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(file_handler)
    return logger


def _read_raw_records(file_path: str | Path) -> List[Dict[str, Any]]:
    """Read raw row dictionaries from a CSV or JSON file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            for key in ("products", "sales", "records", "data"):
                if isinstance(payload.get(key), list):
                    return payload[key]
            return [payload]
        if isinstance(payload, list):
            return payload
        raise ValidationError(f"Unsupported JSON structure in {path.name}.")

    raise ValidationError(f"Unsupported file format '{suffix}'. Please use CSV or JSON.")


def load_products(
    file_path: str | Path,
    logger: Optional[logging.Logger] = None,
) -> Tuple[List[Product], int]:
    """Load and validate Product objects from CSV or JSON."""
    valid_products: List[Product] = []
    seen_ids = set()
    invalid_count = 0

    try:
        rows = _read_raw_records(file_path)
    except Exception as exc:
        if logger:
            logger.error("Failed to read products file '%s': %s", file_path, exc)
        raise

    for idx, row in enumerate(rows, start=1):
        try:
            product = Product.from_dict(row)
            if product.product_id in seen_ids:
                invalid_count += 1
                if logger:
                    logger.warning(
                        "Duplicate product in '%s' row %d: product_id=%s",
                        Path(file_path).name,
                        idx,
                        product.product_id,
                    )
                continue
            seen_ids.add(product.product_id)
            valid_products.append(product)
        except ValidationError as exc:
            invalid_count += 1
            if logger:
                logger.error(
                    "Invalid product in '%s' row %d: %s | raw=%s",
                    Path(file_path).name,
                    idx,
                    exc,
                    row,
                )

    return valid_products, invalid_count


def load_sales(
    file_path: str | Path,
    logger: Optional[logging.Logger] = None,
) -> Tuple[List[Sale], int]:
    """Load and validate Sale objects from CSV or JSON."""
    valid_sales: List[Sale] = []
    invalid_count = 0

    try:
        rows = _read_raw_records(file_path)
    except Exception as exc:
        if logger:
            logger.error("Failed to read sales file '%s': %s", file_path, exc)
        raise

    for idx, row in enumerate(rows, start=1):
        try:
            valid_sales.append(Sale.from_dict(row))
        except ValidationError as exc:
            invalid_count += 1
            if logger:
                logger.error(
                    "Invalid sale in '%s' row %d: %s | raw=%s",
                    Path(file_path).name,
                    idx,
                    exc,
                    row,
                )

    return valid_sales, invalid_count


class RetailAnalyzer:
    """Coordinates ingestion, Pandas analytics, Matplotlib charts, and exports."""

    def __init__(
        self,
        db: RetailDatabase,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.db = db
        self.logger = logger or setup_logger()

    def ingest_files(
        self,
        products_file: Optional[str | Path] = None,
        sales_file: Optional[str | Path] = None,
        reset: bool = False,
    ) -> Dict[str, int]:
        """Load product and/or sales files into SQLite with validation logging."""
        if reset:
            self.db.reset_tables()

        stats = {
            "products_inserted": 0,
            "products_rejected": 0,
            "sales_inserted": 0,
            "sales_rejected": 0,
        }

        if products_file:
            products, invalid_p = load_products(products_file, self.logger)
            inserted_p, skipped_p = self.db.insert_products(products, self.logger)
            stats["products_inserted"] = inserted_p
            stats["products_rejected"] = invalid_p + skipped_p

        if sales_file:
            sales, invalid_s = load_sales(sales_file, self.logger)
            inserted_s, skipped_s = self.db.insert_sales(sales, self.logger)
            stats["sales_inserted"] = inserted_s
            stats["sales_rejected"] = invalid_s + skipped_s

        return stats

    def compute_analytics(self, reorder_level: int = 15, top_n: int = 5) -> Dict[str, Any]:
        """Calculate summary metrics, revenue breakdowns, and low-stock alerts via Pandas."""
        products_df = self.db.fetch_products_df()
        sales_df = self.db.fetch_sales_df()

        if products_df.empty:
            low_stock_df = pd.DataFrame(
                columns=["product_id", "name", "category", "price", "stock", "supplier"]
            )
        else:
            low_stock_df = (
                products_df[products_df["stock"] < reorder_level]
                .sort_values(by=["stock", "product_id"])
                .reset_index(drop=True)
            )

        if sales_df.empty:
            return {
                "summary": {
                    "total_revenue": 0.0,
                    "gross_revenue": 0.0,
                    "total_discount": 0.0,
                    "total_units_sold": 0,
                    "total_transactions": 0,
                    "total_products": int(len(products_df)),
                    "low_stock_count": int(len(low_stock_df)),
                    "reorder_level": int(reorder_level),
                },
                "revenue_by_product": [],
                "top_selling_products": [],
                "monthly_revenue": [],
                "low_stock_products": low_stock_df.to_dict(orient="records"),
            }

        sales_df["gross_revenue"] = (sales_df["unit_price"] * sales_df["quantity"]).round(2)
        sales_df["net_revenue"] = (
            sales_df["gross_revenue"] * (1.0 - sales_df["discount_pct"] / 100.0)
        ).round(2)
        sales_df["discount_amount"] = (sales_df["gross_revenue"] - sales_df["net_revenue"]).round(2)
        sales_df["sale_dt"] = pd.to_datetime(sales_df["sale_date"])
        sales_df["month"] = sales_df["sale_dt"].dt.to_period("M")

        # Revenue by product (include zero-sales products so catalog performance is visible)
        grouped_products = (
            sales_df.groupby(["product_id", "product_name", "category"], as_index=False)
            .agg(
                units_sold=("quantity", "sum"),
                transactions=("sale_id", "count"),
                gross_revenue=("gross_revenue", "sum"),
                net_revenue=("net_revenue", "sum"),
            )
        )
        grouped_products["gross_revenue"] = grouped_products["gross_revenue"].round(2)
        grouped_products["net_revenue"] = grouped_products["net_revenue"].round(2)
        grouped_products = grouped_products.sort_values(
            by=["net_revenue", "units_sold"], ascending=[False, False]
        ).reset_index(drop=True)

        top_selling = (
            grouped_products.sort_values(
                by=["units_sold", "net_revenue"], ascending=[False, False]
            )
            .head(top_n)
            .reset_index(drop=True)
        )

        # Monthly revenue: fill missing months between min and max with 0 so zero-sales months show up
        min_month = sales_df["month"].min()
        max_month = sales_df["month"].max()
        full_months = pd.period_range(start=min_month, end=max_month, freq="M")

        monthly_grouped = (
            sales_df.groupby("month", as_index=True)
            .agg(
                units_sold=("quantity", "sum"),
                transactions=("sale_id", "count"),
                net_revenue=("net_revenue", "sum"),
            )
            .reindex(full_months, fill_value=0)
        )
        monthly_grouped.index.name = "month"
        monthly_df = monthly_grouped.reset_index()
        monthly_df["month"] = monthly_df["month"].astype(str)
        monthly_df["net_revenue"] = monthly_df["net_revenue"].round(2)
        monthly_df["units_sold"] = monthly_df["units_sold"].astype(int)
        monthly_df["transactions"] = monthly_df["transactions"].astype(int)

        return {
            "summary": {
                "total_revenue": round(float(sales_df["net_revenue"].sum()), 2),
                "gross_revenue": round(float(sales_df["gross_revenue"].sum()), 2),
                "total_discount": round(float(sales_df["discount_amount"].sum()), 2),
                "total_units_sold": int(sales_df["quantity"].sum()),
                "total_transactions": int(len(sales_df)),
                "total_products": int(len(products_df)),
                "low_stock_count": int(len(low_stock_df)),
                "reorder_level": int(reorder_level),
            },
            "revenue_by_product": grouped_products.to_dict(orient="records"),
            "top_selling_products": top_selling.to_dict(orient="records"),
            "monthly_revenue": monthly_df.to_dict(orient="records"),
            "low_stock_products": low_stock_df.to_dict(orient="records"),
        }

    def generate_charts(
        self,
        analytics: Dict[str, Any],
        output_dir: str | Path = "output/charts",
    ) -> Dict[str, str]:
        """Generate Matplotlib charts for monthly sales and top products."""
        chart_dir = Path(output_dir)
        chart_dir.mkdir(parents=True, exist_ok=True)

        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "axes.edgecolor": "#cbd5e1",
                "axes.linewidth": 0.8,
            }
        )

        # 1. Monthly Revenue Chart
        monthly = analytics.get("monthly_revenue", [])
        monthly_path = chart_dir / "monthly_sales.png"
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=140)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")

        if monthly:
            months = [m["month"] for m in monthly]
            revenues = [m["net_revenue"] for m in monthly]
            colors = ["#0d9488" if rev > 0 else "#cbd5e1" for rev in revenues]
            bars = ax.bar(months, revenues, color=colors, width=0.55, zorder=3)
            ax.grid(axis="y", linestyle="--", alpha=0.5, color="#cbd5e1", zorder=0)
            ax.set_title("Monthly Net Revenue", fontsize=12, fontweight="bold", color="#0f172a", pad=12)
            ax.set_ylabel("Revenue (₹)", fontsize=10, color="#334155")
            ax.tick_params(axis="x", labelsize=9, colors="#334155")
            ax.tick_params(axis="y", labelsize=9, colors="#334155")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for bar, rev in zip(bars, revenues):
                label = f"₹{rev:,.0f}" if rev > 0 else "₹0"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(revenues or [1]) * 0.02,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#0f172a",
                )
            ax.set_ylim(0, max(revenues or [10]) * 1.18)
        else:
            ax.text(0.5, 0.5, "No sales data available", ha="center", va="center", color="#64748b")
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(monthly_path, dpi=140)
        plt.close(fig)

        # 2. Top-Selling Products Chart
        top_products = analytics.get("top_selling_products", [])
        top_path = chart_dir / "top_products.png"
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=140)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")

        if top_products:
            ordered = list(reversed(top_products))
            names = [
                p["product_name"][:26] + ("..." if len(p["product_name"]) > 26 else "")
                for p in ordered
            ]
            units = [p["units_sold"] for p in ordered]
            revs = [p["net_revenue"] for p in ordered]
            bars = ax.barh(names, units, color="#0f766e", height=0.55, zorder=3)
            ax.grid(axis="x", linestyle="--", alpha=0.5, color="#cbd5e1", zorder=0)
            ax.set_title("Top-Selling Products (Units Sold)", fontsize=12, fontweight="bold", color="#0f172a", pad=12)
            ax.set_xlabel("Units Sold", fontsize=10, color="#334155")
            ax.tick_params(axis="x", labelsize=9, colors="#334155")
            ax.tick_params(axis="y", labelsize=9, colors="#334155")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            max_u = max(units or [1])
            for bar, u, rev in zip(bars, units, revs):
                ax.text(
                    bar.get_width() + max_u * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    f"{u} units (₹{rev:,.2f})",
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color="#0f172a",
                )
            ax.set_xlim(0, max_u * 1.38)
        else:
            ax.text(0.5, 0.5, "No sales data available", ha="center", va="center", color="#64748b")
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(top_path, dpi=140)
        plt.close(fig)

        return {
            "monthly_sales": str(monthly_path),
            "top_products": str(top_path),
        }

    def export_low_stock_csv(
        self,
        reorder_level: int = 15,
        output_path: str | Path = "output/low_stock_products.csv",
    ) -> Path:
        """Export products below reorder_level to a CSV file."""
        analytics = self.compute_analytics(reorder_level=reorder_level)
        low_stock = analytics["low_stock_products"]
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(
            low_stock,
            columns=["product_id", "name", "category", "price", "stock", "supplier"],
        )
        df.to_csv(dest, index=False)
        return dest

    def generate_text_report(
        self,
        analytics: Dict[str, Any],
        output_path: str | Path = "output/sales_inventory_report.txt",
    ) -> Path:
        """Write a clean sales and inventory summary report."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        summary = analytics["summary"]

        lines = [
            "=========================================================",
            "           RETAIL SALES & INVENTORY REPORT",
            "=========================================================",
            f"Total Products       : {summary['total_products']}",
            f"Total Transactions   : {summary['total_transactions']}",
            f"Total Units Sold     : {summary['total_units_sold']}",
            f"Gross Revenue        : ₹{summary['gross_revenue']:,.2f}",
            f"Discounts Applied    : ₹{summary['total_discount']:,.2f}",
            f"Net Total Revenue    : ₹{summary['total_revenue']:,.2f}",
            f"Low-Stock Threshold  : < {summary['reorder_level']} units",
            f"Low-Stock Alerts     : {summary['low_stock_count']} items",
            "",
            "--- MONTHLY REVENUE ---",
        ]
        for row in analytics["monthly_revenue"]:
            lines.append(
                f"  {row['month']}: ₹{row['net_revenue']:>9,.2f}  ({row['units_sold']} units, {row['transactions']} sales)"
            )

        lines.append("")
        lines.append("--- TOP-SELLING PRODUCTS ---")
        for idx, row in enumerate(analytics["top_selling_products"], start=1):
            lines.append(
                f"  {idx}. {row['product_id']} - {row['product_name']}: "
                f"{row['units_sold']} units | ₹{row['net_revenue']:,.2f}"
            )

        lines.append("")
        lines.append(f"--- LOW-STOCK INVENTORY ALERTS (< {summary['reorder_level']}) ---")
        if not analytics["low_stock_products"]:
            lines.append("  All products are sufficiently stocked.")
        else:
            for row in analytics["low_stock_products"]:
                lines.append(
                    f"  [ALERT] {row['product_id']} - {row['name']} | "
                    f"Stock: {row['stock']} | Supplier: {row['supplier']}"
                )

        dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return dest
