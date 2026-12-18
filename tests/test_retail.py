"""Unit tests covering validation edge cases, SQLite CRUD, Pandas analytics, and exports."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from analyzer import RetailAnalyzer, load_products, load_sales, setup_logger
from database import RetailDatabase
from models import Product, Sale, ValidationError
from retail_agent import RetailInventoryAgent


class RetailAnalysisTests(unittest.TestCase):
    """Tests for all required syllabus test cases and analytics features."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.db_path = self.tmp_path / "test_retail.db"
        self.log_path = self.tmp_path / "test_errors.log"
        self.logger = setup_logger(self.log_path)
        self.db = RetailDatabase(self.db_path)
        self.analyzer = RetailAnalyzer(self.db, self.logger)

    def tearDown(self) -> None:
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)
        self.tmp.cleanup()

    def test_unknown_product_id_rejected_and_logged(self) -> None:
        """Sales referencing an unknown product_id must be rejected and logged."""
        self.db.insert_products(
            [Product("P101", "Green Tea", "Beverages", 10.0, 20, "Leaf Co.")],
            self.logger,
        )
        sales = [
            Sale("S001", "P101", 2, "2026-01-10"),
            Sale("S002", "P999", 3, "2026-01-11"),
        ]
        inserted, skipped = self.db.insert_sales(sales, self.logger)
        self.assertEqual(inserted, 1)
        self.assertEqual(skipped, 1)
        log_text = self.log_path.read_text(encoding="utf-8")
        self.assertIn("unknown product_id", log_text)
        self.assertIn("P999", log_text)

    def test_negative_quantity_raises_validation_error(self) -> None:
        """Negative or zero quantity must fail Sale validation."""
        with self.assertRaises(ValidationError):
            Sale.from_dict(
                {"sale_id": "S010", "product_id": "P101", "quantity": -4, "sale_date": "2026-01-15"}
            )
        with self.assertRaises(ValidationError):
            Sale.from_dict(
                {"sale_id": "S011", "product_id": "P101", "quantity": 0, "sale_date": "2026-01-15"}
            )

    def test_invalid_date_raises_validation_error(self) -> None:
        """Malformed sale dates must fail Sale validation."""
        with self.assertRaises(ValidationError):
            Sale.from_dict(
                {"sale_id": "S012", "product_id": "P101", "quantity": 2, "sale_date": "2026-15-40"}
            )
        with self.assertRaises(ValidationError):
            Sale.from_dict(
                {"sale_id": "S013", "product_id": "P101", "quantity": 2, "sale_date": "15/01/2026"}
            )

    def test_duplicate_product_rejected_in_file_and_db(self) -> None:
        """Duplicate product IDs in CSV and SQLite must be skipped and logged."""
        csv_file = self.tmp_path / "products_dup.csv"
        csv_file.write_text(
            "product_id,name,category,price,stock,supplier\n"
            "P201,Coffee,Beverages,12.50,15,Roast\n"
            "P201,Coffee Duplicate,Beverages,12.50,10,Roast\n",
            encoding="utf-8",
        )
        products, invalid_count = load_products(csv_file, self.logger)
        self.assertEqual(len(products), 1)
        self.assertEqual(invalid_count, 1)

        # Also verify DB-level duplicate rejection
        inserted, skipped = self.db.insert_products(products, self.logger)
        self.assertEqual((inserted, skipped), (1, 0))
        inserted2, skipped2 = self.db.insert_products(products, self.logger)
        self.assertEqual((inserted2, skipped2), (0, 1))

    def test_missing_price_rejected_and_logged(self) -> None:
        """Products missing a valid price must fail validation and log an error."""
        with self.assertRaises(ValidationError):
            Product.from_dict(
                {
                    "product_id": "P301",
                    "name": "Mystery Snack",
                    "category": "Snacks",
                    "price": "",
                    "stock": 10,
                }
            )

        csv_file = self.tmp_path / "missing_price.csv"
        csv_file.write_text(
            "product_id,name,category,price,stock,supplier\n"
            "P301,Mystery Snack,Snacks,,10,BakeCo\n",
            encoding="utf-8",
        )
        products, invalid_count = load_products(csv_file, self.logger)
        self.assertEqual(len(products), 0)
        self.assertEqual(invalid_count, 1)
        self.assertIn("Missing numeric value for 'price'", self.log_path.read_text(encoding="utf-8"))

    def test_no_sales_for_a_month_shows_zero_revenue(self) -> None:
        """Months without sales between active months must appear with 0 revenue."""
        self.db.insert_products(
            [Product("P101", "Green Tea", "Beverages", 10.0, 30, "Leaf Co.")],
            self.logger,
        )
        self.db.insert_sales(
            [
                Sale("S101", "P101", 3, "2026-01-12", discount_pct=0.0),
                Sale("S102", "P101", 2, "2026-03-19", discount_pct=10.0),
            ],
            self.logger,
        )

        analytics = self.analyzer.compute_analytics(reorder_level=15)
        monthly = {row["month"]: row for row in analytics["monthly_revenue"]}
        self.assertIn("2026-02", monthly)
        self.assertEqual(monthly["2026-02"]["net_revenue"], 0.0)
        self.assertEqual(monthly["2026-02"]["units_sold"], 0)
        # Verify discount calculation: 3*10 + 2*10*0.9 = 48.0
        self.assertEqual(analytics["summary"]["total_revenue"], 48.0)

    def test_empty_sales_handled_gracefully(self) -> None:
        """Analytics must work cleanly even when there are zero sales records."""
        self.db.insert_products(
            [Product("P101", "Green Tea", "Beverages", 10.0, 5, "Leaf Co.")],
            self.logger,
        )
        analytics = self.analyzer.compute_analytics(reorder_level=10)
        self.assertEqual(analytics["summary"]["total_revenue"], 0.0)
        self.assertEqual(analytics["summary"]["low_stock_count"], 1)
        self.assertEqual(analytics["monthly_revenue"], [])

    def test_json_loading_search_update_charts_and_export(self) -> None:
        """Verify JSON ingestion, product search/update, charts, and low-stock CSV export."""
        self.db.insert_products(
            [
                Product("P101", "Green Tea", "Beverages", 8.5, 40, "Leaf Co."),
                Product("P102", "Espresso Beans", "Beverages", 18.0, 7, "RoastCraft"),
            ],
            self.logger,
        )
        json_sales = self.tmp_path / "sales.json"
        json_sales.write_text(
            json.dumps(
                [
                    {"sale_id": "SJ1", "product_id": "P101", "quantity": 4, "sale_date": "2026-04-05", "discount_pct": 0},
                    {"sale_id": "SJ2", "product_id": "P102", "quantity": 2, "sale_date": "2026-04-08", "discount_pct": 10},
                ]
            ),
            encoding="utf-8",
        )
        sales, invalid = load_sales(json_sales, self.logger)
        self.assertEqual((len(sales), invalid), (2, 0))
        self.db.insert_sales(sales, self.logger)

        # Search and update
        found = self.db.search_products("RoastCraft")
        self.assertEqual(len(found), 1)
        updated = self.db.update_product("P102", price=19.5, stock=25)
        self.assertEqual(updated["price"], 19.5)
        self.assertEqual(updated["stock"], 25)

        # Export low-stock CSV (with threshold 30, P102 stock=25 is low)
        export_path = self.analyzer.export_low_stock_csv(
            reorder_level=30,
            output_path=self.tmp_path / "low_stock.csv",
        )
        self.assertTrue(export_path.exists())
        self.assertIn("P102", export_path.read_text(encoding="utf-8"))

        # Charts and report generation
        analytics = self.analyzer.compute_analytics(reorder_level=30)
        charts = self.analyzer.generate_charts(analytics, self.tmp_path / "charts")
        self.assertTrue(Path(charts["monthly_sales"]).exists())
        self.assertTrue(Path(charts["top_products"]).exists())
        report_path = self.analyzer.generate_text_report(analytics, self.tmp_path / "report.txt")
        self.assertTrue(report_path.exists())

    def test_retail_agent_answers_inventory_product_sales_and_logs(self) -> None:
        """Verify RetailInventoryAgent answers inventory, SKU, low-stock, revenue, and log queries."""
        self.db.insert_products(
            [
                Product("P101", "Organic Green Tea", "Beverages", 8.5, 40, "Leaf & Loom Co."),
                Product("P102", "Artisan Espresso Beans", "Beverages", 18.0, 6, "RoastCraft"),
                Product("P103", "Wholegrain Oat Cookies", "Snacks", 4.75, 25, "Golden Crumb"),
            ],
            self.logger,
        )
        self.db.insert_sales(
            [
                Sale("S101", "P101", 5, "2026-01-10", 0.0),
                Sale("S102", "P102", 2, "2026-03-15", 10.0),
            ],
            self.logger,
        )
        self.logger.error("Test error entry for P999")

        agent = RetailInventoryAgent(self.db, self.analyzer, self.log_path)

        all_inv = agent.answer("Show all inventory", reorder_level=15)
        self.assertIn("3 products", all_inv["reply"])
        self.assertEqual(len(all_inv["items"]), 3)

        sku_res = agent.answer("Tell me about P102", reorder_level=15)
        self.assertIn("Artisan Espresso Beans", sku_res["reply"])
        self.assertIn("LOW STOCK", sku_res["reply"])

        low_res = agent.answer("What needs restocking?", reorder_level=15)
        self.assertEqual(len(low_res["items"]), 1)
        self.assertEqual(low_res["items"][0]["id"], "P102")

        rev_res = agent.answer("Monthly revenue summary", reorder_level=15)
        self.assertIn("2026-02", rev_res["reply"])

        log_res = agent.answer("Any processing errors?", reorder_level=15)
        self.assertIn("1 logged", log_res["reply"])
        self.assertIn("P999", log_res["items"][0]["label"])

    def test_record_bill_deducts_stock_and_rolls_back_on_shortage(self) -> None:
        """Billing must save sales, deduct stock, and roll back atomically if stock is low."""
        self.db.insert_products(
            [
                Product("P201", "Rice 5kg", "Grocery", 350.0, 10, "Sri Lakshmi Traders"),
                Product("P202", "Sugar 1kg", "Grocery", 50.0, 3, "Sri Lakshmi Traders"),
            ],
            self.logger,
        )

        # Insufficient stock on second item must abort the entire bill cleanly.
        with self.assertRaises(ValidationError):
            self.db.record_bill(
                items=[{"product_id": "P201", "quantity": 2}, {"product_id": "P202", "quantity": 5}],
                sale_date="2026-07-01",
                discount_pct=10.0,
            )
        self.assertEqual(self.db.get_product("P201")["stock"], 10)
        self.assertEqual(len(self.db.fetch_recent_sales()), 0)

        # Valid bill deducts stock and records sales with discount.
        bill = self.db.record_bill(
            items=[{"product_id": "P201", "quantity": 2}, {"product_id": "P202", "quantity": 1}],
            sale_date="2026-07-01",
            discount_pct=10.0,
        )
        self.assertEqual(bill["gross_total"], 750.0)
        self.assertEqual(bill["net_total"], 675.0)
        self.assertEqual(self.db.get_product("P201")["stock"], 8)
        self.assertEqual(self.db.get_product("P202")["stock"], 2)
        self.assertEqual(len(self.db.fetch_recent_sales()), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
