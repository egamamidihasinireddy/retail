"""Simple built-in HTTP server and dashboard API for Retail Sales & Inventory Analysis."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from analyzer import RetailAnalyzer, setup_logger
from database import RetailDatabase
from models import ValidationError
from retail_agent import RetailInventoryAgent

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
CHARTS_DIR = OUTPUT_DIR / "charts"
TEMPLATES_DIR = BASE_DIR / "templates"
DB_PATH = BASE_DIR / "retail.db"
LOG_PATH = BASE_DIR / "retail_errors.log"

DB_LOCK = threading.Lock()


def create_app_components() -> tuple[RetailDatabase, RetailAnalyzer, RetailInventoryAgent]:
    """Initialize SQLite database, logger, analyzer, and inventory agent."""
    logger = setup_logger(LOG_PATH)
    db = RetailDatabase(DB_PATH)
    analyzer = RetailAnalyzer(db=db, logger=logger)
    agent = RetailInventoryAgent(db=db, analyzer=analyzer, log_path=LOG_PATH)
    return db, analyzer, agent


def bootstrap_if_empty(db: RetailDatabase, analyzer: RetailAnalyzer) -> None:
    """Load sample CSV data on first run and generate initial charts and report."""
    with DB_LOCK:
        if not db.search_products(""):
            LOG_PATH.write_text("", encoding="utf-8")
            analyzer.logger = setup_logger(LOG_PATH)
            analyzer.ingest_files(
                products_file=DATA_DIR / "products.csv",
                sales_file=DATA_DIR / "sales.csv",
                reset=True,
            )
        analytics = analyzer.compute_analytics(reorder_level=15)
        analyzer.generate_charts(analytics, CHARTS_DIR)
        analyzer.generate_text_report(analytics, OUTPUT_DIR / "sales_inventory_report.txt")


def read_recent_logs(limit: int = 40) -> list[str]:
    """Return the most recent lines from retail_errors.log."""
    if not LOG_PATH.exists():
        return []
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    return list(reversed(lines[-limit:]))


def build_dashboard_payload(
    db: RetailDatabase,
    analyzer: RetailAnalyzer,
    reorder_level: int = 15,
    query: str = "",
    refresh_charts: bool = False,
) -> Dict[str, Any]:
    """Collect analytics, filtered product inventory, and recent error logs."""
    with DB_LOCK:
        analytics = analyzer.compute_analytics(reorder_level=reorder_level)
        if refresh_charts:
            analyzer.generate_charts(analytics, CHARTS_DIR)
            analyzer.generate_text_report(analytics, OUTPUT_DIR / "sales_inventory_report.txt")
        products = db.search_products(query)
        all_products = products if not query.strip() else db.search_products("")
        sales_history = db.fetch_recent_sales(limit=100)
        logs = read_recent_logs()
    return {
        "analytics": analytics,
        "products": products,
        "all_products": all_products,
        "sales_history": sales_history,
        "logs": logs,
    }


class RetailRequestHandler(BaseHTTPRequestHandler):
    """Handles HTML page serving, static chart PNGs, and JSON API requests."""

    db: RetailDatabase
    analyzer: RetailAnalyzer
    agent: RetailInventoryAgent

    def log_message(self, format: str, *args: Any) -> None:
        """Keep server console output concise."""
        return

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str, download_name: str | None = None) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "File not found")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path == "/":
            self._send_file(TEMPLATES_DIR / "index.html", "text/html; charset=utf-8")
            return

        if parsed.path in {"/charts/monthly_sales.png", "/charts/top_products.png"}:
            filename = Path(parsed.path).name
            self._send_file(CHARTS_DIR / filename, "image/png")
            return

        if parsed.path == "/api/dashboard":
            try:
                reorder_level = max(1, int(params.get("reorder_level", ["15"])[0]))
            except ValueError:
                reorder_level = 15
            query = params.get("q", [""])[0]
            payload = build_dashboard_payload(
                self.db,
                self.analyzer,
                reorder_level=reorder_level,
                query=query,
                refresh_charts=False,
            )
            self._send_json(payload)
            return

        if parsed.path == "/api/export/low-stock":
            try:
                reorder_level = max(1, int(params.get("reorder_level", ["15"])[0]))
            except ValueError:
                reorder_level = 15
            with DB_LOCK:
                csv_path = self.analyzer.export_low_stock_csv(
                    reorder_level=reorder_level,
                    output_path=OUTPUT_DIR / "low_stock_products.csv",
                )
            self._send_file(csv_path, "text/csv; charset=utf-8", "low_stock_products.csv")
            return

        if parsed.path == "/api/export/report":
            with DB_LOCK:
                analytics = self.analyzer.compute_analytics(reorder_level=15)
                report_path = self.analyzer.generate_text_report(
                    analytics, OUTPUT_DIR / "sales_inventory_report.txt"
                )
            self._send_file(
                report_path,
                "text/plain; charset=utf-8",
                "sales_inventory_report.txt",
            )
            return

        self.send_error(404, "Endpoint not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)

        try:
            body = self._read_json_body()
        except Exception:
            self._send_json({"error": "Invalid JSON request body."}, status=400)
            return

        if parsed.path == "/api/products/update":
            try:
                product_id = str(body.get("product_id", ""))
                price = body.get("price")
                stock = body.get("stock")
                supplier = body.get("supplier")
                reorder_level = max(1, int(body.get("reorder_level", 15)))
                with DB_LOCK:
                    updated = self.db.update_product(
                        product_id=product_id,
                        price=float(price) if price is not None else None,
                        stock=int(stock) if stock is not None else None,
                        supplier=str(supplier) if supplier is not None else None,
                    )
                dashboard = build_dashboard_payload(
                    self.db,
                    self.analyzer,
                    reorder_level=reorder_level,
                    refresh_charts=True,
                )
                self._send_json({"updated": updated, "dashboard": dashboard})
            except (ValidationError, ValueError, TypeError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if parsed.path == "/api/reload":
            reorder_level = max(1, int(body.get("reorder_level", 15)))
            with DB_LOCK:
                LOG_PATH.write_text("", encoding="utf-8")
                self.analyzer.logger = setup_logger(LOG_PATH)
                stats = self.analyzer.ingest_files(
                    products_file=DATA_DIR / "products.csv",
                    sales_file=DATA_DIR / "sales.csv",
                    reset=True,
                )
            dashboard = build_dashboard_payload(
                self.db,
                self.analyzer,
                reorder_level=reorder_level,
                refresh_charts=True,
            )
            self._send_json({"stats": stats, "dashboard": dashboard})
            return

        if parsed.path == "/api/bill":
            try:
                items = body.get("items", [])
                if not isinstance(items, list):
                    raise ValidationError("'items' must be a list.")
                sale_date = body.get("sale_date")
                discount_pct = body.get("discount_pct", 0.0)
                reorder_level = max(1, int(body.get("reorder_level", 15)))
                with DB_LOCK:
                    bill = self.db.record_bill(
                        items=items,
                        sale_date=str(sale_date) if sale_date else None,
                        discount_pct=float(discount_pct),
                    )
                dashboard = build_dashboard_payload(
                    self.db,
                    self.analyzer,
                    reorder_level=reorder_level,
                    refresh_charts=True,
                )
                self._send_json({"bill": bill, "dashboard": dashboard})
            except (ValidationError, ValueError, TypeError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if parsed.path == "/api/agent/ask":
            question = str(body.get("question", ""))
            try:
                reorder_level = max(1, int(body.get("reorder_level", 15)))
            except (TypeError, ValueError):
                reorder_level = 15
            with DB_LOCK:
                answer = self.agent.answer(question, reorder_level=reorder_level)
            self._send_json(answer)
            return

        self.send_error(404, "Endpoint not found")


def main() -> None:
    """Start the RetailPulse web dashboard server."""
    db, analyzer, agent = create_app_components()
    bootstrap_if_empty(db, analyzer)

    RetailRequestHandler.db = db
    RetailRequestHandler.analyzer = analyzer
    RetailRequestHandler.agent = agent

    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), RetailRequestHandler)
    print(f"RetailPulse Dashboard running at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
