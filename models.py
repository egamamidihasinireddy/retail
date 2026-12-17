"""OOP models and record validation for Retail Sales and Inventory Analysis."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict


class ValidationError(ValueError):
    """Raised when a product or sale record fails business validation."""


def _parse_required_text(value: Any, field_name: str) -> str:
    """Validate and return a non-empty stripped string."""
    if value is None:
        raise ValidationError(f"Missing required field '{field_name}'.")
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        raise ValidationError(f"Missing or empty field '{field_name}'.")
    return text


def _parse_float(value: Any, field_name: str, min_val: float = 0.0, allow_zero: bool = True) -> float:
    """Validate and parse a numeric float field."""
    if value is None or str(value).strip() == "" or str(value).strip().lower() in {"nan", "none", "null"}:
        raise ValidationError(f"Missing numeric value for '{field_name}'.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Invalid number for '{field_name}': {value!r}") from exc

    if allow_zero and num < min_val:
        raise ValidationError(f"Field '{field_name}' must be >= {min_val}, got {num}.")
    if not allow_zero and num <= min_val:
        raise ValidationError(f"Field '{field_name}' must be > {min_val}, got {num}.")
    return round(num, 2)


def _parse_int(value: Any, field_name: str, min_val: int = 0, allow_zero: bool = True) -> int:
    """Validate and parse an integer field."""
    if value is None or str(value).strip() == "" or str(value).strip().lower() in {"nan", "none", "null"}:
        raise ValidationError(f"Missing integer value for '{field_name}'.")
    try:
        num_float = float(value)
        if not num_float.is_integer():
            raise ValidationError(f"Field '{field_name}' must be a whole integer, got {value!r}.")
        num = int(num_float)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Invalid integer for '{field_name}': {value!r}") from exc

    if allow_zero and num < min_val:
        raise ValidationError(f"Field '{field_name}' must be >= {min_val}, got {num}.")
    if not allow_zero and num <= min_val:
        raise ValidationError(f"Field '{field_name}' must be > {min_val}, got {num}.")
    return num


def _parse_date(value: Any, field_name: str = "sale_date") -> str:
    """Validate a YYYY-MM-DD date string and return normalized ISO date."""
    text = _parse_required_text(value, field_name)
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise ValidationError(f"Invalid date format for '{field_name}' (expected YYYY-MM-DD): {text!r}") from exc
    return parsed.strftime("%Y-%m-%d")


@dataclass
class Product:
    """Represents a retail inventory product."""

    product_id: str
    name: str
    category: str
    price: float
    stock: int
    supplier: str = "General Supplier"

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Product":
        """Create and validate a Product instance from a dictionary."""
        product_id = _parse_required_text(raw.get("product_id"), "product_id").upper()
        name = _parse_required_text(raw.get("name"), "name")
        category = _parse_required_text(raw.get("category", "General"), "category")
        price = _parse_float(raw.get("price"), "price", min_val=0.0, allow_zero=False)
        stock = _parse_int(raw.get("stock"), "stock", min_val=0, allow_zero=True)
        supplier_raw = raw.get("supplier")
        supplier = (
            str(supplier_raw).strip()
            if supplier_raw is not None and str(supplier_raw).strip() and str(supplier_raw).strip().lower() != "nan"
            else "General Supplier"
        )
        return cls(
            product_id=product_id,
            name=name,
            category=category,
            price=price,
            stock=stock,
            supplier=supplier,
        )

    def is_low_stock(self, reorder_level: int) -> bool:
        """Return True if stock is strictly below the user-defined reorder level."""
        return self.stock < reorder_level

    def to_dict(self) -> Dict[str, Any]:
        """Serialize product to a plain dictionary."""
        return {
            "product_id": self.product_id,
            "name": self.name,
            "category": self.category,
            "price": self.price,
            "stock": self.stock,
            "supplier": self.supplier,
        }


@dataclass
class Sale:
    """Represents a validated retail sales transaction."""

    sale_id: str
    product_id: str
    quantity: int
    sale_date: str
    discount_pct: float = 0.0

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Sale":
        """Create and validate a Sale instance from a dictionary."""
        sale_id = _parse_required_text(raw.get("sale_id"), "sale_id").upper()
        product_id = _parse_required_text(raw.get("product_id"), "product_id").upper()
        quantity = _parse_int(raw.get("quantity"), "quantity", min_val=0, allow_zero=False)
        sale_date = _parse_date(raw.get("sale_date"), "sale_date")

        raw_discount = raw.get("discount_pct", 0.0)
        if raw_discount is None or str(raw_discount).strip() == "" or str(raw_discount).strip().lower() == "nan":
            discount_pct = 0.0
        else:
            discount_pct = _parse_float(raw_discount, "discount_pct", min_val=0.0, allow_zero=True)
            if discount_pct > 100.0:
                raise ValidationError(f"Field 'discount_pct' must be <= 100, got {discount_pct}.")

        return cls(
            sale_id=sale_id,
            product_id=product_id,
            quantity=quantity,
            sale_date=sale_date,
            discount_pct=discount_pct,
        )

    def calculate_revenue(self, unit_price: float) -> float:
        """Compute net sale revenue after discount."""
        gross = unit_price * self.quantity
        return round(gross * (1.0 - self.discount_pct / 100.0), 2)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize sale to a plain dictionary."""
        return {
            "sale_id": self.sale_id,
            "product_id": self.product_id,
            "quantity": self.quantity,
            "sale_date": self.sale_date,
            "discount_pct": self.discount_pct,
        }
