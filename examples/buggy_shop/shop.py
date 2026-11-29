"""A tiny shopping cart."""

from dataclasses import dataclass, field

from pricing import apply_discount, parse_price


@dataclass
class Item:
    name: str
    price: float  # per unit
    quantity: int = 1


@dataclass
class Cart:
    items: list[Item] = field(default_factory=list)

    def add(self, name: str, price: float | str, quantity: int = 1) -> None:
        if isinstance(price, str):
            price = parse_price(price)
        if price < 0 or quantity <= 0:
            raise ValueError("price must be >= 0 and quantity > 0")
        for item in self.items:
            if item.name == name:
                item.quantity = quantity
                return
        self.items.append(Item(name, price, quantity))

    def subtotal(self) -> float:
        return sum(item.price for item in self.items)

    def total(self, discount_percent: float = 0, tax_percent: float = 0) -> float:
        """Discount first, then tax on the discounted amount. Rounded to cents."""
        discounted = apply_discount(self.subtotal(), discount_percent)
        return round(discounted * (1 + tax_percent), 2)
