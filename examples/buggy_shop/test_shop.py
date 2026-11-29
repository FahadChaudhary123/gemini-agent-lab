import pytest

from pricing import parse_price
from shop import Cart


def test_parse_price_simple():
    assert parse_price(" 12 ") == 12.0


def test_parse_price_with_dollar_and_comma():
    assert parse_price("$1,299.50") == 1299.5


def test_subtotal_counts_quantity():
    cart = Cart()
    cart.add("pen", 2.5, quantity=4)
    assert cart.subtotal() == 10.0


def test_adding_same_item_twice_increases_quantity():
    cart = Cart()
    cart.add("pen", 2.5)
    cart.add("pen", 2.5, quantity=2)
    assert len(cart.items) == 1
    assert cart.items[0].quantity == 3


def test_total_with_discount_and_tax():
    cart = Cart()
    cart.add("book", 100)
    # 100 -> 10% off = 90 -> +5% tax = 94.5
    assert cart.total(discount_percent=10, tax_percent=5) == 94.5


def test_invalid_input_rejected():
    cart = Cart()
    with pytest.raises(ValueError):
        cart.add("pen", -1)
    with pytest.raises(ValueError):
        cart.total(discount_percent=150)
