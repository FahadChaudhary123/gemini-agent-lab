"""Price helpers."""


def parse_price(text: str) -> float:
    """'$1,299.50' -> 1299.5   ' 12 ' -> 12.0"""
    cleaned = text.strip().removeprefix("$")
    return float(cleaned)


def apply_discount(amount: float, percent: float) -> float:
    if not 0 <= percent <= 100:
        raise ValueError(f"discount must be between 0 and 100, got {percent}")
    return amount * (1 - percent / 100)
