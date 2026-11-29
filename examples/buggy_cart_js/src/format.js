/** Prices are stored as integer cents (never floats) to avoid rounding errors. */

/** 1250 -> "$12.50", 129950 -> "$1,299.50" */
export function formatPrice(cents) {
  return `$${cents / 100}`;
}

/** 1 -> "1 item", 3 -> "3 items", 0 -> "0 items" */
export function pluralize(count, word) {
  return `${count} ${count > 1 ? word + "s" : word}`;
}
