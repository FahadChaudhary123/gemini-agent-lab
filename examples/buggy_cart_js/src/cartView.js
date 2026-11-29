import { escapeHtml } from "./escape.js";
import { formatPrice, pluralize } from "./format.js";

/** items: [{ name, priceCents, quantity }] -> HTML for the cart summary box. */
export function renderCartSummary(items) {
  const count = items.reduce((n, item) => n + item.quantity, 0);
  const totalCents = items.reduce((sum, item) => sum + item.priceCents * item.quantity, 0);
  const rows = items
    .map((item) => `<li>${item.name} × ${item.quantity}</li>`)
    .join("");
  return `<div class="cart"><ul>${rows}</ul><p>${pluralize(count, "item")} · ${formatPrice(totalCents)}</p></div>`;
}
