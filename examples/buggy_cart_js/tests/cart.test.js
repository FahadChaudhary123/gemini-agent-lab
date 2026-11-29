import { test } from "node:test";
import assert from "node:assert/strict";

import { formatPrice, pluralize } from "../src/format.js";
import { escapeHtml } from "../src/escape.js";
import { renderCartSummary } from "../src/cartView.js";

test("formatPrice always shows two decimals", () => {
  assert.equal(formatPrice(1250), "$12.50");
  assert.equal(formatPrice(500), "$5.00");
});

test("formatPrice adds thousands separators", () => {
  assert.equal(formatPrice(129950), "$1,299.50");
});

test("pluralize", () => {
  assert.equal(pluralize(1, "item"), "1 item");
  assert.equal(pluralize(3, "item"), "3 items");
  assert.equal(pluralize(0, "item"), "0 items");
});

test("escapeHtml escapes &, <, >, quotes — exactly once", () => {
  assert.equal(escapeHtml("<b>"), "&lt;b&gt;");
  assert.equal(escapeHtml("Tom & Jerry"), "Tom &amp; Jerry");
  assert.equal(escapeHtml(`"x"`), "&quot;x&quot;");
  assert.equal(escapeHtml("'"), "&#39;");
});

test("cart summary renders count and total", () => {
  const html = renderCartSummary([
    { name: "Pen", priceCents: 250, quantity: 4 },
    { name: "Book", priceCents: 1999, quantity: 1 },
  ]);
  assert.match(html, /5 items · \$29\.99/);
});

test("cart summary does not allow HTML injection (XSS) in item names", () => {
  const html = renderCartSummary([
    { name: `<img src=x onerror="alert(1)">`, priceCents: 100, quantity: 1 },
  ]);
  assert.ok(!html.includes("<img"), "raw <img> tag must not appear in the HTML");
  assert.ok(html.includes("&lt;img"));
});
