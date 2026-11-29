/** Make user-provided text safe to put inside HTML (prevents XSS). */
export function escapeHtml(text) {
  return String(text)
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll("&", "&amp;");
}
