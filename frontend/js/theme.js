// =========================================================
// theme.js: Apple Liquid Glass Light / Dark mode
// =========================================================

const KEY = "glass-gpt-theme";

function stored() {
  try { return localStorage.getItem(KEY); } catch { return null; }
}

function preferred() {
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function apply(theme, button) {
  const effective = theme || preferred();
  document.documentElement.dataset.theme = effective;
  if (button) {
    button.textContent = effective === "dark" ? "Light" : "Dark";
    button.title = effective === "dark" ? "Switch to Light Liquid Glass" : "Switch to Dark Liquid Glass";
  }
}

export function initTheme(button) {
  apply(stored(), button);
  button?.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme || preferred();
    const next = current === "dark" ? "light" : "dark";
    apply(next, button);
    try { localStorage.setItem(KEY, next); } catch { /* ignore */ }
  });
}
