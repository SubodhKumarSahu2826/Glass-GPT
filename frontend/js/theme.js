// =========================================================
// theme.js: Obsidian Glass (dark) / Frosted Quartz (light)
// =========================================================

const KEY = "glass-gpt-theme";

function stored() {
  try { return localStorage.getItem(KEY); } catch { return null; }
}

function apply(theme, button) {
  const effective = theme || "dark";
  document.documentElement.dataset.theme = effective;
  if (button) {
    button.textContent = effective === "dark" ? "Light" : "Dark";
    button.title = effective === "dark" ? "Switch to Frosted Quartz (light)" : "Switch to Obsidian Glass (dark)";
  }
}

export function initTheme(button) {
  apply(stored(), button);
  button?.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme || "dark";
    const next = current === "dark" ? "light" : "dark";
    apply(next, button);
    try { localStorage.setItem(KEY, next); } catch { /* ignore */ }
  });
}
