// =========================================================
// theme.js: Apple Liquid Glass Light / Dark mode + 3D Logo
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

function mount3DLogos() {
  const faces = ["front", "back", "right", "left", "top", "bottom"];
  for (const stage of document.querySelectorAll("[data-prism]")) {
    if (stage.dataset.mounted) continue;
    stage.dataset.mounted = "1";

    const floater = document.createElement("div");
    floater.className = "prism-float";
    const tilt = document.createElement("div");
    tilt.className = "prism-tilt";
    const cube = document.createElement("div");
    cube.className = "prism-cube";

    for (const f of faces) {
      const face = document.createElement("span");
      face.className = `prism-face prism-face--${f}`;
      cube.append(face);
    }
    for (const cls of ["", " prism-core--b", " prism-core--c"]) {
      const core = document.createElement("span");
      core.className = `prism-core${cls}`;
      cube.append(core);
    }

    tilt.append(cube);
    floater.append(tilt);
    stage.replaceChildren(floater);

    const target = stage.closest(".brand") || stage;
    target.addEventListener("pointermove", (e) => {
      const rect = target.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / rect.width - 0.5;
      const ny = (e.clientY - rect.top) / rect.height - 0.5;
      tilt.style.setProperty("--rx", `${(-ny * 32).toFixed(1)}deg`);
      tilt.style.setProperty("--ry", `${(nx * 36).toFixed(1)}deg`);
    });
    target.addEventListener("pointerleave", () => {
      tilt.style.removeProperty("--rx");
      tilt.style.removeProperty("--ry");
    });
  }
}

export function initTheme(button) {
  apply(stored(), button);
  mount3DLogos();
  button?.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme || preferred();
    const next = current === "dark" ? "light" : "dark";
    apply(next, button);
    try { localStorage.setItem(KEY, next); } catch { /* ignore */ }
  });
}
