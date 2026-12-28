// Read the saved choice before the page paints. Dark is the default.
const page = document.documentElement;
try { page.dataset.theme = localStorage.getItem("theme") || "dark"; } catch {}
// The native checkbox exposes the switch state to screen readers.
document.addEventListener("DOMContentLoaded", () => {
  const toggle = document.querySelector("#theme");
  toggle.checked = page.dataset.theme === "light";
  toggle.onchange = () => {
    page.dataset.theme = toggle.checked ? "light" : "dark";
    try { localStorage.setItem("theme", page.dataset.theme); } catch {}
  };
});
