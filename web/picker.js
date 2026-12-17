// Searchable picker that sits on top of a native <select>.
// The <select> stays the source of truth (the rest of the app reads select.value), so this is purely visual:
// pick an item -> select.value is set and a "change" event fires. Call picker.refresh() after changing
// the select's options or value from code.

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const norm = (s) => String(s).normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();

export function initials(name) {
  const words = norm(name).replace(/[^a-z0-9 ]/g, " ").split(/\s+/).filter((w) => w && !["fc", "cf", "ac", "sc", "afc"].includes(w));
  if (!words.length) return "?";
  if (words.length === 1) return words[0].slice(0, 3).toUpperCase();
  return (words[0][0] + words[1][0]).toUpperCase();
}

export function badge(name, size = 40) {
  let h = 0;
  for (const c of String(name)) h = (h * 31 + c.charCodeAt(0)) % 360;
  const fs = Math.round(size * (initials(name).length > 2 ? 0.32 : 0.38));
  return `<span class="badge-t" style="--h:${h};width:${size}px;height:${size}px;font-size:${fs}px" aria-hidden="true">${esc(initials(name))}</span>`;
}

let openPicker = null;
const isPhone = () => matchMedia("(max-width: 640px)").matches;
document.addEventListener("click", (e) => {
  if (openPicker && !openPicker.root.contains(e.target) && !openPicker.pop.contains(e.target)) openPicker.close();
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && openPicker) openPicker.close(true); });

/**
 * select: the native <select>
 * opts.variant: "team" | "comp"
 * opts.item(value) -> { title, sub, lead (html), trail (html), group, keywords }
 * opts.placeholder: search box placeholder
 * opts.label: small caption on the button (e.g. "HOME")
 */
export function makePicker(select, opts) {
  select.classList.add("native-hidden");
  select.tabIndex = -1;
  select.setAttribute("aria-hidden", "true");
  const root = document.createElement("div");
  root.className = `pick pick-${opts.variant}`;
  const id = `${select.id}-list`;
  root.innerHTML = `
    <button type="button" class="pick-btn" aria-haspopup="listbox" aria-expanded="false" aria-controls="${id}"></button>
    <div class="pick-pop hidden" role="dialog" aria-label="${esc(opts.label || "Choose")}">
      <div class="pick-search"><input type="search" placeholder="${esc(opts.placeholder || "Search…")}" autocomplete="off" spellcheck="false" aria-label="Search"></div>
      <ul class="pick-list" role="listbox" id="${id}"></ul>
    </div>`;
  select.after(root);
  const btn = root.querySelector(".pick-btn"), pop = root.querySelector(".pick-pop");
  const input = root.querySelector("input"), list = root.querySelector(".pick-list");
  let active = 0, shown = [];

  const values = () => [...select.options].map((o) => o.value);

  function renderButton() {
    const it = opts.item(select.value);
    if (!it) { btn.innerHTML = ""; return; }
    btn.innerHTML = opts.variant === "team"
      ? `${opts.label ? `<span class="pick-cap">${esc(opts.label)}</span>` : ""}${it.lead || ""}
         <span class="pick-title">${esc(it.title)}</span><span class="pick-sub">${it.sub || ""}</span>
         <span class="pick-chev" aria-hidden="true">▾</span>`
      : `${it.lead || ""}<span class="pick-text"><span class="pick-title">${esc(it.title)}</span><span class="pick-sub">${it.sub || ""}</span></span>
         <span class="pick-chev" aria-hidden="true">▾</span>`;
    btn.setAttribute("aria-label", `${opts.label ? opts.label + ": " : ""}${it.title}. Change`);
  }

  function renderList() {
    const q = norm(input.value.trim());
    shown = values().filter((v) => {
      if (!q) return true;
      const it = opts.item(v);
      return norm(`${it.title} ${it.keywords || ""}`).includes(q);
    });
    if (active >= shown.length) active = Math.max(0, shown.length - 1);
    let lastGroup = null;
    list.innerHTML = shown.length ? shown.map((v, i) => {
      const it = opts.item(v);
      const head = !q && it.group && it.group !== lastGroup ? `<li class="pick-group" role="presentation">${esc(it.group)}</li>` : "";
      lastGroup = it.group;
      return `${head}<li role="option" id="${id}-${i}" data-i="${i}" class="pick-opt ${i === active ? "active" : ""} ${v === select.value ? "chosen" : ""}"
        aria-selected="${v === select.value}">${it.lead || ""}<span class="pick-text"><span class="pick-title">${esc(it.title)}</span>
        <span class="pick-sub">${it.sub || ""}</span></span>${it.trail || ""}${v === select.value ? '<span class="pick-check" aria-hidden="true">✓</span>' : ""}</li>`;
    }).join("") : `<li class="pick-empty">No match for “${esc(input.value)}”</li>`;
    input.setAttribute("aria-activedescendant", shown.length ? `${id}-${active}` : "");
  }

  function scrollActive() {
    list.querySelector(".pick-opt.active")?.scrollIntoView({ block: "nearest" });
  }

  function choose(v) {
    if (v !== undefined && v !== select.value) {
      select.value = v;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    }
    renderButton();
    api.close(true);
  }

  const api = {
    root, pop,
    open() {
      if (openPicker && openPicker !== api) openPicker.close();
      openPicker = api;
      input.value = "";
      active = Math.max(0, values().indexOf(select.value));
      renderList();
      // phones: show as a bottom sheet at page level (a parent with a blur/transform would trap a fixed element)
      if (isPhone()) { pop.classList.add("sheet"); document.body.appendChild(pop); }
      pop.classList.remove("hidden");
      root.classList.add("open");
      document.body.classList.add("pick-open");
      btn.setAttribute("aria-expanded", "true");
      requestAnimationFrame(() => { scrollActive(); if (matchMedia("(pointer: fine)").matches) input.focus(); });
    },
    close(focusBtn) {
      pop.classList.add("hidden");
      if (pop.parentNode !== root) { pop.classList.remove("sheet"); root.appendChild(pop); }
      root.classList.remove("open");
      document.body.classList.remove("pick-open");
      btn.setAttribute("aria-expanded", "false");
      if (openPicker === api) openPicker = null;
      if (focusBtn) btn.focus();
    },
    refresh: renderButton,
  };

  btn.addEventListener("click", () => (root.classList.contains("open") ? api.close() : api.open()));
  input.addEventListener("input", () => { active = 0; renderList(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { active = Math.min(shown.length - 1, active + 1); renderList(); scrollActive(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { active = Math.max(0, active - 1); renderList(); scrollActive(); e.preventDefault(); }
    else if (e.key === "Enter") { if (shown[active] !== undefined) choose(shown[active]); e.preventDefault(); }
  });
  list.addEventListener("click", (e) => {
    const li = e.target.closest(".pick-opt");
    if (li) choose(shown[+li.dataset.i]);
  });
  pop.addEventListener("click", (e) => { if (e.target === pop) api.close(); });   // tap on the dimmed backdrop (phones)
  select.addEventListener("change", renderButton);
  renderButton();
  return api;
}
