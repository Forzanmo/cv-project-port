// Filter the server-rendered project cards by data provenance (real / public / synthetic).

export function visibleKinds(choice) {
  return choice === "all" ? new Set(["real", "public", "synthetic"]) : new Set([choice]);
}

/** Which cards and milestone groups to show for a choice; pure, so it can be tested in Node. */
export function applyFilter(groups, choice) {
  const keep = visibleKinds(choice);
  let shown = 0;
  const result = groups.map(cards => {
    const flags = cards.map(kind => keep.has(kind));
    shown += flags.filter(Boolean).length;
    return { cards: flags, group: flags.some(Boolean) };
  });
  return { result, shown };
}

export function statusText(shown, choice) {
  const label = { all: "", real: " on real data", public: " on public footage", synthetic: " on synthetic scenes" }[choice];
  return `${shown} ${shown === 1 ? "project" : "projects"}${label}.`;
}

if (typeof document !== "undefined") {
  const groups = [...document.querySelectorAll(".milestone")];
  const update = choice => {
    const cardEls = groups.map(g => [...g.querySelectorAll(".card")]);
    const { result, shown } = applyFilter(cardEls.map(cs => cs.map(c => c.dataset.kind)), choice);
    result.forEach((r, i) => {
      groups[i].hidden = !r.group;
      r.cards.forEach((show, j) => { cardEls[i][j].hidden = !show; });
    });
    document.getElementById("filter-status").textContent = statusText(shown, choice);
  };
  for (const input of document.querySelectorAll('input[name="kind"]')) {
    input.addEventListener("change", () => update(input.value));
  }
}
