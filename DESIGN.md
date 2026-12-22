---
name: Egypt Vision Lab
description: A museum you walk through, with an honest wall label beside every work.
colors:
  stone: "#c9d3d8"
  green: "#245f52"
  lapis: "#234a86"
  aubergine: "#5a2f55"
  ochre: "#e3b43c"
  floor: "#3d4a55"
  ink: "#10284a"
  yellow: "#f3c43c"
  paper: "#ffffff"
  soft: "#eef2f4"
typography:
  title: { fontFamily: "Reem Kufi", fontWeight: 700, lineHeight: 1.12, wordSpacing: ".12em" }
  body: { fontFamily: "Cairo", fontSize: "1.0625rem", lineHeight: 1.65 }
rounded: { all: "0" }
---

# Design

The site is a gallery. Source of truth: `space-static/style.css`; the generated parts come from `scripts/build_static_site.py`.

- **Walls.** One paint covers a whole region: stone at the entrance, green, lapis, aubergine and ochre for Rooms 1 to 4 (one room per milestone).
  Every room stands on the same dark floor strip. The floor plan uses the same paints.
- **Works.** A white mount with square corners and one soft downward shadow. A work is never put inside a card.
- **Wall labels.** White, beside or under the work: number and title, the task, the result in bold, the kind of data, links.
- **Yellow** marks what can be operated: main buttons, handles, live works on the plan (round, so shape says it too). "Still open" is the one
  section painted yellow.
- **Kinds of data.** Real is filled ink, public is pale blue, generated is a dashed outline. Shape and words carry the meaning, not colour alone.
- **Entrance.** The wall scrolls sideways and the spotlight stays at the centre; the lit work is full size, its neighbours three quarters.
- **Honest pictures.** If the committed figure comes from different data than the result, hang a chart of the result or say so on the label.
- **Motion.** Only the lit work growing, and controls answering. Reduced motion removes it.
- **Limits.** 44 px targets for buttons and plan links, visible focus on every paint, no sideways page scroll from 320 px.
