# Implementation Plan: Inference web UI

> **Superseded (stack and styling)** by [004-sprout-design-system](../004-sprout-design-system/plan.md): Tailwind and lucide were replaced by Radix Primitives, Radix Icons and Radix Colors with the Sprout tokens. The user stories and requirements in the 003 spec still apply.

**Branch**: `feat/smart-api-sdd` | **Date**: 2026-12-13 | **Spec**: [spec.md](spec.md)

## Summary

Replace the v0.3 single-file React page (remote CDN logos, manual CSS, no
contract awareness) with a small component-based app on a modern stack, driven
entirely by `GET /info`, served by the API in production.

## Technical Context

**Language/Version**: JavaScript (ES2022, JSX)

**Primary Dependencies**: React 19, Vite 8, Tailwind CSS 4 (`@tailwindcss/vite`), lucide-react icons, Fontsource Inter Variable + JetBrains Mono Variable

**Storage**: `localStorage` for theme and API key only

**Testing**: `npm run build` in a generated project; headless Edge via CDP (viewport emulation, click Predict, horizontal-overflow assertion, screenshots)

**Target Platform**: evergreen browsers, mobile and desktop

**Constraints**: no runtime CDN; ≤ 100 KB gzip JS

## Constitution Check

| Principle | Status |
|-----------|--------|
| III. Evidence-based contracts | ✅ form built from `/info`, shows `contract_source` |
| IV. Production-grade output | ✅ same-origin serving, Docker build stage, offline/degraded states |
| VI. Simplicity | ✅ 5 components, 2 lib files, no router/state library |

## Project Structure

```text
mlplant/templates/ui/
├── package.json.j2, index.html.j2, vite.config.js.j2, README.md.j2   # rendered with Jinja
├── public/favicon.svg
└── src/                                                              # copied verbatim (no Jinja)
    ├── main.jsx, App.jsx, index.css
    ├── lib/api.js          # fetch client, API key, error formatting
    ├── lib/format.js       # metric/value/range/time formatting
    └── components/
        ├── Header.jsx      # logo, status pill, docs link, API key popover, theme toggle
        ├── FieldInput.jsx  # number / select / switch / text, hints and errors
        ├── PredictCard.jsx # form ⇄ JSON, example/clear, validation, Ctrl+Enter
        ├── ResultCard.jsx  # prediction, probability bars, response/cURL with copy
        └── ModelCard.jsx   # metrics tiles, model facts, notebook metrics
```

**Structure Decision**: only config files are Jinja templates, so JSX braces never collide with Jinja syntax.

## Key Design Decisions

1. Same-origin by default (`VITE_API_BASE_URL` empty) → no CORS in production; Vite proxy in development.
2. Tailwind v4 `@utility` for the few shared primitives (`card`, `input`, `btn*`, `chip`) and `@custom-variant dark` for class-based dark mode set before paint.
3. Brand colour is an emerald scale defined in `@theme` (plant identity, AA contrast on white and zinc-950).
4. Grid uses `grid-cols-1` + `min-w-0` so long JSON lines can't widen mobile layouts (bug found by the CDP overflow check).
