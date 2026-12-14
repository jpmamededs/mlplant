# Spec-Driven Development in this repository

mlplant is developed with [GitHub spec-kit](https://github.com/github/spec-kit)
(v1.5.0). Specs are the source of truth; code is the implementation of a spec.

## What is installed

| Path | Content |
|---|---|
| `.claude/skills/speckit-*/SKILL.md` | spec-kit commands as Claude Code skills |
| `.specify/templates/` | spec, plan, tasks, checklist and constitution templates |
| `.specify/scripts/{powershell,bash}/` | helper scripts the skills call (feature dirs, branch setup) |
| `.specify/memory/constitution.md` | mlplant's principles (read this first) |
| `.specify/LICENSE.spec-kit` | spec-kit's MIT license |
| `specs/NNN-feature/` | one folder per feature: `spec.md`, `plan.md`, `tasks.md`, optional `data-model.md`, `contracts/` |

The skills were converted from spec-kit's `templates/commands/*.md` (PowerShell
script variant, paths rewritten to `.specify/`) without running spec-kit's installer.

## Workflow

In Claude Code, from the repository root:

| Step | Command | Output |
|---|---|---|
| 0. Principles | `/speckit-constitution` | updates `.specify/memory/constitution.md` |
| 1. Specify | `/speckit-specify <feature description>` | `specs/NNN-name/spec.md` (what and why, no tech) |
| 2. Clarify | `/speckit-clarify` | resolves `[NEEDS CLARIFICATION]` markers |
| 3. Plan | `/speckit-plan <stack guidance>` | `plan.md`, `research.md`, `data-model.md`, `contracts/` |
| 4. Tasks | `/speckit-tasks` | `tasks.md` grouped by user story |
| 5. Analyze | `/speckit-analyze` | cross-artifact consistency report |
| 6. Implement | `/speckit-implement` | executes `tasks.md` |
| Checklist | `/speckit-checklist <domain>` | requirement-quality checklists |
| Converge | `/speckit-converge` | re-aligns artifacts after drift |

Rules for this repo (see the constitution):

- Every plan includes a **Constitution Check** table against principles I–VI.
- Changes to generated code need an end-to-end test in `tests/test_e2e.py`.
- UI changes must pass `npm run build` in a generated project.
- Update `README.md` / `docs/` in the same change as user-facing behaviour.

## Current specs

| Spec | Status |
|---|---|
| [001 Smart notebook annotations](../specs/001-smart-annotations/spec.md) | Implemented (0.4.0) |
| [002 Deploy-ready FastAPI generation](../specs/002-deploy-ready-api/spec.md) | Implemented (0.4.0); includes the v0.3 bug list |
| [003 Inference web UI](../specs/003-inference-ui/spec.md) | Implemented (0.4.0); stack superseded by 004 |
| [004 Sprout design system](../specs/004-sprout-design-system/spec.md) | Implemented (0.4.0) |
| [005 Multi-notebook sources](../specs/005-multi-notebook-sources/spec.md) | Implemented (0.4.0) |
| [006 Cloud provisioning](../specs/006-cloud-provisioning/spec.md) | Implemented (0.4.0) |
