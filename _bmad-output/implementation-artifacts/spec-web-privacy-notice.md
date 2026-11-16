---
title: 'Blocking privacy notice before email analysis'
type: 'feature'
created: '2026-11-16'
status: 'done'
route: 'dispatch'
baseline_commit: 'efc69cc7545f32b5790ca11304fdeddb6bf5859a'
review_loop_iteration: 0
context:
  - '{project-root}/_bmad-output/planning-artifacts/ux-designs/ux-PhishingEmailDetection-2026-10-05/EXPERIENCE.md'
  - '{project-root}/_bmad-output/specs/spec-iap-web-application/api-and-experience.md'
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** Users upload real emails without being told how the server treats them, so they cannot judge whether uploading is acceptable.

**Approach:** Before the analysis page can be used, show a blocking modal "Privacy notice" with the exact approved copy; the user must tick "I understand" and select "Continue". The copy states only facts verified in code: upload kept in memory, no temp files or content logs, links/attachments never fetched or run.

Approved copy (verbatim, English UI):
- Title: "Privacy notice"
- Body: "Your .eml file is sent to the analysis server only. It is processed in memory to produce the result and then discarded: emails are not saved, logged or shared. Links, images and attachments in the email are never opened or run. Do not upload emails you are not permitted to share."
- Checkbox: "I understand"; button: "Continue", enabled only while the checkbox is ticked.

## Boundaries & Constraints

**Decision (user, 2026-11-16):** the acknowledgement is not remembered. The notice appears on every page load (including reload and new tabs); nothing is written to browser storage.

**Always:** Modal blocks the whole page (rest inert) until acknowledged; no close button, Escape does not dismiss. Keyboard-only and screen-reader usable: labelled dialog (title as accessible name, body as description), initial focus inside, focus contained in the dialog, then returned to the page. Keep the existing "Selecting a file does not send it…" note and the single `role="note"` accuracy notice unchanged.

**Never:** No change to backend, HTTP contract, schemas or factor catalogue. No consent/legal wording beyond the approved copy, no "local-only" claim, no analytics, cookies, localStorage or sessionStorage.

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| First visit | page load, no acknowledgement | Dialog open; page controls not operable; Continue disabled | N/A |
| Acknowledge | tick checkbox, select Continue | Dialog closes; page usable; focus on first page control | N/A |
| Untick | tick then untick | Continue disabled again | N/A |
| Escape | Escape pressed in dialog | Dialog stays open | N/A |
| Reload | acknowledged, then page reloaded | Dialog open again, checkbox unticked | N/A |

</frozen-after-approval>

## Code Map

- `web/frontend/app/page.tsx` -- renders `AnalysisPage`; mount point for the notice.
- `web/frontend/components/AnalysisPage.tsx` -- `<main className="analysis-main">`; keep its notes (lines 31, 43) unchanged; must become inert while the dialog is open.
- `web/frontend/app/globals.css` -- tokens `--primary`, `--border`, `--focus`; `.button`, `.button-primary`, `:focus-visible` styles to reuse; 639px phone breakpoint.
- `web/frontend/tests/browser/analysis.spec.ts` -- `beforeEach` navigates to `/`; every test interacts with the page, so all need the acknowledgement first.
- `web/frontend/tests/integration/real-model.test.ts:66-90` -- launches Chromium, reads `getByRole("note")`, then uploads and analyzes; must acknowledge the notice.
- `web/frontend/AGENTS.md` -- Next.js 16: read `node_modules/next/dist/docs/` before writing code.
- `_bmad-output/planning-artifacts/ux-designs/ux-PhishingEmailDetection-2026-10-05/EXPERIENCE.md` -- Voice table (line 42), retention rule (49), privacy-note (62), storage (105), "Do not trap focus" (113).
- `_bmad-output/specs/spec-iap-web-application/api-and-experience.md` -- retention-copy rule (25) and privacy section (92).
- `web/scripts/sync-docs.mjs` -- refreshes `web/docs/` snapshots; never edit `web/docs/` directly.

## Tasks & Acceptance

**Execution:**
- [x] `web/frontend/components/PrivacyNotice.tsx` -- modal dialog per Boundaries, copy as exported constants -- new component, single source for UI and tests.
- [x] `web/frontend/app/page.tsx`, `web/frontend/components/AnalysisPage.tsx` -- mount the notice and make the page inert until acknowledged -- blocking.
- [x] `web/frontend/app/globals.css` -- dialog and backdrop styles from existing tokens, phone width without horizontal scroll -- consistency.
- [x] `web/frontend/tests/browser/analysis.spec.ts` -- acknowledge in `beforeEach`; add a test for every matrix row and the keyboard flow -- regression + feature.
- [x] `web/frontend/tests/integration/real-model.test.ts` -- acknowledge before uploading -- keep real-model check working.
- [x] `EXPERIENCE.md`, `api-and-experience.md` -- record the notice copy and behavior, the modal exception to "Do not trap focus", and that the retention claims were verified in code on 2026-11-16 -- canonical docs; then `node web/scripts/sync-docs.mjs`.

**Acceptance Criteria:**
- Given the notice is acknowledged, when the user analyzes an email, then the existing flow (states, notes, focus to status area) works unchanged.
- Given the dialog is open, when the user presses Tab or Shift+Tab repeatedly, then focus stays on dialog controls.
- Given the rendered notice, when compared with the frozen copy, then it matches character for character.

## Implementation Notes

- The notice is mounted inside `AnalysisPage` (sibling of `<main>`, which carries `inert` until acknowledged); `app/page.tsx` needed no change. Focus moves to the picker button (first page control) after Continue.
- Focus containment is a document-level Tab/Shift+Tab handler rather than native `<dialog>.showModal()`, because Chromium may close a modal dialog on Escape without a cancelable event when the page has no user activation, and native modals let Tab leave to browser UI.
- Browser tests need an installed Playwright browser or `PLAYWRIGHT_CHANNEL=msedge` on this machine.

## Spec Change Log

## Review Triage Log

Pass 1 (2026-11-16): blind-hunter (13), edge-case-hunter (4), verification-gap (1 gap + 1 other).

| # | Layer | Finding | Verdict | Evidence | Route |
|---|-------|---------|---------|----------|-------|
| 1 | verification-gap | Keyboard test lost the initial tab-order check (Tab from page start → Choose file) | low | Diff removes `page.keyboard.press("Tab")`; remaining asserts pass only via programmatic `picker.focus()` | patch |
| 2 | verification-gap (other) | Backend privacy facts (no spool, access_log off) pinned by no test | medium | Pre-existing gap; notice now depends on it; no backend change in scope | defer (with #5) |
| 3 | edge-case | Clicking disabled Continue lets focus fall to body | low | Real in Chromium, but the document Tab handler maps `index === -1` back into the dialog and `main` stays inert; fix needs aria-disabled rework | reject (low, unlikely harm, non-trivial fix) |
| 4 | edge-case | Firefox restores the ticked checkbox on reload before hydration | medium | Firefox form-state restoration applies to inputs without `autocomplete="off"`; controlled `checked={false}` is not re-synced until a change, contradicting matrix row "Reload: checkbox unticked"; tests run only Chromium/Edge | patch |
| 5 | blind | Nothing ties the published promise to code (tests or pitfall) | medium | Same root cause as #2; pitfall entry would edit AGENTS.md | defer (with #2) |
| 6 | edge-case | bfcache Back restore does not re-show the notice | low | Single page with no links; needs a pageshow listener; rare path | reject (low, unlikely, adds code) |
| 7 | edge-case | Dropping a file on the backdrop opens it in the browser | low | Same default as dropping outside the drop zone before this change; rare while notice is open | reject (low, unlikely, adds handlers) |
| 8 | blind | api-and-experience contradicts itself on spooling | false | "Clean parent-owned spools" is a requirement satisfied vacuously when no spool exists; no contradiction | reject |
| 9 | blind | EXPERIENCE keeps the old target retention copy beside the new statement without saying it is unpublished | low | Old paragraph still reads as pending copy; one-sentence fix | patch |
| 10 | blind | Verified claims hold for the loopback local demo only; docs do not say so | low | Assumptions row covers production generally, but the new paragraph states the claim unscoped; one-sentence fix | patch |
| 11 | blind | Backdrop `onMouseDown` prevents selecting notice text | low | Real; removing it weakens the spec's containment (click on text would move focus to body); rare need | reject (low, unlikely, fix trades against spec) |
| 12 | blind | "Stores nothing" test uses `document.cookie` (misses HttpOnly) | low | `document.cookie` cannot see HttpOnly; `context.cookies()` is a direct replacement | patch |
| 13 | blind | Click-rejects assertion does not test inertness | low | Backdrop intercepts the pointer, so it passes without `inert`; replace with a programmatic-focus check | patch |
| 14 | blind | Five-state model does not place the notice | low | Docs say "exactly five states" and "refresh starts at no-file"; one sentence fixes it | patch |
| 15 | blind | Approval record / verification evidence missing | false | Spec file exists in the working tree; results are reported at presentation; commit is the user's call | reject |
| 16 | blind | Pre-hydration state untested | maybe-false | Server HTML already renders dialog + `inert`; tick-before-hydration effect unverified; would be low | reject (maybe-false, low if true) |
| 17 | blind | DESIGN.md lacks modal tokens; CSS hard-codes scrim | low | Existing CSS already hard-codes colours; no user harm | reject (low, adds design-doc work) |
| 18 | blind | Accessibility Floor says focus "returns" to the first page control | low | Focus never left the page control; "moves" is accurate; one-word fix | patch |
| 19 | blind | Page behind the modal can scroll | low | Cosmetic, page stays inert; spec did not require a lock | reject (low, cosmetic) |

## Verification

**Commands:**
- `npm.cmd run typecheck`, `npm.cmd run lint`, `npm.cmd test`, `npm.cmd run build` (in `web/frontend`) -- expected: pass.
- `npm.cmd run test:browser` (in `web/frontend`) -- expected: all tests pass, including the new notice test.
- `node web/scripts/sync-docs.mjs` (from root) -- expected: snapshots refreshed, `web/docs/` diff limited to the two edited docs and manifest.
