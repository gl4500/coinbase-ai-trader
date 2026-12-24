# Changelog fragments

Each PR adds a unique `changelog.d/<id>.md` (for example `pr-148.md` or a task ID
before a PR number exists). Use lowercase letters, digits and hyphens. Write
Markdown bullets describing the resulting behavior, reason and relevant limits;
do not add release headings or collection markers. Include the fragment in the
same commit as the change. Documentation PRs also include a fragment.

Fragments are immutable after merge and stay in the repository. Add another
fragment for a correction. This avoids parallel PRs editing the same changelog
header. A separate advisory CI job validates fragment format, retained content
markers and a new fragment on authored PRs. It is outside the required Security
gate and skips `dependabot[bot]`; automated dependency PRs can get their notes in
a reviewer-authored companion PR. A PR changing only `CHANGELOG.md` is permitted
for collection or a reviewed wording correction. CI does not write files or push
to main. Making the advisory job required needs a separate operator decision.

From the checkout being reviewed, run with the declared project Python 3.11:

```powershell
C:/Users/gl450/polymarket_app/.venv/Scripts/python.exe tools/changelog_fragments.py validate
C:/Users/gl450/polymarket_app/.venv/Scripts/python.exe tools/changelog_fragments.py validate --base <40-character-base-SHA>
C:/Users/gl450/polymarket_app/.venv/Scripts/python.exe tools/changelog_fragments.py collect --date 2026-12-24
```

The last command previews a deterministic collection under `## Unreleased`.
To publish combined notes on main, create an aggregation branch from current
main and repeat it with `--write`. Review the diff, open a CHANGELOG-only PR,
obtain exact-head peer approval and let the operator merge. The explicit date
keeps repeated collection reproducible; notes sort by ID, not inferred chronology.
No token, protection change, scheduled writer or automatic main push is needed.

Collection retains older notes and fragments. Content hashes in hidden markers
prevent a rerun from duplicating a collected fragment and reject changed or
missing collected originals. CRLF/LF and surrounding blank lines normalize for
identity. Keep markers intact when editing the combined changelog.

Bootstrap: the tooling PR still updates root `CHANGELOG.md` under the previous
rule and collects its own fragment once. This policy becomes active only when
the operator merges the tooling PR.
