- Replace shared-header changelog edits with per-PR immutable notes and deterministic,
  explicit collection. A stdlib validator checks note format, retained content identity
  and PR coverage in CI; collection previews by default and writes only with `--write`.
  Combined notes reach main through a reviewed aggregation PR and operator merge.
