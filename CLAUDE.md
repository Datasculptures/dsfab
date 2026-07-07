# CLAUDE.md — dsfab

Read this file before doing anything else in this repo.

---

## What this repo is

**dsfab** is a presentation-agnostic Python library that owns everything between "I have a coloured mesh in memory" and "I have a fabricable file on disk with verifiable provenance." It is a shared dependency, not a tool. SFS imports it; DTS imports its constraint-fitting core; future portfolio tools import it.

It ships as its own PyPI package. SFS and DTS use a path dependency during development.

---

## Hard invariants — never break these

- dsfab **never** prints to stdout/stderr.
- dsfab **never** calls `sys.exit`.
- dsfab **never** reads `argv` or environment variables for control flow.
- dsfab **never** makes network calls.
- dsfab **never** uses `pickle`. `allow_pickle=False` on every NumPy load.
- `allow_nan=False` on every JSON write.
- `math.isfinite()` on all external numerics before use.
- UTF-8 strict on all text I/O.
- Path-traversal prevention via `resolve()` / `relative_to()` on **every** read and write.
- 500 MB hard limit on resolved input data (`size_limit_bytes` in config.toml).
- Deterministic output ordering everywhere (golden-file stability).

These are non-negotiable across all phases. They apply to every new function added.

---

## What dsfab owns vs. what stays in calling tools

**dsfab owns (tool-independent):**
- Mesh format writers: PLY (per-vertex colour), OBJ (+MTL), STL, 3MF (colour). GLB reserved but deferred to Phase 7.
- `fit_to_cube` — geometry-agnostic extent-fitting math.
- `validate_printability` — watertight, manifold, winding, minimum feature size.
- `segment_by_scalar` + `render_legend_png` — the coloured-STL print path.
- `write_manifest` — SHA-256 provenance manifest.
- Shared exit-code constants: `EXIT_OK=0`, `EXIT_WATERTIGHT_FAILURE=11`, `EXIT_CONSTRAINT_FAILURE=12`.

**dsfab does NOT own (stays in calling tool):**
- How geometry is generated.
- What the colour means. dsfab receives `vertices + per-vertex RGB + legend metadata` and never interprets it.
- Tool-specific manifest fields — passed through `tool_fields`, written verbatim, never parsed.
- DTS's rod/edge/MST feasibility logic (dsfab provides only the scaling math underneath it).

---

## In-memory types

- Mesh type is `trimesh.Trimesh`. **No new mesh class.**
- Colour is `[V, 3]` or `[V, 4]` float RGB(A) in `0..1`.
- Scalars are `[V]` float arrays in domain (default `0..1`).

---

## Public API (names are the contract)

Fixed names (spec-locked): `write_mesh`, `segment_by_scalar`, `render_legend_png`, `write_manifest`, `WriteResult`, `LegendSpec`.

See the spec document for full signatures. Key rules:
- `write_mesh` with `fmt="gltf"` raises `NotImplementedError` with a "lands in Phase 7" message until Phase 7.
- STL silently drops colour — segmented bodies via `segment_by_scalar` are the coloured-STL path.
- `fit_to_cube` raises `ConstraintError` on degenerate input (single point, zero extent on an axis).
- `validate_printability` never raises on a failing mesh — always returns a `PrintabilityReport`.

---

## Value types (frozen dataclasses)

`WriteResult(path, sha256, fmt, bytes)` — `bytes` is an `int` field matching the JSON manifest key.
`FitResult(scale_factor, transform, source_extents_mm, target_mm)`
`PrintabilityReport(is_watertight, is_manifold, winding_consistent, min_feature_ok, details)`
`SegmentResult(bodies, legend, band_edges)`
`LegendSpec(name, domain, norm, bands, units)`
`FileRef(path, sha256, bytes, fmt=None)`

---

## Manifest schema (v1.0)

```json
{
  "schema_version": "1.0",
  "tool": "sfs",
  "created_utc": "<iso8601>",
  "inputs":  [{"path": "...", "sha256": "...", "bytes": 0}],
  "outputs": [{"path": "...", "sha256": "...", "fmt": "ply", "bytes": 0}],
  "params":  {},
  "colormap": {"name": "cividis", "domain": [0.0, 1.0], "norm": "linear"},
  "printability": {"is_watertight": true, "exit_code": 0},
  "tool_fields": {}
}
```

Tool-specific data lives only under `tool_fields`, written verbatim, never parsed.

---

## Dependencies

- `trimesh` ≥4.0 — mesh container + PLY/OBJ/STL/GLB I/O.
- `numpy` ≥1.26 — arrays, extents math.
- `matplotlib` ≥3.8 — colormaps + legend PNG (not interactive).
- 3MF colour: check whether trimesh's 3MF support carries colour; add a minimal dep only if not. Keep dependency surface minimal.
- Python ≥3.11 (for `tomllib`). CI matrix 3.11 / 3.12.

---

## Testing requirements

- **Lines + branches ≥85%**, branch measurement enabled.
- Security and exit-code branches must be **explicitly covered** regardless of headline number:
  - pickle refusal, path-traversal rejection, size-cap enforcement
  - watertight-fail → EXIT_WATERTIGHT_FAILURE (11)
  - constraint-fail → EXIT_CONSTRAINT_FAILURE (12)
  - degenerate-input paths (single point, zero-extent axis)
- Round-trip tests per writer (write → read → compare).
- Golden-file byte-stability per format under fixed inputs.
- `fit_to_cube`: known bbox → known scale factor; degenerate input raises `ConstraintError`.
- `segment_by_scalar`: each band body independently watertight; domain coverage complete.
- **DTS regression gate (Phase 3):** full DTS suite green against `dsfab.fit_to_cube`.

Run: `pytest --cov=dsfab --cov-branch --cov-report=term-missing`

---

## Build phases

| Phase | Tag    | Builds |
|-------|--------|--------|
| 0     | v0.0.1 | **DONE** — Scaffold, pyproject.toml, CI, TOML config, exit codes, exceptions, types, CLAUDE.md, SHA-256 helper |
| 1     | v0.0.2 | `write_mesh` PLY path + path-traversal + size-cap + round-trip/golden tests — **unblocks SFS Phase 1** |
| 2     | v0.0.3 | `write_mesh` OBJ(+MTL) / STL / 3MF; full dispatch; `"gltf"` guard |
| 3     | v0.0.4 | `fit_to_cube` core + DTS re-point + DTS-green gate |
| 4     | v0.0.5 | `validate_printability` |
| 5     | v0.0.6 | `segment_by_scalar` + `render_legend_png` |
| 6     | v0.1.0 | `write_manifest` + provenance; first complete public API — **dsfab ready for SFS Phase 2** |
| 7     | v0.2.0 | GLB/glTF writer, validated alongside SFS three.js viewer |

**Sequencing constraints:**
- PLY (Phase 1) must exist before SFS Phase 1.
- Full module + DTS-green extraction must land before SFS Phase 2.

---

## Repo conventions

- venv at `C:\venvs\dsfab` (outside OneDrive).
- `ruff` + `mypy --strict`. Feature branches, conventional commits.
- Phase-gated with explicit exit criteria per phase.
- pip-installable; PyPI-published at v0.1.0. Path dependency for SFS/DTS until then.
- TOML config via `tomllib` (stdlib 3.11+), loaded by `dsfab._config`.

---

## Open items for Claude's judgement

1. **3MF colour fidelity** — check trimesh's 3MF colour support at Phase 2. Add `lib3mf` or equivalent only if needed.
2. **min_feature_mm measurement** — edge-length floor vs. thin-wall detection. Propose approach in Phase 4; document it; expose as config knob.
3. **cividis through segmentation** — confirm `cividis` carries through `segment_by_scalar` and `render_legend_png` identically at Phase 5.
