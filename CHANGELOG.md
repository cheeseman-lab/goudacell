# Changelog

## 0.5.1

- **Re-sync to brieflow v1.5.2.** The vendored phenotype code now carries named-object support
  as released: derived objects (`from`: overlap, touching within one parent, parent_minus),
  custom objects built by a registered function, a zero-row table with every column for a tile
  without objects, and `np.isin` in place of `np.in1d`. goudacell's config still sets one
  object, so derived and custom objects are not reachable from goudacell yet.
- **Secondary objects on brieflow 1.5.2.** Count mode, named objects and the `cell_median_mad`
  threshold now run (0.5.0 stopped them until this re-sync). Count mode matches brieflow: the
  per-object table is the per-spot table from detection (no full feature set per spot), and its
  columns use the feature channel names (`second_obj_<channel>_mean`) instead of `ch<index>`.
  The notebook preview no longer fails in count mode.

## 0.5.0

- **Labeler.** `goudacell labels from-run CONFIG OUT` turns a finished run into one offline HTML
  page that shows the masks on the images; annotators fix outlines and export a zip.
  `labels read` writes the returned masks, `labels next` starts the next round from them, and
  `labels pack`/`labels html` compare several models. `goudacell segment` writes a
  `.meta.json` next to each mask saying how it was made. The page tells the annotator where to
  copy the export back to (the host and folder the labeler was made in).
- **Fine-tuning.** `goudacell labels train SPEC EXPORT OUT` fine-tunes cpsam (Cellpose 4) or
  cyto3 (Cellpose 3) on the accepted tiles, with the input `goudacell segment` gives Cellpose in
  dual mode; the weights run as `cell_model` at the same cell diameter. `labels score` compares
  models on the held-out `test` tiles: cells found (F1 at IoU 0.5) and outline accuracy (mean
  IoU, F1 at IoU 0.75, outline distance in px). A spec field's `start` sets the model its tiles
  open on.
- **Secondary objects for brieflow 1.5.2.** Named objects, count mode (`second_obj_mode`,
  `foci_radius`, `foci_threshold`) and the `cell_median_mad` threshold (`threshold_k`, default 5:
  a cutoff k robust noise SDs above the in-cell median, which follows brightness and does not
  invent objects where a perturbation removes them). Generating a config prints the brieflow
  keys. Running these needs the vendored brieflow at 1.5.2; until the re-sync they raise a
  clear error. The vendored brieflow is still v1.5.1.
- README is one guide (workflow, outputs, labeler, CellProfiler); the repo is `ruff format`ted.

## 0.4.3

- **brieflow 1.5.1.** The vendored phenotype modules are re-synced to brieflow `v1.5.1` (61457ae).
  brieflow now installs Cellpose 3.1.0 (as `cellpose3`; cyto3, cyto2, cyto, nuclei) next to
  Cellpose 4 (`cellpose`; cpsam) and picks the version from the model name, so goudacell does
  too: one `.[cellpose]` extra replaces `.[cellpose3]`/`.[cellpose4]`, the notebook offers
  every model, dual mode segments nuclei with `cpsam` next to `cpsam` cells (else `nuclei`),
  and `estimate_diameter` uses the Cellpose 3.1.0 size model. `get_cellpose_version(model)`
  reports the package that runs `model`.
- **New dependencies**: `pyarrow` (brieflow's `file_utils`, now vendored) and StarDist with a
  CPU TensorFlow, pinned as brieflow pins them, for StarDist secondary objects.

## 0.4.2

- **brieflow 1.5.0.** The vendored phenotype modules are re-synced to brieflow `v1.5.0` (e75f6b5), where
  the `zarr3` line became brieflow `main`. Cytoplasm identification is vectorized (same masks),
  Cellpose models are built once per process, and the segmentation functions print their QC block
  only with `verbose=True`.

## 0.4.1

- **Cytoplasm needs reconciled masks.** Cytoplasm (and its features, and the cytoplasm given
  to secondary objects) is built only when every nucleus shares its label with the cell it
  overlaps (`segment.masks_reconciled`); otherwise it is skipped with a warning. 0.4.0 only
  compared label counts, so unreconciled masks with equal counts paired unrelated objects.
- **Environment check**: an importable `cellprofiler` no longer blocks `import goudacell`.
  The check refuses the `goudacell_cp` env by name and interpreters below goudacell's
  Python/numpy requirements (naming the CellProfiler env when it is one).
- **Configs from 0.3**: `cellprofiler_cmd: cellprofiler` counts as unset when no
  `cellprofiler` is on PATH, so discovery finds the `goudacell_cp` env (logged once).
  Explicit paths still win.
- **CellProfiler timeout** is `feature_extraction.cellprofiler_timeout` (default 3600 s,
  `null` for no limit; was a fixed 600 s). A timeout raises an error naming the setting.
- **`sync_brieflow.py --check`** compares against the pinned `BRIEFLOW_COMMIT` by default,
  not the checkout's HEAD (`--ref` still overrides).
- **Docs and scripts**: the SLURM scripts no longer hard-code a partition (pass
  `--partition` or set `SBATCH_PARTITION`) and activate conda through its shell hook
  (`GOUDACELL_ENV` names the env); README and CLAUDE.md drop site-specific wording and
  describe the notebook's `masks/<name>/` and `features/<name>/` layout; `goudacell segment`
  no longer prints the ignored `dual.nuclei_model`.

## 0.4.0

goudacell now runs brieflow's phenotype code, vendored unchanged from brieflow `zarr3` @
`f03a2c8` by `scripts/sync_brieflow.py` into `src/goudacell/brieflow/`. Masks and features
match brieflow's for the same parameters.

### Upgrading from 0.3

Outputs change for existing configs:

- **Dual-mode masks change slightly.** The cytoplasm channel is prepared with brieflow's
  `image_log_scale`, not `log1p`: typically ±1-2 objects per 150 and a mean IoU of ~0.91
  against 0.3.0 cell masks. `dual.nuclei_model` is ignored; nuclei are always segmented with
  `nuclei` (Cellpose 3) or `cpsam` (Cellpose 4).
- **Nuclei-only mode** segments the DAPI plane after brieflow's preprocessing: it is
  normalized to its 99.5th percentile and converted to uint8 before Cellpose (0.3.0 passed the
  raw image). It uses the config's `model` (0.3.0 forced `nuclei`); a config without `model:`
  now uses `cyto3`, so set `model: nuclei` explicitly.
- **Cytoplasm = cell minus that cell's own nucleus** (0.3.0 subtracted every nucleus). This
  changes cytoplasm features for cells overlapped by a neighbour's nucleus. `reconcile: null`
  now produces no cytoplasm features.
- **Feature columns**: `*_int`/`*_int_edge` are renamed `*_integrated`/`*_integrated_edge`.
  New columns: `*_bounds_0..3`, cytoplasm neighbor measurements and `num_nuclei`. The column
  order changed. With secondary objects on, you also get `*_second_obj_mask.tif`,
  `*_second_obj_features.csv` and per-cell object summary columns.
- **cp_measure** is now brieflow's extractor with cp-measure 0.1.18 (was 0.1.12). With 0.1.18
  `*_IntensityEdge` is ~0 for most objects (brieflow gives the same values), cytoplasm
  columns shift with the cytoplasm definition above, and the table still has no `label`
  column.
- **Notebook defaults** now follow brieflow's: reconcile `contained_in_cells`, cell flow
  threshold 1.0, edge removal on.
- **API**: removed `goudacell.cp_emulator`, `goudacell.feature_table_utils`,
  `goudacell.features_cp_measure`, `features.FEATURES_BASIC` and
  `extract_features(foci_params=...)`. `segment.reconcile_nuclei_cells` is still importable.
- **CellProfiler backend**: fixed. 0.3.0 silently returned empty tables; it now joins the
  Nuclei/Cells/Cytoplasm tables on the mask `label` and raises on a failed run. It finds
  CellProfiler by itself (`GOUDACELL_CELLPROFILER`, PATH, or the `goudacell_cp` env made by
  `scripts/setup_cellprofiler_env.sh` from `envs/cellprofiler.yml`) and runs a default pipeline
  when `pipeline_file` is unset. `cellprofiler_cmd` defaults to unset instead of
  `"cellprofiler"`; an explicit command still wins. The command is checked to be CellProfiler
  4.2.x before any segmentation.
- **Wrong-env check**: `import goudacell` raises in the `goudacell_cp` env, on Python < 3.10 or
  with numpy < 2, with a message saying to switch to the `goudacell` env.
- **`goudacell segment` exit status**: it now ends with a summary of the failed files and exits
  1 when every file failed (0.3.0 always exited 0). A partial failure still exits 0.
- **numpy** is pinned below 2.4: numpy 2.4 removed `np.in1d`, which the vendored foci and
  secondary-object code calls.
