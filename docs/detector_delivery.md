# Shared detector groups and ET delivery

`et-mainsim run et-detector-delivery` delivers 27 × 27 crops of the same
digitized detector exposures. A task covers one observing grid and one
coadd factor. Each scope runs its own detector response and noise. Assign
whole coadds to workers. Photsim7 builds the scene, attitude and variability
over the full grid even when a worker runs only the last shard.

Use the exact dependency commits in [the installation guide](../README.md).
The single-frame `et-full-frame` workflow, shared image shards and independent
target simulations retain their own product contracts. This command keeps
the science profile `unclaimed`.

## Inputs

Paths in the JSON configuration are relative to the configuration file.
For a six-raw, two-coadd example with a start index of 60, use a configuration
like this one with your prepared catalog and matching source IDs.

```json
{
  "schema_id": "et_mainsim.detector_delivery_config.v1",
  "spec_path": "spec.json",
  "catalog_path": "catalog.json",
  "variability_path": "signal.json",
  "target_ids": ["202", "101"],
  "data_root": "assets",
  "absolute_raw_frame_start_index": 60,
  "max_raw_frames_per_shard": 3,
  "cpu_threads": 1,
  "output_root": "results",
  "run_id": "example"
}
```

- `spec_path` holds a Photsim7 `SimulationSpec.to_json_dict()` document.
  Set `science_profile.coadd_mode` to `final_dn`, keep profile and composition
  `unclaimed` and leave `stamp_product_type` unset. The detector products
  require rounded, digitized raw DN, 10 s integrations and complete groups
  of 2 to 65,535 raw frames. Set `observation.n_raw_frames_per_coadd` to 3 for
  this example. Keep the background DC and select
  `artifacts.background_output_policy` of `expectation` or `all`.
  Disable scripted sensitivity, whole-pixel normal and sinusoidal gains,
  flat-field correction and implicit transit injection. The command rejects
  unmodeled configuration and noncoincident scope layouts.
- Set `catalog.source_type` to `prepared` and leave the implicit source and cache
  paths empty. Supply a verified frozen Gaia scene directory, or a JSON object
  with `data`, `metadata` and `raw_source_arrays` for a `PreparedStarCatalog`.
  Prepared sources need unique nonnegative int64 IDs, initial `frame_xpix`,
  `frame_ypix` and the geometry metadata required by the spec.
  Pin IDs as decimal strings in configuration and summary files when they
  exceed the exact integer range of double precision.
- Optional `signal.json` may contain
  `{"source_ids":["101"],"relative_flux":[[1,0.5,1.5,0.25,1,0.875]]}`.
  Supply one exposure-averaged factor per raw over the entire observation for
  each listed source. Unlisted sources retain their nominal counts. A zero
  weight makes that frame's fraction undefined and fails the group's capture
  QA. ET v2 requires a positive group denominator, so an entirely dark group
  for a requested variable target fails preflight.
- Supply consecutive 10 s integrations. Each v2 sample stores the start and
  the sum of the raw integrations. Preflight rejects gaps inside a group or
  between groups using the series reader's timing tolerance. For CMOS the
  integration includes readout. A separate CCD readout gap is unsupported.
  Explicit `frame_start_s` are seconds from the observation start, even for
  nonzero absolute raw indices. With a regular grid ET uses the absolute
  raw index times 10 s.
- The absolute start defaults to zero and must lie on a coadd boundary.
  The shard size limits the number of raw frames assigned at once and must
  accommodate a complete group. It does not change exposure timing. Shard
  indices are zero-based within the plan. The plan's global window indices
  are translated to observation-local coadd indices for rendering.

## Execution and recovery

```sh
et-mainsim run et-detector-delivery --config config.json --dry-run
et-mainsim run et-detector-delivery --config config.json --shard-index 1 --worker-rank 7
et-mainsim run et-detector-delivery --config config.json --shard-index 0 --worker-rank 2
et-mainsim run et-detector-delivery --config config.json --verify-only
```

Without selectors the command runs all scopes and groups. Repeat `--scope-id`
or `--shard-index` to choose subsets. Different processes can claim disjoint
pairs on a POSIX filesystem supporting advisory locks and hard links. For CUDA
select one visible GPU per worker and use the same backend, precision and
device model throughout a run. The dry run validates assets, catalog and runtime
without creating output. Verification reopens every product and uses the
recorded rendering environment, so it can run with CUDA hidden.

`plan.json` binds the effective spec, files, assets, ordered targets, runtime
and scope IDs. Worker rank, execution order and shard size are excluded.
Rerunning the command reuses only validated products. A changed input, code
identity or inconsistent saved product stops the run. Keep the failed directory
and start a different run ID when inputs change.

Each `scope-S/group-GGGGGGGG` has two publication boundaries.

1. The worker renders a fresh `attempt-*` or reads a pinned parent. It checks
   the raw DN sum, timing, scope, signal factors, target windows and parent
   digest before publishing `parent.json`. Unfinished attempts remain available
   for inspection. A retry starts that entire group afresh if no parent was
   committed.
2. The worker writes `components.npz` and one atomic `target-ID.h5` per target.
   Each HDF5 write uses a fresh private `.delivery-*` directory under the
   process-lifetime group lock. The worker hard-links the validated file
   into place without replacing an existing target. A hard kill may leave
   a partial file and writer lock in the private directory. A retry leaves
   these files untouched and never takes them as input.
   It reads back the files, checks every field against the parent, derives
   photometry and publishes the group `complete.json`. A retry after the parent
   commit can finish missing targets without rendering. Completed groups must
   pass verification in full, including files that would otherwise be
   regenerable.

The last worker verifies coverage and publishes the run-level `complete.json`.
A partial run returns `partial` and has no final summary. The summary contains
one row per time group, target IDs in requested order, ordered scope report
digests, and the sum of valid single-scope aperture fluxes in electrons.
A failed capture or invalid aperture in any scope produces a null sum for that
target and cadence. The individual statuses and detector flags remain available.

## Reading the products

Each HDF5 uses `et_mainsim.stamp_delivery_bundle.v2`. Its stable manifest binds
the run, scope, source and initial window. The `time_shard` block carries the
parent digest, component digest, physical RNG scopes, and one capture record
per absolute raw with its DN and stage-trace digests. The weighted capture
fraction uses the target's effective electron counts before detector response.
An independent sum checks the denominator, weighted fraction and truncation
flags at delivery and verification. Use `--verify-only` for this parent check.
For accepted consecutive groups the existing `reduce_stamp_delivery_series_v1`
reader accepts the target's HDF5 paths in any order.

`components.npz` has int64 `source_ids` and float64 electron planes with axes
`(target, y, x)`. It keeps the sky, scattered light, dark current, target and
neighbor expectations. With `all` it also keeps the three actual nonstellar
draws and their sum as diagnostics. Reference photometry uses the nonstellar
expectation in the HDF5, never the draws. It retains neighboring stellar flux.
Aperture validity uses the physical mask, saturation and cosmic counts.
Frame-preview and event-export switches belong to the separate single-frame
artifact writer. This workflow stores raw DN and group quality counts.

## Existing Gaia parents

For one complete, previously verified Gaia group per scope, the helper
below prepares an index from `photsim7.gaia_replay.v1` receipts and a separate
fresh request for the identical grid with both kinds of background planes.

```sh
python scripts/prepare_detector_replay.py /path/to/frozen-replay new-directory
et-mainsim run et-detector-delivery --config new-directory/indexed.json
et-mainsim run et-detector-delivery --config new-directory/render.json
```

An optional `parent_index_path` points to a JSON object with
`schema_id=et_mainsim.detector_parent_index.v1`, the frozen `scene_sha256`,
`asset_sha256` listing every distinct asset digest, and `parents`.
Each row supplies `scope_id`, observation-local `coadd_index`, `directory`
and `manifest_sha256`. Every requested pair needs exactly one row. The
original directories remain read-only dependencies. Verification still needs
the scene, its source files, the assets and the indexed parent directories.

The automated [detector workflow tests](../tests/test_detector_delivery.py)
construct their own small two-star inputs and exercise real CPU rendering,
process sharding, recovery, rejection and continuous photometry.
