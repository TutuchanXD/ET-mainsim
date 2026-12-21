"""ET verification at the boundary between detector groups and stamp products."""

from __future__ import annotations

import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from ._group_io import _digest, _no_symlinks, _sha
from .reference_photometry import reduce_stamp_delivery_series_v1
from .shared_exposure import _fsync_directory
from .stamp_delivery import (
    STAMP_DELIVERY_SCHEMA_ID, StampDeliveryBundle, read_stamp_delivery_bundle,
    write_stamp_delivery_bundle,
)


_PLANES = ("final_dn", "background_expectation_e", "column_noise_sum_dn_by_x", "valid_mask",
           "fullwell_count", "adc_low_count", "adc_high_count", "cosmic_count")
_VECTORS = ("bias_level_sum_dn", "time_start_seconds", "exposure_seconds",
            "raw_frame_start_index", "raw_frame_stop_index_exclusive")
_CAPTURE = ("captured_flux_fraction", "captured_flux_denominator_e", "captured_flux_qa_pass")
_EXPECTATIONS = ("sky_expectation_e", "scattered_light_expectation_e", "dark_current_expectation_e",
                 "target_stellar_expectation_e", "neighbor_stellar_expectation_e")
_DRAWS = ("sky_realization_e", "scattered_light_realization_e", "dark_current_realization_e",
          "background_realization_e")


def check_parent(run, scope, index, manifest, pin):
    """Rebind a verified upstream manifest to this request, not just to its own inputs."""
    m = manifest
    identity = run.plan["identity"]
    physical = m["context"]["physical_observation_identity"]
    origin = run.config.absolute_raw_frame_start_index
    first = origin + index * run.factor
    if (m["manifest_sha256"] != pin or _digest(m["effective_spec"]) != _digest(identity["effective_spec"])
            or physical["absolute_raw_frame_start_index"] != origin or physical["spacecraft_id"] != "et"
            or _digest(physical["scope"]) != _digest(run.scopes.identity_for(scope).to_metadata())
            or m["coadd_index"] != index or m["raw_frame_start_index"] != first
            or m["raw_frame_stop_index_exclusive"] != first + run.factor
            or not m["raw_dn_saved"] or m["raw_electron_diagnostic"]
            or m["mean_cosmic_events_per_frame"] is not None or m["cosmic_allow_partial"] is not True
            or set(m["renderer_options"]) - {"progress"}):
        raise ValueError("wrong parent digest, effective spec, scope, render options or time group")
    if (m["services"]["catalog"].get("frozen_gaia_scene") != identity["scene"]
            or m["source_variability"] != identity["source_variability"]
            or _digest(m.get("stellar_components", {}).get("source_ids")) != _digest(run.config.target_ids)
            or _digest([t["window"] for t in m["targets"]]) != _digest(list(run.windows.values()))):
        raise ValueError("wrong parent scene, variability, ordered targets or initial windows")
    variable = run.variability
    for j, row in enumerate(m["raws"]):
        truth = row["source_truth"]
        samples = truth["variable_sources"]
        expected = {} if variable is None else {
            int(key): float(factors[index * run.factor + j])
            for key, factors in zip(variable.source_ids, variable.relative_flux, strict=True)
        }
        actual = dict(zip(samples["source_id"], samples["source_relative_flux_factor"], strict=True))
        if (truth["source_count"] != run.catalog.n_sources or actual != expected
                or len(actual) != len(samples["source_id"])
                or row["science_rng_scope"]["absolute_raw_frame_index"] != first + j):
            raise ValueError("parent raw scene, frame or variability samples disagree with the request")


def _histories(manifest):
    """Join by exact source ID and check the physical denominator before any HDF5 write."""
    histories = {t["source_id"]: [] for t in manifest["targets"]}
    for row in manifest["raws"]:
        truth = row["source_truth"]["variable_sources"]
        weights = dict(zip(truth["source_id"], truth["source_effective_photon_count_electron"], strict=True))
        for sample in row["target_psf_support"]:
            key = sample["source_id"]
            weight = sample["effective_photon_count_electron"]
            fraction = sample["captured_flux_fraction"]["requested_window_valid_detector"]
            status = "measured" if weight > 0 else "undefined_zero_effective_photon_count"
            if (not math.isfinite(weight) or weight < 0 or weights.get(key, weight) != weight
                    or sample["measurement_status"] != status or (fraction is None) != (weight == 0)
                    or (fraction is not None and not 0 <= fraction <= 1 + 1e-6)
                    or set(sample["truncation"]) != {"detector_edge", "requested_window"}
                    or any(type(v) is not bool for v in sample["truncation"].values())):
                raise ValueError(f"invalid raw capture measurement or source weight for {key}")
            histories[key].append({
                **sample, "source_id": str(key),
                "absolute_raw_frame_index": row["timing"]["absolute_raw_frame_index"],
                "raw_dn_sha256": row["dn_sha256"], "stage_trace_sha256": row["stage_trace_sha256"],
            })
    for target in manifest["targets"]:
        rows = histories[target["source_id"]]
        frames = range(manifest["raw_frame_start_index"], manifest["raw_frame_stop_index_exclusive"])
        weights = [sample["effective_photon_count_electron"] for sample in rows]
        fractions = [sample["captured_flux_fraction"]["requested_window_valid_detector"] for sample in rows]
        denominator = math.fsum(weights)
        passed = all(f is not None and not any(r["truncation"].values())
                     for r, f in zip(rows, fractions, strict=True))
        # The producer adds in time order. fsum is an independent reduction.
        tol = 4 * len(rows) * np.finfo(float).eps
        if ([r["absolute_raw_frame_index"] for r in rows] != list(frames)
                or passed != target["captured_flux_qa_pass"] or denominator <= 0
                or not math.isclose(denominator, target["captured_flux_denominator_e"], rel_tol=tol)):
            raise ValueError("inconsistent raw capture interval, QA or denominator")
        numerator = math.fsum(w * f for w, f in zip(weights, fractions, strict=True) if f is not None)
        if not math.isclose(numerator / denominator, target["captured_flux_fraction"], rel_tol=tol):
            raise ValueError("inconsistent weighted capture fraction")
    return histories


def _components(path, crops, policy, *, verify):
    names = _EXPECTATIONS + (_DRAWS if policy == "all" else ())
    planes = {key: np.stack([crop[key] for crop in crops.values()]) for key in names}
    planes["source_ids"] = np.asarray(list(crops), dtype=np.int64)
    _no_symlinks(path)
    if not verify and not path.exists():
        temp = path.with_suffix(f".{uuid4().hex}.npz")
        try:
            with temp.open("xb") as out:
                np.savez(out, **planes)
                out.flush()
                os.fsync(out.fileno())
            path.hardlink_to(temp)
        finally:
            temp.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as saved:
        if sorted(saved.files) != sorted(planes):
            raise ValueError("invalid companion inventory")
        for key, expected in planes.items():
            actual = saved[key]
            if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                raise ValueError(f"companion {key} differs from the detector parent")
    return _sha(path)


def _bundle(run, scope, parent, target, history, planes, companion_sha):
    key = target["source_id"]
    # Only the time_shard block varies in a continuous target series. The
    # stable manifest keeps the run identity, scope, target and initial window.
    manifest = {
        "schema_id": "et_mainsim.detector_crop.v1", "scene_policy": "shared_exposure",
        "identity_sha256": run.identity, "scope_id": scope,
        "target_source_id": str(key), "window": target["window"],
        "measurement_domain": target["measurement_domain"],
        "time_shard": {
            "coadd_index": parent["coadd_index"], "parent_manifest_sha256": parent["manifest_sha256"],
            "rng_scopes": [r["science_rng_scope"] for r in parent["raws"]],
            "raw_capture": history, "components_sha256": companion_sha,
        },
    }
    return StampDeliveryBundle.from_arrays(
        product_kind="coadd", coadd_factor=run.factor, gain_e_per_dn=parent["gain_e_per_dn"],
        **{name: planes[name][np.newaxis] for name in _PLANES},
        **{name: [target[name]] for name in _CAPTURE},
        **{name: [parent[name]] for name in _VECTORS},
        manifest=manifest,
        provenance={"observation_product": "final_dn", "science_conformance_claim": False,
                    "background_realization_used": False},
    )


def _check_bundle(path, expected, *, verify):
    _no_symlinks(path)
    if not verify and not path.exists():
        # The process-lifetime group lock serializes retries. Isolate the
        # HDF5 writer's O_EXCL lock so a killed attempt cannot pin a target.
        # Publish only the validated inode, never replacing a racing file.
        with TemporaryDirectory(dir=path.parent, prefix=".delivery-") as scratch:
            staged = Path(scratch) / path.name
            write_stamp_delivery_bundle(staged, expected)
            path.hardlink_to(staged)
            _fsync_directory(path.parent)
    saved = read_stamp_delivery_bundle(path)
    for name, value in vars(expected).items():
        actual = getattr(saved, name)
        if isinstance(value, np.ndarray):
            same = actual.dtype == value.dtype and np.array_equal(actual, value)
        else:
            same = _digest(actual) == _digest(value)
        if not same:
            raise ValueError(f"{path.name} {name} disagrees with the detector parent")
    return saved


def _photometry(path, bundle):
    # Preserve all rejected parent crops, including truncated apertures.
    key = bundle.manifest["target_source_id"]
    passed = bool(bundle.captured_flux_qa_pass[0])
    report = {
        "source_id": key, "file_sha256": _sha(path), "capture_pass": passed,
        "captured_flux_fraction": float(bundle.captured_flux_fraction[0]),
        "captured_flux_denominator_e": float(bundle.captured_flux_denominator_e[0]),
        "flux_e": None, "status": "capture_rejected",
    }
    if not passed:
        return report
    result = reduce_stamp_delivery_series_v1([path], batch_frames=1)
    if result.aperture_valid[0]:
        if not np.isfinite(result.flux_e[0]):
            raise ValueError("non-finite flux for a valid aperture")
        report.update(status="valid", flux_e=float(result.flux_e[0]))
    else:
        report.update(status="aperture_invalid")
    return report


def deliver_group(run, scope, index, directory, parent, *, verify):
    """Reconstruct every delivery field from one verified immutable detector group."""
    m = parent.manifest
    histories = _histories(m)
    crops = {key: parent.target_stamp(key)[0] for key in run.config.target_ids}
    companion_sha = _components(
        directory / "components.npz", crops, m["background_output_policy"], verify=verify,
    )
    reports = []
    for target in m["targets"]:
        key = target["source_id"]
        bundle = _bundle(run, scope, m, target, histories[key], crops[key], companion_sha)
        path = directory / f"target-{key}.h5"
        saved = _check_bundle(path, bundle, verify=verify)
        reports.append(_photometry(path, saved))
    if {p.name for p in directory.glob("*.h5")} != {f"target-{k}.h5" for k in crops}:
        raise ValueError("unexpected target delivery files")
    return {
        "schema_id": "et_mainsim.detector_group.v1", "identity_sha256": run.identity,
        "scope_id": scope, "coadd_index": index, "parent_manifest_sha256": m["manifest_sha256"],
        "components_sha256": companion_sha, "background_output_policy": m["background_output_policy"],
        "background_realization_role": m.get("background_realization_role"),
        "source_truth_sha256": [raw["source_truth"]["sha256"] for raw in m["raws"]],
        "readout_seeds": [str(e["seed"]) for row in m["raws"] for e in row["rng_trace"]["entries"]
                          if e["stream_name"] == "readout.gaussian"],
        "targets": reports, **{name: m[name] for name in _VECTORS},
    }


def reduce_scopes(run, reports):
    """Sum only complete columns of single-scope photometry, in stable ID order."""
    from photsim7.scope_contract import (
        PhotometryReductionProvenance, ScopeReducedPhotometrySamples, sum_scope_reduced_samples,
    )

    first = reports[0]
    ids = list(map(str, run.config.target_ids))
    if [r["scope_id"] for r in reports] != list(run.scopes.scope_ids):
        raise ValueError("wrong ordered scope coverage")
    for report in reports:
        if ([t["source_id"] for t in report["targets"]] != ids
                or any(report[k] != first[k] for k in (*_VECTORS, "coadd_index", "source_truth_sha256"))):
            raise ValueError("inconsistent target IDs, time intervals or shared stellar inputs")
    flux = np.asarray([[t["flux_e"] for t in r["targets"]] for r in reports], dtype=np.float64)
    valid = np.isfinite(flux).all(axis=0)
    totals = [None] * len(ids)
    if valid.any():
        samples = ScopeReducedPhotometrySamples(
            samples=flux[:, valid], scope_ids=run.scopes.scope_ids,
            provenance=PhotometryReductionProvenance(
                reducer_id="et_mainsim.reduce_stamp_delivery_series_v1",
                input_product_schema_id=STAMP_DELIVERY_SCHEMA_ID, input_image_domain="dn",
            ),
        )
        for i, value in zip(np.flatnonzero(valid), sum_scope_reduced_samples(samples), strict=True):
            totals[i] = float(value)
    return {
        "coadd_index": first["coadd_index"], "source_ids": ids, "scope_sum_e": totals,
        "group_sha256": [_digest(r) for r in reports], "eligible": int(valid.sum()),
        **{key: first[key] for key in _VECTORS if key != "bias_level_sum_dn"},
    }
