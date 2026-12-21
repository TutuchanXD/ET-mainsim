"""End-to-end detector workflow tests with small real Photsim7 exposures."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from et_mainsim.detector_delivery import CONFIG_SCHEMA, DetectorDeliveryConfig, run_detector_delivery
from et_mainsim.reference_photometry import reduce_stamp_delivery_series_v1
from et_mainsim.stamp_delivery import read_stamp_delivery_bundle


def make_inputs(root, scopes=2, policy="all"):
    from test_equivalent_coadd_workflow import make_inputs as make_reference
    from photsim7.specs import ScienceProfileSpec

    _, request, _ = make_reference(root, cadence=30)
    spec = request.derivation.source_spec
    spec = replace(
        spec, observation=replace(spec.observation, n_frames=6, n_raw_frames_per_coadd=3),
        instrument=replace(spec.instrument, telescope_count=scopes),
        science_profile=ScienceProfileSpec(coadd_mode="final_dn", science_realization_id=17),
        artifacts=replace(spec.artifacts, background_output_policy=policy),
    )
    (root / "spec.json").write_text(json.dumps(spec.to_json_dict()))
    (root / "signal.json").write_text(json.dumps({
        "source_ids": [101], "relative_flux": [[1., .5, 1.5, .25, 1., .875]],
    }))
    args = dict(
        schema_id=CONFIG_SCHEMA, spec_path="spec.json", data_root="assets", run_id="test",
        catalog_path="catalog.json", output_root="results", target_ids=["202", "101"],
        absolute_raw_frame_start_index=60, variability_path="signal.json", max_raw_frames_per_shard=3,
    )
    (root / "config.json").write_text(json.dumps(args))
    return DetectorDeliveryConfig.from_file(root / "config.json")


def group(config, scope=0, index=0):
    return config.directory / f"scope-{scope}" / f"group-{index:08d}"


def read(path):
    return json.loads(path.read_text())


def parent_path(directory):
    return directory / read(directory / "parent.json")["directory"]


def test_complete_plan_series_and_measurements(tmp_path):
    config = make_inputs(tmp_path)
    plan = run_detector_delivery(config, dry_run=True)
    assert not config.directory.exists()
    assert plan["identity"]["group_count"] == 2
    assert len(plan["time_shards"]["shards"]) == 2
    result = run_detector_delivery(config)
    assert result["status"] == "completed"
    assert result["completed_groups"] == 4
    assert run_detector_delivery(config, verify_only=True) == result
    summary = read(config.directory / "complete.json")
    assert summary["science_conformance_claim"] is False
    assert summary["scope_ids"] == [0, 1]
    for scope in (0, 1):
        paths = [group(config, scope, i) / "target-101.h5" for i in range(2)]
        series = reduce_stamp_delivery_series_v1(paths[::-1], batch_frames=1)
        np.testing.assert_array_equal(series.raw_frame_start_index, [60, 63])
        np.testing.assert_array_equal(series.time_seconds, [600, 630])
        for i, path in enumerate(paths):
            d = path.parent
            m = read(parent_path(d) / "manifest.json")
            bundle = read_stamp_delivery_bundle(path)
            hist = bundle.manifest["time_shard"]
            assert hist["parent_manifest_sha256"] == m["manifest_sha256"]
            assert hist["rng_scopes"] == [row["science_rng_scope"] for row in m["raws"]]
            assert bundle.manifest["scene_policy"] == "shared_exposure"
            assert bundle.manifest["target_source_id"] == "101"
            assert bundle.coadd_factor == 3 and bundle.final_dn.dtype == np.uint64
            assert bundle.provenance["background_realization_used"] is False
            samples = hist["raw_capture"]
            assert [s["raw_dn_sha256"] for s in samples] == [r["dn_sha256"] for r in m["raws"]]
            weights = [s["effective_photon_count_electron"] for s in samples]
            np.testing.assert_allclose(np.divide(weights, weights[0]), ([1., .5, 1.5], [1., 4., 3.5])[i])
            np.testing.assert_allclose(bundle.captured_flux_denominator_e, [np.sum(weights)])
            with np.load(d / "components.npz") as planes:
                np.testing.assert_array_equal(planes["source_ids"], [202, 101])
                names = ("sky", "scattered_light", "dark_current")
                draws = sum(planes[k + "_realization_e"] for k in names)
                np.testing.assert_array_equal(draws, planes["background_realization_e"])
                assert not np.array_equal(draws[1], bundle.background_expectation_e[0])
                np.testing.assert_array_equal(bundle.background_expectation_e[0],
                                              sum(planes[k + "_expectation_e"][1] for k in names))
            calibrated = ((bundle.final_dn[0].astype(float) - 10500.) * 1.4
                          - bundle.background_expectation_e[0])
            assert series.flux_e[i] == calibrated[7:20, 7:20].sum()
    for i, row in enumerate(summary["groups"]):
        assert row["eligible"] == 2 and row["source_ids"] == ["202", "101"]
        reports = [read(group(config, scope, i) / "complete.json") for scope in (0, 1)]
        for n, value in enumerate(row["scope_sum_e"]):
            assert value == sum(r["targets"][n]["flux_e"] for r in reports)


def test_sharded_worker_retry_is_identical_to_serial_and_repartitions(tmp_path, monkeypatch):
    config = make_inputs(tmp_path)
    reference = replace(config, run_id="serial", max_raw_frames_per_shard=6)
    expected = run_detector_delivery(reference)
    partial = run_detector_delivery(config, shard_indices=[1], worker_rank=7, scope_ids=[1, 0])
    assert partial["status"] == "partial" and partial["completed_groups"] == 2
    assert partial["identity_sha256"] == expected["identity_sha256"]
    with pytest.raises(ValueError, match="incomplete"):
        run_detector_delivery(config, verify_only=True)
    original = group(config, 1, 1) / "target-101.h5"
    stamp = original.stat().st_mtime_ns
    assert run_detector_delivery(
        replace(config, max_raw_frames_per_shard=6), worker_rank=1,
    )["status"] == "completed"
    assert original.stat().st_mtime_ns == stamp
    for i in (0, 1):
        for scope in (0, 1):
            left, right = group(config, scope, i), group(reference, scope, i)
            for name in ("manifest.json", "final_dn.npy", "background_realization_e.npy"):
                assert (parent_path(left) / name).read_bytes() == (parent_path(right) / name).read_bytes()
            for name in ("target-101.h5", "target-202.h5"):
                a, b = (read_stamp_delivery_bundle(path / name) for path in (left, right))
                assert a.manifest == b.manifest
                for field, value in vars(a).items():
                    if isinstance(value, np.ndarray):
                        np.testing.assert_array_equal(value, getattr(b, field))
    import photsim7.pipelines as api
    monkeypatch.setattr(api, "build_multiscope_full_frame_services", lambda *a, **k: pytest.fail("redrew"))
    assert run_detector_delivery(config, worker_rank=123) == run_detector_delivery(config, verify_only=True)


def test_mid_delivery_retry_keeps_parent_and_committed_target(tmp_path, monkeypatch):
    import et_mainsim._detector_products as products

    config = make_inputs(tmp_path, scopes=1, policy="expectation")
    original = products.write_stamp_delivery_bundle

    def interrupt(path, bundle):
        if "101" in path.name:
            raise RuntimeError("interrupted before second target")
        return original(path, bundle)

    monkeypatch.setattr(products, "write_stamp_delivery_bundle", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_detector_delivery(config)
    d = group(config)
    one = d / "target-202.h5"
    stamp = one.stat().st_mtime_ns
    parent = parent_path(d)
    assert not (d / "complete.json").exists()
    assert not (config.directory / "complete.json").exists()
    monkeypatch.setattr(products, "write_stamp_delivery_bundle", original)
    assert run_detector_delivery(config)["status"] == "completed"
    assert parent_path(d) == parent and one.stat().st_mtime_ns == stamp
    with np.load(d / "components.npz") as data:
        assert not any("realization" in name for name in data.files)


def test_sigkill_during_target_write_preserves_commits_and_can_resume(tmp_path):
    import signal
    import subprocess
    import sys

    config = make_inputs(tmp_path, scopes=1)
    child = """
import os, signal, sys
from pathlib import Path
import et_mainsim.stamp_delivery as delivery
from et_mainsim.detector_delivery import DetectorDeliveryConfig, run_detector_delivery

write = delivery._write_dataset
def interrupt(handle, name, value):
    write(handle, name, value)
    if name == "final_dn" and "target-101.h5" in Path(handle.filename).name:
        handle.flush()
        os.kill(os.getpid(), signal.SIGKILL)

delivery._write_dataset = interrupt
run_detector_delivery(DetectorDeliveryConfig.from_file(sys.argv[1]))
"""
    process = subprocess.run(
        [sys.executable, "-c", child, str(tmp_path / "config.json")],
        env=_worker_environment(), capture_output=True, text=True, timeout=100,
    )
    assert process.returncode == -signal.SIGKILL, process.stderr
    folder = group(config)
    assert not (folder / "target-101.h5").exists()
    assert not (folder / "complete.json").exists()
    assert not (config.directory / "complete.json").exists()
    lock, = folder.rglob(".target-101.h5.lock")
    partial, = folder.rglob(".target-101.h5.*.partial")
    files = [folder / "parent.json", parent_path(folder) / "manifest.json", folder / "components.npz",
             folder / "target-202.h5", lock, partial]
    before = [(p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in files]
    result = run_detector_delivery(config, worker_rank=9)
    assert result["status"] == "completed" and result == run_detector_delivery(config, verify_only=True)
    assert (folder / "target-101.h5").is_file()
    assert before == [(p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in files]


def test_target_publication_never_replaces_a_competing_file(tmp_path, monkeypatch):
    import et_mainsim._detector_products as products

    config = make_inputs(tmp_path, scopes=1)
    folder = group(config)
    target = folder / "target-202.h5"
    write = products.write_stamp_delivery_bundle

    def competing_writer(path, bundle):
        write(path, bundle)
        with target.open("xb") as out:
            out.write(b"another writer")

    monkeypatch.setattr(products, "write_stamp_delivery_bundle", competing_writer)
    with pytest.raises(FileExistsError):
        run_detector_delivery(config)
    assert target.read_bytes() == b"another writer"
    assert not list(folder.glob(".delivery-*"))
    assert not (folder / "complete.json").exists()
    assert not (config.directory / "complete.json").exists()


def test_interrupted_raw_group_is_recomputed_without_reusing_partial_files(tmp_path, monkeypatch):
    import photsim7.pipelines as api

    config = make_inputs(tmp_path, scopes=1)
    render = api.run_full_frame_coadd

    def stop(*args, **kwargs):
        d = kwargs["output_dir"]
        d.mkdir(parents=True)
        (d / "raw_00000060.npy").write_bytes(b"truncated")
        raise RuntimeError("worker killed")

    monkeypatch.setattr(api, "run_full_frame_coadd", stop)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_detector_delivery(config)
    d = group(config)
    assert not (d / "parent.json").exists() and not (d / "complete.json").exists()
    partial, = d.glob("attempt-*")
    monkeypatch.setattr(api, "run_full_frame_coadd", render)
    assert run_detector_delivery(config)["status"] == "completed"
    assert parent_path(d) != partial and (partial / "raw_00000060.npy").read_bytes() == b"truncated"


@pytest.mark.parametrize("damage", [
    "raw", "weight", "frame", "scope", "independent", "parent", "components",
    "swapped", "missing", "qa", "marker", "summary", "symlink",
])
def test_completed_deliveries_fail_closed_without_replacing_data(tmp_path, damage):
    import h5py

    config = make_inputs(tmp_path, scopes=1)
    run_detector_delivery(config)
    d = group(config)
    path = d / "target-101.h5"
    if damage == "raw":
        path = parent_path(d) / "raw_00000060.npy"
        path.write_bytes(b"altered")
    elif damage in ("weight", "frame", "scope", "independent", "parent"):
        with h5py.File(path, "r+") as handle:
            doc = json.loads(handle["manifest_json"][()])
            time_shard = doc["time_shard"]
            if damage == "weight":
                time_shard["raw_capture"][0]["effective_photon_count_electron"] *= 2
            elif damage == "frame":
                time_shard["raw_capture"][1]["absolute_raw_frame_index"] += 1
            elif damage == "scope":
                time_shard["rng_scopes"][1]["scope_id"] = 1
            elif damage == "independent":
                doc["scene_policy"] = "independent_target"
            else:
                time_shard["parent_manifest_sha256"] = "0" * 64
            handle["manifest_json"][()] = json.dumps(doc)
    elif damage == "components":
        path = d / "components.npz"
        with np.load(path) as z:
            planes = dict(z)
        planes["sky_realization_e"][0, 0, 0] += 1
        np.savez(path, **planes)
    elif damage == "swapped":
        path.write_bytes((group(config, 0, 1) / path.name).read_bytes())
    elif damage == "missing":
        path.unlink()
    elif damage == "qa":
        with h5py.File(path, "r+") as handle:
            handle["captured_flux_qa_pass"][0] = 0
    elif damage == "marker":
        path = d / "parent.json"
        path.write_text(json.dumps({**read(path), "directory": "../foreign-parent"}))
    elif damage == "summary":
        path = config.directory / "complete.json"
        path.write_text("{}")
    elif damage == "symlink":
        path.rename(d / "other")
        path.symlink_to(d / "other")
    corrupted = path.read_bytes() if path.exists() else None
    for verify in [True, False]:
        with pytest.raises((ValueError, FileNotFoundError)):
            run_detector_delivery(config, verify_only=verify)
        assert (path.read_bytes() if path.exists() else None) == corrupted


def test_zero_raw_weight_preserves_undefined_measurement_and_blocks_scope_sum(tmp_path):
    config = make_inputs(tmp_path, scopes=1)
    signal = read(config.variability_path)
    signal["relative_flux"][0][1] = 0.
    config.variability_path.write_text(json.dumps(signal))
    run_detector_delivery(config)
    report = read(group(config) / "complete.json")["targets"][1]
    assert report["status"] == "capture_rejected" and report["flux_e"] is None
    bundle = read_stamp_delivery_bundle(group(config) / "target-101.h5")
    history = bundle.manifest["time_shard"]["raw_capture"]
    assert history[1]["measurement_status"] == "undefined_zero_effective_photon_count"
    assert not bundle.captured_flux_qa_pass[0]
    series = read(config.directory / "complete.json")["groups"]
    assert series[0]["scope_sum_e"][1] is None and series[1]["scope_sum_e"][1] is not None
    signal["relative_flux"][0][:3] = [0.] * 3
    config.variability_path.write_text(json.dumps(signal))
    with pytest.raises(ValueError, match="zero capture denominator"):
        run_detector_delivery(config, dry_run=True)


def _worker_environment():
    import os
    import photsim7

    roots = [str(Path(__file__).resolve().parents[1] / "src"),
             str(Path(photsim7.__file__).resolve().parent.parent)]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(roots + [env["PYTHONPATH"]] if env.get("PYTHONPATH") else roots)
    return env


def test_two_cli_processes_use_full_grid_and_can_resume_read_only(tmp_path):
    import subprocess
    import sys

    config = make_inputs(tmp_path, scopes=2)
    env = _worker_environment()
    args = [sys.executable, "-m", "et_mainsim", "run", "et-detector-delivery",
            "--config", str(tmp_path / "config.json")]
    workers = [subprocess.Popen(
        [*args, "--shard-index", str(i), "--worker-rank", str(i + 2)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    ) for i in (1, 0)]
    states = []
    for proc in workers:
        out, err = proc.communicate(timeout=100)
        assert proc.returncode == 0, err
        states.append(json.loads(out)["status"])
    assert "completed" in states
    receipt = run_detector_delivery(config, verify_only=True)
    assert receipt["completed_groups"] == 4
    assert receipt["identity_sha256"] == run_detector_delivery(config, dry_run=True)["identity_sha256"]


@pytest.mark.parametrize("fault,pattern", [
    ("short", "entire observation"), ("tail", "complete groups"), ("offset", "align"),
    ("all_diagnostic", "expectation or all"), ("flat", "unconsumed"), ("independent", "stamp_product_type"),
    ("unknown", "unknown detector"), ("duplicate", "duplicate target"), ("float_id", "int64"),
    ("missing", "absent from catalog"), ("negative", "nonempty|int64"), ("implicit", "prepared catalog"),
    ("unbound", "prepared catalog"), ("injection", "variability"), ("unrecognized", "unmodeled"),
])
def test_invalid_science_requests_rejected_before_render(tmp_path, fault, pattern, monkeypatch):
    import photsim7.pipelines as api
    monkeypatch.setattr(api, "build_multiscope_full_frame_services", lambda *a, **kw: pytest.fail("render"))
    config = make_inputs(tmp_path)
    spec = read(config.spec_path)
    if fault == "short":
        config.variability_path.write_text(json.dumps({"source_ids": [101], "relative_flux": [[1., 1.]]}))
    elif fault == "tail":
        spec["observation"]["n_frames"] = 5
        spec["observation"]["observing_duration"] = None
    elif fault == "offset":
        config = replace(config, absolute_raw_frame_start_index=61)
    elif fault == "all_diagnostic":
        spec["artifacts"]["background_output_policy"] = "realization"
    elif fault == "flat":
        spec["detector_response"]["enable_flat_field_correction"] = True
    elif fault == "independent":
        spec["science_profile"]["stamp_product_type"] = "independent_target_quicklook_v1"
    elif fault == "unknown":
        with pytest.raises(ValueError, match=pattern):
            DetectorDeliveryConfig.from_mapping({**read(tmp_path / "config.json"), "unknown": 1})
        return
    elif fault == "duplicate":
        config = replace(config, target_ids=("101", 101))
    elif fault == "float_id":
        config = replace(config, target_ids=(float(2**58),))
    elif fault == "negative":
        config = replace(config, target_ids=(-1,))
    elif fault == "missing":
        config = replace(config, target_ids=(303,))
    elif fault == "implicit":
        spec["catalog"]["cache_path"] = "unbound.npz"
    elif fault == "unbound":
        catalog = read(config.catalog_path)
        catalog["metadata"]["frozen_gaia_scene"] = {}
        config.catalog_path.write_text(json.dumps(catalog))
    elif fault == "injection":
        spec["catalog"]["inject_transits"] = True
    elif fault == "unrecognized":
        spec["unmodeled_config"]["future"] = "unrecognized"
    config.spec_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=pattern):
        run_detector_delivery(config)
    assert not config.directory.exists()


@pytest.mark.parametrize("gap", ["within", "between", "readout", "accumulated", "last"])
def test_reject_gaps_before_publishing_any_detector_data(tmp_path, gap):
    config = make_inputs(tmp_path, scopes=1)
    spec = read(config.spec_path)
    obs = spec["observation"]
    obs["observing_duration"] = None
    if gap == "readout":
        spec["detector"]["detector_type"] = "CCD"
        obs["readout_duration"]["value"] = 1.
    elif gap == "within":
        # Even a single output interval cannot represent an internal gap.
        obs.update(n_raw_frames_per_coadd=6, frame_start_s=[101., 111., 124., 134., 144., 154.])
        config = replace(config, max_raw_frames_per_shard=6)
    elif gap == "between":
        obs["frame_start_s"] = [101., 111., 121., 146., 156., 166.]
    elif gap == "last":
        obs["frame_start_s"] = [101., 111., 121., 131., 141. + 6e-9, 151. + 12e-9]
    else:
        obs["frame_start_s"] = [101. + i * (10. + 5e-9) for i in range(6)]
    config.spec_path.write_text(json.dumps(spec))
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="contiguous"):
            run_detector_delivery(config, dry_run=dry_run)
    assert not config.directory.exists()


def test_explicit_cmos_grid_keeps_time_independent_of_absolute_raw_identity(tmp_path):
    config = make_inputs(tmp_path, scopes=1)
    spec = read(config.spec_path)
    obs = spec["observation"]
    obs["observing_duration"] = None
    obs["exposure_duration"]["value"] = 9.
    obs["readout_duration"]["value"] = 1.
    obs["frame_start_s"] = [101., 111., 121., 131., 141., 151.]
    config.spec_path.write_text(json.dumps(spec))
    assert run_detector_delivery(config)["status"] == "completed"
    series = reduce_stamp_delivery_series_v1([group(config, index=i) / "target-101.h5" for i in (1, 0)])
    np.testing.assert_array_equal(series.raw_frame_start_index, [60, 63])
    np.testing.assert_array_equal(series.time_seconds, [101., 131.])
    np.testing.assert_array_equal(series.exposure_seconds, [30., 30.])


@pytest.mark.parametrize("change", ["spec", "signal", "catalog", "target_order", "psf"])
def test_stale_inputs_never_reuse_or_mix_with_partial_output(tmp_path, change):
    config = make_inputs(tmp_path, scopes=1)
    run_detector_delivery(config, shard_indices=[0])
    parent = parent_path(group(config))
    if change == "spec":
        data = read(config.spec_path)
        data["rng"]["run_seed"] += 1
        config.spec_path.write_text(json.dumps(data))
    elif change == "signal":
        data = read(config.variability_path)
        data["relative_flux"][0][5] = .75
        config.variability_path.write_text(json.dumps(data))
    elif change == "catalog":
        data = read(config.catalog_path)
        data["data"]["et_mag"][1] += 1.
        config.catalog_path.write_text(json.dumps(data))
    elif change == "target_order":
        config = replace(config, target_ids=config.target_ids[::-1])
    else:
        psf, = config.data_root.rglob("sim_psf_images.pkl")
        with psf.open("ab") as fp:
            fp.write(b"changed")
    with pytest.raises(ValueError, match="identity or content mismatch"):
        run_detector_delivery(config, shard_indices=[1])
    assert parent_path(group(config)) == parent
    assert not group(config, index=1).exists()


def test_large_integral_ids_keep_distinct_exact_identity(tmp_path):
    config = make_inputs(tmp_path, scopes=1)
    ids = [2**61 + 1, 2**61 + 2]
    assert float(ids[0]) == float(ids[1])
    catalog = read(config.catalog_path)
    catalog["data"]["source_id"] = ids
    config.catalog_path.write_text(json.dumps(catalog))
    signal = read(config.variability_path)
    signal["source_ids"] = [str(ids[0])]
    config.variability_path.write_text(json.dumps(signal))
    config = replace(config, target_ids=tuple(ids))
    run_detector_delivery(config)
    for key in ids:
        b = read_stamp_delivery_bundle(group(config) / f"target-{key}.h5")
        assert b.manifest["target_source_id"] == str(key)
        assert all(x["source_id"] == str(key) for x in b.manifest["time_shard"]["raw_capture"])
    with np.load(group(config) / "components.npz") as arrays:
        np.testing.assert_array_equal(arrays["source_ids"], ids)


@pytest.mark.parametrize("change", ["pin", "scope", "weights", "timeline", "window", "renderer"])
def test_upstream_parent_must_match_the_requested_work(tmp_path, change):
    from et_mainsim.detector_delivery import _prepare
    from et_mainsim._detector_products import _histories, check_parent

    config = make_inputs(tmp_path)
    run_detector_delivery(config, scope_ids=[0], shard_indices=[0])
    directory = group(config)
    parent = read(parent_path(directory) / "manifest.json")
    pin = parent["manifest_sha256"]
    run = _prepare(config, verify_only=True)
    check_parent(run, 0, 0, parent, pin)
    if change == "pin":
        pin = "a" * 64
    elif change == "scope":
        parent["context"]["physical_observation_identity"]["scope"]["scope_id"] = 1
    elif change == "weights":
        parent["raws"][1]["source_truth"]["variable_sources"]["source_effective_photon_count_electron"][0] *= 2.
        with pytest.raises(ValueError, match="weight"):
            _histories(parent)
        return
    elif change == "timeline":
        parent["raws"][1]["source_truth"]["variable_sources"]["source_relative_flux_factor"][0] = 1.
    elif change == "window":
        parent["targets"][0]["window"]["target_x_detector_pix"] += 1.
    elif change == "renderer":
        parent["renderer_options"]["enable_stellar_photon_noise"] = False
    with pytest.raises(ValueError, match="parent"):
        check_parent(run, 0, 0, parent, pin)


def test_reject_wrong_indices_and_incomplete_grid(tmp_path):
    config = make_inputs(tmp_path)
    for kwargs in (dict(shard_indices=[2]), dict(scope_ids=[0, 0]), dict(worker_rank=True),
                   dict(scope_ids=[0], verify_only=True), dict(dry_run=True, shard_indices=[0])):
        with pytest.raises(ValueError):
            run_detector_delivery(config, **kwargs)
    assert not config.directory.exists()
    run_detector_delivery(config)
    extra = group(config, 7)
    extra.mkdir(parents=True)
    (extra / "complete.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected scope"):
        run_detector_delivery(config, verify_only=True)


def test_index_requires_exact_scope_grid_and_asset_set(tmp_path):
    from types import SimpleNamespace
    from et_mainsim.detector_delivery import INDEX_SCHEMA, _parent_index

    scene = {"scene_sha256": "b" * 64}
    catalog = SimpleNamespace(metadata={"frozen_gaia_scene": scene})
    assets = {"file": {"sha256": "a" * 64}}
    scopes = SimpleNamespace(scope_ids=(0, 1))
    rows = [dict(scope_id=i, coadd_index=0, directory=f"scope-{i}", manifest_sha256=str(i) * 64)
            for i in range(2)]
    index = {"schema_id": INDEX_SCHEMA, **scene, "asset_sha256": ["a" * 64], "parents": rows}
    path = tmp_path / "index.json"
    path.write_text(json.dumps(index))
    assert _parent_index(path, catalog, assets, scopes, 1)[1, 0] == (tmp_path / "scope-1", "1" * 64)
    for fields in ({"asset_sha256": []}, {"scene_sha256": "c" * 64},
                   {"parents": rows[:1]}, {"parents": rows + rows}):
        path.write_text(json.dumps({**index, **fields}))
        with pytest.raises(ValueError):
            _parent_index(path, catalog, assets, scopes, 1)
