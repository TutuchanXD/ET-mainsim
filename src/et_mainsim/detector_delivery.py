"""Run complete final-DN groups and deliver co-pointed, shared-exposure stamps.

Schedule whole (scope, coadd) pairs. Each independent process builds services
on the full observing grid so time sharding never re-anchors motion or signals.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
from importlib.metadata import version
import os
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from ._detector_products import check_parent, deliver_group, reduce_scopes
from ._group_io import _digest, _int, _json, _lock, _no_symlinks
from .equivalent_coadd import _numeric_policy
from .inputs import runtime_identity
from .reference_photometry import _formal_time_intervals_are_contiguous
from .shared_exposure import _publish_canonical_no_replace
from .time_shards import ContinuousTimeShardPlan, plan_continuous_time_shards

if TYPE_CHECKING:
    from photsim7.catalogs import PreparedStarCatalog
    from photsim7.pipelines import SimulationContext
    from photsim7.scope_contract import ScopeExecutionContract
    from photsim7.source_variability import SourceVariability


CONFIG_SCHEMA = "et_mainsim.detector_delivery_config.v1"
RUN_SCHEMA = "et_mainsim.detector_delivery_run.v1"
INDEX_SCHEMA = "et_mainsim.detector_parent_index.v1"


def _source_id(value):
    # Gaia identifiers cannot round-trip through double precision.
    if isinstance(value, str) and value.isascii() and value.isdecimal() and str(int(value)) == value:
        value = int(value)
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("source IDs require nonnegative int64 or canonical decimal strings")
    return value


def _path(value, base):
    if not isinstance(value, (Path, str)) or not str(value).strip():
        raise ValueError("expected a nonempty path")
    return Path(os.path.abspath(base / Path(value).expanduser()))


@dataclass(frozen=True)
class DetectorDeliveryConfig:
    """Immutable scientific inputs. Shard size and worker selectors are scheduling only."""

    spec_path: Path
    catalog_path: Path
    data_root: Path
    output_root: Path
    run_id: str
    target_ids: tuple[int, ...]
    max_raw_frames_per_shard: int
    absolute_raw_frame_start_index: int = 0
    variability_path: Path | None = None
    parent_index_path: Path | None = None
    cpu_threads: int = 1

    @classmethod
    def from_mapping(cls, payload, *, base=None):
        args = dict(payload)
        if args.pop("schema_id", None) != CONFIG_SCHEMA:
            raise ValueError(f"expected {CONFIG_SCHEMA}")
        unknown = set(args) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown detector configuration fields {sorted(unknown)}")
        base = Path.cwd() if base is None else Path(base)
        for field in ("spec_path", "catalog_path", "data_root", "output_root"):
            args[field] = _path(args.get(field), base)
        for field in ("variability_path", "parent_index_path"):
            if args.get(field) is not None:
                args[field] = _path(args[field], base)
        ids = args.get("target_ids")
        if not isinstance(ids, (list, tuple)) or not ids:
            raise ValueError("target_ids must be a nonempty ordered list")
        args["target_ids"] = tuple(map(_source_id, ids))
        if len(set(args["target_ids"])) != len(ids):
            raise ValueError("duplicate target IDs")
        config = cls(**args)
        name = config.run_id
        if (not isinstance(name, str) or not name.strip() or name in {".", "..", ".run_locks"}
                or Path(name).name != name or "\\" in name):
            raise ValueError("run_id must be one unreserved path component")
        _int(config.absolute_raw_frame_start_index, "absolute_raw_frame_start_index")
        _int(config.max_raw_frames_per_shard, "max_raw_frames_per_shard", 1)
        _int(config.cpu_threads, "cpu_threads", 1)
        return config

    @classmethod
    def from_file(cls, path):
        path = Path(path).resolve()
        return cls.from_mapping(_json(path), base=path.parent)

    @property
    def directory(self):
        return self.output_root / self.run_id


@dataclass(frozen=True)
class _Run:
    config: DetectorDeliveryConfig
    context: SimulationContext
    catalog: PreparedStarCatalog
    variability: SourceVariability | None
    scopes: ScopeExecutionContract
    shards: ContinuousTimeShardPlan
    windows: dict
    parents: dict
    plan: dict

    @cached_property
    def services(self):
        # Reopening a published parent must never instantiate a renderer.
        from photsim7.pipelines import build_multiscope_full_frame_services
        return build_multiscope_full_frame_services(self.context, prepared_catalog=self.catalog)

    @property
    def identity(self):
        return self.plan["identity_sha256"]

    @property
    def factor(self):
        return self.context.spec.observation.n_raw_frames_per_coadd

    @property
    def groups(self):
        return range(self.context.spec.observation.resolved_n_frames // self.factor)

    def directory(self, scope, index):
        return self.config.directory / f"scope-{scope}" / f"group-{index:08d}"


def _validate_spec(spec):
    from astropy import units as u
    from photsim7.instrument import detector_response_effect_consumption

    profile = spec.science_profile
    if (profile.coadd_mode != "final_dn" or profile.profile_id != "unclaimed"
            or profile.composition_id != "unclaimed" or profile.stamp_product_type is not None
            or profile.stage_order_profile not in {None, "absolute_detector_raw_v1"}):
        raise ValueError("explicit unclaimed final_dn and no stamp_product_type are required")
    if spec.artifacts.background_output_policy not in {"expectation", "all"}:
        raise ValueError("ET photometry requires background_output_policy=expectation or all")
    if spec.sky.subtract_nonstellar_mean or spec.catalog.inject_transits or spec.unmodeled_config:
        raise ValueError("retain the background DC, use an explicit variability grid and remove unmodeled fields")
    if spec.catalog.source_type != "prepared" or spec.catalog.source_path or spec.catalog.cache_path:
        raise ValueError("use a prepared catalog and no implicit catalog source or cache")
    response = detector_response_effect_consumption(spec.detector_response)
    unused = [k for k, row in response.items() if row["status"] == "not_consumed"]
    if unused:
        raise ValueError(f"unconsumed detector effects {unused}")
    readout = spec.readout
    if (not readout.enable_adc_digitization or not readout.adc_round_values
            or not 0 <= readout.adc_min_value < (1 << readout.adc_bit_depth) - 1):
        raise ValueError("final_dn requires a valid nonnegative, rounded ADC")
    obs = spec.observation
    obs.validate_raw_timing(spec.detector.detector_type)
    if obs.integration_for(spec.detector.detector_type).to_value(u.s) != 10.:
        raise ValueError("final_dn requires 10 s integrations")
    if (not 2 <= obs.n_raw_frames_per_coadd <= np.iinfo(np.uint16).max
            or obs.resolved_n_frames % obs.n_raw_frames_per_coadd):
        raise ValueError("ET delivery requires complete groups of 2 to 65535 raws")
    # A v2 sample stores a start and the sum of integration times. Any gap
    # inside it would silently move photons, even for a single-group series.
    if obs.sampling_interval.to_value(u.s) != 10.:
        raise ValueError("ET requires contiguous raw integrations without readout gaps")
    if obs.frame_start_s is not None:
        # Include the last stop so accumulated offsets are also caught in
        # a single coadd and in the final group of a longer series.
        edges = np.append(obs.frame_start_s, obs.frame_start_s[-1] + 10.)
        for stride in (1, obs.n_raw_frames_per_coadd):
            times = edges[::stride]
            exposures = np.broadcast_to(10. * stride, times.shape)
            if times[-1] <= times[-2] or not _formal_time_intervals_are_contiguous(times, exposures):
                raise ValueError("ET requires contiguous raw and coadd intervals")


def _catalog(path, spec):
    from photsim7.catalogs import PreparedStarCatalog, read_gaia_scene

    if path.is_dir():
        catalog = read_gaia_scene(path, verify_inputs=True)
        scene = catalog.metadata["frozen_gaia_scene"]
        query = catalog.metadata["frozen_gaia_inputs"]["query"]
        registry = Path(_json(path / "manifest.json")["registry_data_dir"])
        if (Path(spec.catalog.registry_data_dir).resolve() != registry.resolve()
                or scene["detector_id"] != spec.detector.detector_id
                or scene["detector_shape_yx"] != list(spec.detector.shape)
                or scene["catalog_limit_gaia_g_mag"] != spec.catalog.background_stars_max_mag
                or scene["epoch_jyear"] != spec.catalog.target_epoch_jyear
                or query["target_ra_deg"] != spec.catalog.target_ra_deg
                or query["target_dec_deg"] != spec.catalog.target_dec_deg):
            raise ValueError("frozen Gaia scene and registry, detector, pointing, epoch or magnitude limit disagree")
        return catalog
    data = _json(path)
    if (set(data) != {"data", "metadata", "raw_source_arrays"}
            or {"frozen_gaia_scene", "frozen_gaia_inputs"} & data["metadata"].keys()):
        raise ValueError("expected prepared catalog JSON or a verified frozen Gaia directory")
    return PreparedStarCatalog(star_data=data["data"], metadata=data["metadata"],
                               raw_source_arrays=data["raw_source_arrays"])


def _windows_and_signal(config, catalog, spec):
    from photsim7.source_variability import SourceVariability
    from photsim7.stamp_products import StampWindow

    data = catalog.star_data
    ids = np.asarray(data["source_id"])
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or int(ids.max()) >= 2**63 or len(np.unique(ids)) != len(ids)):
        raise ValueError("catalog requires unique nonnegative int64 source IDs")
    variability = None
    required = set(config.target_ids)
    if config.variability_path:
        table = _json(config.variability_path)
        if set(table) != {"source_ids", "relative_flux"} or not isinstance(table["source_ids"], list):
            raise ValueError("variability must specify source_ids and relative_flux")
        variable_ids = list(map(_source_id, table["source_ids"]))
        variability = SourceVariability(variable_ids, table["relative_flux"])
        if variability.n_raw_frames != spec.observation.resolved_n_frames:
            raise ValueError("variability must cover the entire observation raw grid")
        for key, factors in zip(variable_ids, variability.relative_flux, strict=True):
            if key in required and np.any(factors.reshape(-1, spec.observation.n_raw_frames_per_coadd).sum(1) == 0):
                raise ValueError("ET cannot represent a zero capture denominator for an entire group")
        required.update(variable_ids)
    indices = np.flatnonzero(np.isin(ids, list(required)))
    lookup = {int(ids[i]): i for i in indices}
    if required != lookup.keys():
        raise ValueError("target or variable source absent from catalog")
    windows = {}
    for key in config.target_ids:
        i = lookup[key]
        window = StampWindow.centered_on(
            target_x_detector_pix=data["frame_xpix"][i], target_y_detector_pix=data["frame_ypix"][i],
            shape=27, detector_shape=spec.detector.shape,
        )
        if min(window.clipped_shape) <= 0:
            raise ValueError("target window outside the detector")
        windows[key] = window.to_schema()
    return windows, variability


def _files(config):
    from photsim7.input_identity import content_identity

    return {key: content_identity(path) for key in
            ("spec_path", "catalog_path", "variability_path", "parent_index_path")
            if (path := getattr(config, key)) is not None}


def _parent_index(path, catalog, assets, scopes, group_count):
    """Allow read-only reuse only with a complete pinned grid of frozen Gaia parents."""
    if path is None:
        return {}
    index = _json(path)
    scene = catalog.metadata.get("frozen_gaia_scene")
    if (not scene or set(index) != {"schema_id", "scene_sha256", "asset_sha256", "parents"}
            or index["schema_id"] != INDEX_SCHEMA or index["scene_sha256"] != scene["scene_sha256"]
            or sorted(index["asset_sha256"]) != sorted({v["sha256"] for v in assets.values()})):
        raise ValueError("parent index must pin the frozen Gaia scene and all distinct assets")
    parents = {}
    for row in index["parents"]:
        if set(row) != {"scope_id", "coadd_index", "directory", "manifest_sha256"}:
            raise ValueError("invalid parent index fields")
        key = _int(row["scope_id"], "scope_id"), _int(row["coadd_index"], "coadd_index")
        digest = row["manifest_sha256"]
        if (key in parents or not isinstance(digest, str) or len(digest) != 64
                or set(digest) - set("0123456789abcdef")):
            raise ValueError("duplicate parent or invalid manifest digest")
        parents[key] = (_path(row["directory"], path.parent), digest)
    if set(parents) != {(s, i) for s in scopes.scope_ids for i in range(group_count)}:
        raise ValueError("parent index must cover the complete scope and coadd grid")
    return parents


def _runtime(config, spec, verify_only):
    if config.parent_index_path:
        identity = runtime_identity(spec, catalog_only=True)
    elif verify_only:
        # A reader needs no GPU. Check the current code and analysis environment,
        # then retain the producer's original renderer identity in the bound plan.
        plan = config.directory / "plan.json"
        _no_symlinks(plan)
        identity = runtime_identity(spec, catalog_only=True)
        identity["rendering"] = _json(plan)["identity"]["runtime"]["rendering"]
    else:
        identity = runtime_identity(spec)
    identity["packages"]["h5py"] = version("h5py")
    return identity


def _prepare(config, *, verify_only):
    from photsim7.data_registry import DataRegistry
    from photsim7.input_identity import simulation_asset_identity
    from photsim7.pipelines import build_simulation_context
    from photsim7.scope_contract import ScopeExecutionContract
    from photsim7.specs import SimulationSpec

    files = _files(config)
    spec = SimulationSpec.from_json_dict(_json(config.spec_path))
    _validate_spec(spec)
    registry = DataRegistry(config.data_root)
    origin = config.absolute_raw_frame_start_index
    context = build_simulation_context(spec, data_registry=registry, absolute_raw_frame_start_index=origin)
    obs = spec.observation
    factor = obs.n_raw_frames_per_coadd
    group_count = obs.resolved_n_frames // factor
    shards = plan_continuous_time_shards(
        raw_start_index=origin, raw_stop_index=origin + obs.resolved_n_frames,
        coadd_sizes=[factor], raw_exposure_seconds=10.,
        max_raw_frames_per_shard=config.max_raw_frames_per_shard,
    )
    scopes = ScopeExecutionContract.from_instrument(spec.instrument, detector_id=spec.detector.detector_id)
    if any(s.layout_mode != "coincident" for s in scopes.identities):
        raise ValueError("shared delivery currently supports coincident scopes only")
    catalog = _catalog(config.catalog_path, spec)
    windows, variability = _windows_and_signal(config, catalog, spec)
    assets = simulation_asset_identity(spec, registry)
    parents = _parent_index(config.parent_index_path, catalog, assets, scopes, group_count)
    if files != _files(config):
        raise ValueError("input changed during detector preparation")
    identity = {
        "effective_spec": context.effective_spec.to_json_dict(), "files": files, "assets": assets,
        "absolute_raw_frame_start_index": origin, "group_count": group_count,
        "scope_ids": list(scopes.scope_ids), "target_ids": list(map(str, config.target_ids)),
        "scene": catalog.metadata.get("frozen_gaia_scene"),
        "source_variability": None if variability is None else variability.to_metadata(),
        "parent_origin": "indexed" if parents else "rendered", "cpu_threads": config.cpu_threads,
        "runtime": _runtime(config, spec, verify_only),
    }
    plan = {
        "schema_id": RUN_SCHEMA, "identity": identity, "identity_sha256": _digest(identity),
        "science_conformance_claim": False, "scene_policy": "shared_exposure",
    }
    return _Run(config, context, catalog, variability, scopes, shards, windows, parents, plan)


def _check_inputs(run):
    from photsim7.input_identity import simulation_asset_identity

    identity = run.plan["identity"]
    if (_files(run.config) != identity["files"]
            or simulation_asset_identity(run.context.spec, run.context.data_registry) != identity["assets"]):
        raise ValueError("detector inputs changed during execution")


def _publish(path, payload, *, verify):
    _no_symlinks(path)
    if verify and not path.is_file():
        raise ValueError(f"incomplete delivery, missing {path}")
    if path.is_file():
        if _digest(_json(path)) != _digest(payload):
            raise ValueError(f"detector identity or content mismatch at {path}")
        return
    _publish_canonical_no_replace(path, payload, validate=dict)


def _parent(run, scope, index, *, verify, worker_rank):
    from photsim7.pipelines import read_detector_coadd, run_full_frame_coadd

    directory = run.directory(scope, index)
    marker = directory / "parent.json"
    _no_symlinks(marker)
    indexed = run.parents.get((scope, index))
    if indexed:
        path, pin = indexed
        name = str(path)
    elif marker.exists():
        record = _json(marker)
        name, pin = record["directory"], record["manifest_sha256"]
        if (not isinstance(name, str) or Path(name).name != name or not name.startswith("attempt-")):
            raise ValueError("invalid detector parent directory")
        path = directory / name
    else:
        if (verify or (directory / "components.npz").exists() or any(directory.glob("*.h5"))):
            raise ValueError("missing committed parent for existing delivery")
        name = f"attempt-{uuid4().hex}"
        path = directory / name
        product = run_full_frame_coadd(
            run.services.service_for(scope), coadd_index=index, source_variability=run.variability,
            output_dir=path, capture_target_ids=run.config.target_ids, save_raw=True,
            include_stellar_expectations=True, worker_rank=worker_rank,
        )
        pin = product.manifest["manifest_sha256"]
        del product
        _check_inputs(run)
    _no_symlinks(path)
    for item in path.iterdir():
        if item.is_symlink():
            raise ValueError(f"symlink inside detector parent {path}")
    parent = read_detector_coadd(path)
    check_parent(run, scope, index, parent.manifest, pin)
    _publish(marker, {
        "identity_sha256": run.identity, "scope_id": scope, "coadd_index": index,
        "directory": name, "manifest_sha256": pin,
    }, verify=verify)
    return parent


def _group(run, scope, index, *, verify, worker_rank=None):
    directory = run.directory(scope, index)
    marker = directory / "complete.json"
    _no_symlinks(marker)
    # A completed group can only be reopened. An interrupted one resumes at
    # the published parent or the first missing target after checking each file.
    verify = verify or marker.exists()
    parent = _parent(run, scope, index, verify=verify, worker_rank=worker_rank)
    report = deliver_group(run, scope, index, directory, parent, verify=verify)
    if not verify:
        _check_inputs(run)
    _publish(marker, report, verify=verify)
    return report


def _selected(values, allowed, name):
    if values is None:
        return tuple(allowed)
    selected = tuple(_int(i, name) for i in values)
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= set(allowed):
        raise ValueError(f"invalid or duplicate {name}")
    return selected


def _finish(run, checked, *, verify):
    directory = run.config.directory
    final = directory / "complete.json"
    _no_symlinks(final)
    keys = [(s, i) for i in run.groups for s in run.scopes.scope_ids]
    expected = {run.directory(*k) / "complete.json" for k in keys}
    present = set(directory.glob("scope-*/group-*/complete.json"))
    if present - expected:
        raise ValueError("unexpected scope or time group in detector delivery")
    status = {"run_dir": str(directory), "identity_sha256": run.identity,
              "completed_groups": len(present), "expected_groups": len(keys)}
    if len(present) != len(keys):
        if verify or final.exists():
            raise ValueError("incomplete detector scope and time grid")
        return {**status, "status": "partial"}
    for key in keys:
        if key not in checked:
            checked[key] = _group(run, *key, verify=True)
    seeds = [seed for report in checked.values() for seed in report["readout_seeds"]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("repeated detector readout seed across scopes or groups")
    summary = {
        "schema_id": "et_mainsim.detector_series.v1", "identity_sha256": run.identity,
        "science_conformance_claim": False, "scope_ids": list(run.scopes.scope_ids),
        "groups": [reduce_scopes(run, [checked[s, i] for s in run.scopes.scope_ids]) for i in run.groups],
    }
    _check_inputs(run)
    _publish(final, summary, verify=verify)
    return {**status, "status": "completed", "series_sha256": _digest(summary)}


def run_detector_delivery(config: DetectorDeliveryConfig, *, shard_indices=None, scope_ids=None,
                          worker_rank=None, dry_run=False, verify_only=False):
    """Validate a plan, execute scheduled pairs, or recheck all published artifacts read-only."""
    config = DetectorDeliveryConfig.from_mapping({"schema_id": CONFIG_SCHEMA, **asdict(config)})
    if dry_run and verify_only:
        raise ValueError("select one inspection mode")
    if (dry_run or verify_only) and any(x is not None for x in (shard_indices, scope_ids, worker_rank)):
        raise ValueError("inspection covers the entire run without worker selectors")
    if worker_rank is not None:
        _int(worker_rank, "worker_rank")
    directory = config.directory
    _no_symlinks(directory)
    if directory.is_relative_to(config.catalog_path.resolve()):
        raise ValueError("output cannot be inside the input catalog")
    with _numeric_policy(config.cpu_threads):
        run = _prepare(config, verify_only=verify_only)
        if dry_run:
            return {**run.plan, "time_shards": run.shards.to_manifest_dict(), "run_dir": str(directory)}
        scopes = _selected(scope_ids, run.scopes.scope_ids, "scope_id")
        shards = _selected(shard_indices, range(len(run.shards.shards)), "shard_index")
        plan = directory / "plan.json"
        if verify_only:
            _publish(plan, run.plan, verify=True)
            return _finish(run, {}, verify=True)
        locks = config.output_root / ".run_locks" / config.run_id
        with _lock(locks / "plan.lock", wait=True):
            if not plan.exists() and directory.exists() and any(directory.iterdir()):
                raise ValueError("cannot initialize a nonempty unbound detector directory")
            _publish(plan, run.plan, verify=False)
        checked = {}
        for scope in scopes:
            for shard in shards:
                for window in run.shards.shards[shard].iter_coadd_windows(run.factor):
                    index = (window.raw_start_index - config.absolute_raw_frame_start_index) // run.factor
                    with _lock(locks / f"scope-{scope}-group-{index}.lock"):
                        checked[scope, index] = _group(
                            run, scope, index, verify=(directory / "complete.json").exists(),
                            worker_rank=worker_rank,
                        )
        with _lock(locks / "series.lock", wait=True):
            _publish(plan, run.plan, verify=True)
            return _finish(run, checked, verify=False)
