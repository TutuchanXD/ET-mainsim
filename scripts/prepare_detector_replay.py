"""Translate a frozen Photsim7 Gaia replay into two explicit ET detector requests."""

import argparse
import hashlib
import json
from pathlib import Path

from et_mainsim.detector_delivery import CONFIG_SCHEMA, INDEX_SCHEMA


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")


def prepare(root, output):
    root = root.resolve()
    run = read(root / "run.json")
    recipe = run["recipe"]
    canonical = json.dumps(recipe, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    if recipe["schema_id"] != "photsim7.gaia_replay.v1" or digest != run["recipe_sha256"]:
        raise ValueError("invalid frozen replay recipe")
    spec = recipe["spec"]
    if (spec["observation"]["n_frames"] != spec["observation"]["n_raw_frames_per_coadd"]
            or spec["artifacts"]["background_output_policy"] != "expectation"):
        raise ValueError("expected one complete expectation-backed Gaia group per scope")
    rows = []
    for scope in range(spec["instrument"]["telescope_count"]):
        directory = root / f"scope-{scope}"
        marker = read(directory / "complete.json")
        name = marker["attempt"]
        if (marker["recipe_sha256"] != digest or marker["scope_id"] != scope
                or Path(name).name != name or not name.startswith("attempt-")):
            raise ValueError("parent does not belong to this recipe and scope")
        rows.append({"scope_id": scope, "coadd_index": 0, "directory": str(directory / name),
                     "manifest_sha256": marker["manifest_sha256"]})
    output.mkdir(parents=True, exist_ok=False)
    write(output / "parents.json", {
        "schema_id": INDEX_SCHEMA, "scene_sha256": recipe["scene"]["scene_sha256"],
        "asset_sha256": sorted(set(recipe["assets_sha256"].values())), "parents": rows,
    })
    write(output / "signal.json", {
        "source_ids": [str(recipe["variability"]["target_id"])],
        "relative_flux": [recipe["variability"]["factors"]],
    })
    common = {
        "schema_id": CONFIG_SCHEMA, "catalog_path": str(root / "scene"),
        "data_root": run["data_root"], "output_root": "products",
        "target_ids": list(map(str, recipe["target_ids"])), "variability_path": "signal.json",
        "absolute_raw_frame_start_index": recipe["raw_start"],
        "max_raw_frames_per_shard": spec["observation"]["n_frames"],
    }
    write(output / "expectation.spec.json", spec)
    write(output / "indexed.json", {**common, "run_id": "indexed", "spec_path": "expectation.spec.json",
                                    "parent_index_path": "parents.json"})
    write(output / "all.spec.json", {
        **spec, "artifacts": {**spec["artifacts"], "background_output_policy": "all"},
    })
    write(output / "render.json", {**common, "run_id": "render", "spec_path": "all.spec.json"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gaia_replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.gaia_replay, args.output)
