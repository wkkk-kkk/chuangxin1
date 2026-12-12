"""Run the independent crop-row prior module on a local PLY."""
import argparse
import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from plant_row_prior import (
    coarse_cloud, fit_rows, query_prior, terrain_features, world_coordinates,
)

ROOT = Path(__file__).resolve().parent
CHUNK = 200_000


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def add_vector_geometry(model, terrain):
    tree = cKDTree(terrain[:, :2])
    for row in model["rows"]:
        row["vector_fragments"] = []
        fragment = []
        for node in row["nodes"]:
            if not node["status"]:
                if fragment:
                    row["vector_fragments"].append(fragment)
                    fragment = []
                continue
            coordinates = world_coordinates(
                [node["u"]] * 3, [node["center_v"], node["left_v"], node["right_v"]],
                model["origin"], model["angle_deg"])
            distances, indices = tree.query(coordinates, k=3)
            # Same distance-weighted terrain convention as the 3DFin feature.
            z = np.average(terrain[indices, 2], weights=np.maximum(distances, 1e-12), axis=1)
            node["center_xyz"] = [*coordinates[0].tolist(), float(z[0])]
            node["left_xyz"] = [*coordinates[1].tolist(), float(z[1])]
            node["right_xyz"] = [*coordinates[2].tolist(), float(z[2])]
            fragment.append(node["segment_index"])
        if fragment:
            row["vector_fragments"].append(fragment)
    model["coordinate_system"] = "input XYZ in metres; local frame; no geographic CRS assigned"
    model["vector_z"] = "terrain height; row canopy height is not encoded in line Z"
    model["band_interpolation"] = "piecewise constant per segment; vector fragments do not bridge unknown nodes"
    model["status_codes"] = {"0": "outside accepted bands", "1": "observed row segment",
                             "2": "inferred short gap", "3": "unknown interval"}
    model["score_meaning"] = "uncalibrated geometric support; not semantic probability"
    return model


def export_nodes(folder, model):
    fields = ["row_id", "segment_index", "status", "score", "u", "width_m",
              "center_x", "center_y", "center_z", "left_x", "left_y", "left_z",
              "right_x", "right_y", "right_z"]
    records = []
    with (folder / "植株行边界节点.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in model["rows"]:
            for node in row["nodes"]:
                if not node["status"]:
                    continue
                record = dict(row_id=row["row_id"], segment_index=node["segment_index"],
                              status=node["status"], score=node["score"], u=node["u"],
                              width_m=node["right_v"] - node["left_v"])
                for side in ["center", "left", "right"]:
                    record.update(zip([side + "_" + axis for axis in "xyz"], node[side + "_xyz"]))
                writer.writerow(record)
                for kind, side in enumerate(["center", "left", "right"]):
                    records.append((*node[side + "_xyz"], row["row_id"], kind, node["status"]))
    array = np.array(records, dtype=[("x", "f8"), ("y", "f8"), ("z", "f8"),
                     ("row_id", "i4"), ("node_kind", "u1"), ("row_status", "u1")])
    PlyData([PlyElement.describe(array, "vertex")], text=False, byte_order="<").write(str(folder / "植株行矢量节点.ply"))


def export_grid(folder, xyz, model, cfg):
    origin = xyz[:, :2].min(axis=0)
    step = cfg["score_grid_m"]
    shape = np.floor((xyz[:, :2].max(axis=0) - origin) / step).astype(int) + 1
    gx, gy = np.meshgrid(origin[0] + (np.arange(shape[0]) + 0.5) * step,
                         origin[1] + (np.arange(shape[1]) + 0.5) * step)
    ids, scores, states = query_prior(np.column_stack((gx.ravel(), gy.ravel())), model)
    observed = np.zeros((shape[1], shape[0]), dtype=np.uint8)
    indices = np.floor((xyz[:, :2] - origin) / step).astype(int)
    observed[indices[:, 1], indices[:, 0]] = 1
    np.savez_compressed(folder / "植株行提示栅格.npz", origin_xy=origin, resolution_m=step,
                        row_id=ids.reshape(observed.shape), row_prior=scores.reshape(observed.shape),
                        row_status=states.reshape(observed.shape), observed=observed)
    return dict(shape_yx=list(observed.shape), origin_xy=origin.tolist(), resolution_m=step,
                convention="array[y,x]; query at cell center; observed=0 means no source voxel in that cell")


def export_cloud(source, folder, model, terrain, cfg):
    vertex = PlyData.read(source, mmap="r")["vertex"].data
    new_fields = [("row_id", "<i4"), ("row_prior", "<f4"), ("row_status", "u1"),
                  ("height_above_ground", "<f4")]
    if any(key in vertex.dtype.names for key, _ in new_fields):
        raise ValueError("Input already contains one of the output fields")
    with source.open("rb") as stream:
        header = []
        while True:
            line = stream.readline()
            if line.strip() == b"end_header":
                break
            if not line:
                raise ValueError("Invalid PLY header")
            header.append(line)
    header.extend([b"property int row_id\n", b"property float row_prior\n",
                   b"property uchar row_status\n", b"property float height_above_ground\n",
                   b"end_header\n"])
    target = folder / "植株行提示点云.ply"
    dtype = np.dtype(vertex.dtype.descr + new_fields)
    tree = cKDTree(terrain[:, :2])
    label_field = cfg["evaluation"]["field"]
    totals, covered, unknown = {}, {}, {}
    row_counts = np.zeros(len(model["rows"]) + 1, dtype=np.int64)
    with target.open("wb") as output:
        output.write(b"".join(header))
        for start in range(0, len(vertex), CHUNK):
            block = vertex[start:start + CHUNK]
            xy = np.column_stack((block["x"], block["y"]))
            ids, scores, states = query_prior(xy, model)
            distances, indices = tree.query(xy, k=3, workers=4)
            height = block["z"] - np.average(terrain[indices, 2], weights=np.maximum(distances, 1e-12), axis=1)
            array = np.empty(len(block), dtype=dtype)
            for key in vertex.dtype.names:
                array[key] = block[key]
            array["row_id"], array["row_prior"], array["row_status"] = ids, scores, states
            array["height_above_ground"] = height
            array.tofile(output)
            row_counts += np.bincount(np.maximum(ids, 0), minlength=len(row_counts))
            # Evaluation is separate from the geometry detector and runs after querying.
            if label_field in vertex.dtype.names:
                labels = block[label_field]
                for value in np.unique(labels):
                    key = str(float(value))
                    selected = labels == value
                    totals[key] = totals.get(key, 0) + int(selected.sum())
                    covered[key] = covered.get(key, 0) + int((selected & (ids > 0)).sum())
                    unknown[key] = unknown.get(key, 0) + int((selected & (states == 3)).sum())
            if start % 2_000_000 == 0:
                print(f"Exported {min(start + CHUNK, len(vertex)):,}/{len(vertex):,} source points", flush=True)
    # Verify all original field bytes and re-query every written label.
    saved = PlyData.read(target, mmap="r")["vertex"].data
    if len(saved) != len(vertex):
        raise ValueError("Output point count mismatch")
    for start in range(0, len(vertex), CHUNK):
        original = vertex[start:start + CHUNK]
        actual = saved[start:start + CHUNK]
        for key in vertex.dtype.names:
            if actual[key].tobytes() != original[key].tobytes():
                raise ValueError(f"Original field changed: {key}")
        expected = query_prior(np.column_stack((actual["x"], actual["y"])), model)
        for key, values in zip(["row_id", "row_prior", "row_status"], expected):
            if not np.array_equal(actual[key], values):
                raise ValueError(f"Prior read-back mismatch: {key}")
        if not np.isfinite(actual["height_above_ground"]).all():
            raise ValueError("Invalid exported height")
    evaluation = []
    for key in sorted(totals, key=float):
        label = str(int(float(key)))
        evaluation.append(dict(label=label, name=cfg["evaluation"]["label_names"].get(label, "unknown"),
                               total=totals[key], inside_row_band=covered[key],
                               fraction=covered[key] / totals[key], unresolved=unknown[key]))
    with (folder / "人工标签覆盖统计.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["label", "name", "total", "inside_row_band", "fraction", "unresolved"])
        writer.writeheader()
        writer.writerows(evaluation)
    return dict(points=len(vertex), points_per_row=row_counts.tolist(), coverage_by_semantic_label=evaluation,
                original_fields_readback_verified=True, every_point_prior_requeried=True)


def plot_overview(folder, xyz, heights, model):
    font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    fig, axes = plt.subplots(1, 2, figsize=(15, 8), layout="constrained")
    low = (heights >= 0.2) & (heights <= 1.2)
    axes[0].scatter(xyz[low, 0], xyz[low, 1], s=0.3, c="#c8cfca", rasterized=True)
    ids, scores, states = query_prior(xyz[:, :2], model)
    colors = plt.get_cmap("tab10")
    axes[1].scatter(xyz[ids == 0, 0], xyz[ids == 0, 1], s=0.12, c="#dddddd", rasterized=True)
    axes[1].scatter(xyz[ids < 0, 0], xyz[ids < 0, 1], s=0.25, c="#303030", rasterized=True)
    for row in model["rows"]:
        color = colors((row["row_id"] - 1) % 10)
        selected = ids == row["row_id"]
        axes[1].scatter(xyz[selected, 0], xyz[selected, 1], s=0.25, color=color, rasterized=True)
        valid = [node for node in row["nodes"] if node["status"]]
        for node in valid:
            u = node["u"] + np.array([-0.5, 0.5]) * model["segment_m"]
            polygon = world_coordinates(
                [u[0], u[1], u[1], u[0]], [node["left_v"], node["left_v"], node["right_v"], node["right_v"]],
                model["origin"], model["angle_deg"])
            axes[0].fill(polygon[:, 0], polygon[:, 1], color=color, alpha=0.16)
            line = world_coordinates(u, [node["center_v"]] * 2, model["origin"], model["angle_deg"])
            axes[0].plot(line[:, 0], line[:, 1], color=color, linewidth=1.5,
                         linestyle="--" if node["status"] == 2 else "-")
        if valid:
            middle = valid[len(valid) // 2]["center_xyz"]
            axes[0].text(middle[0], middle[1], str(row["row_id"]), fontsize=12,
                         bbox=dict(facecolor="white", edgecolor=color, alpha=0.9))
    axes[0].set_title("候选植株行中心与分段边界", fontproperties=font, fontsize=15)
    axes[1].set_title("全部高度的空间归属提示", fontproperties=font, fontsize=15)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
    fig.suptitle(f"检测到 {len(model['rows'])} 条候选行  主方向 {model['angle_deg']}°  实线为观测支持  虚线为短缺口推测",
                 fontproperties=font, fontsize=15)
    fig.savefig(folder / "植株行俯视检查图.png", dpi=180)
    plt.close(fig)


def validate_config(cfg):
    positive = ["voxel_m", "terrain_cloth_m", "projection_grid_m", "projection_smooth_m",
                "peak_distance_m", "segment_m", "minimum_row_length_m", "score_grid_m"]
    if any(cfg[key] <= 0 for key in positive):
        raise ValueError("Lengths and grid resolutions must be positive")
    if cfg["candidate_height_m"][0] >= cfg["candidate_height_m"][1]:
        raise ValueError("Invalid height band")
    if not 0 < cfg["direction_step_deg"] <= 10:
        raise ValueError("Invalid direction search step")
    if not 0 <= cfg["max_inferred_gap_m"]:
        raise ValueError("Invalid maximum gap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config(cfg)
    source = Path(cfg["input"]).resolve(strict=True)
    destination = (ROOT / cfg["output_dir"]).resolve()
    if ROOT.resolve() not in destination.parents:
        raise ValueError("output_dir must be inside the module directory")
    if destination.exists():
        raise FileExistsError(f"Choose a new output_dir to retain the existing run: {destination}")
    (ROOT / "_work").mkdir(exist_ok=True)
    input_hash = sha256(source)
    started = time.perf_counter()
    timestamp = datetime.now().astimezone().isoformat()
    xyz, origin, maximum, point_count = coarse_cloud(source, cfg["voxel_m"])
    print(f"Read {point_count:,} points -> {len(xyz):,} occupied voxels", flush=True)
    terrain, heights = terrain_features(xyz, cfg["terrain_cloth_m"])
    model = fit_rows(xyz, heights, cfg)
    print(f"Detected {len(model['rows'])} candidate rows at {model['angle_deg']} degrees", flush=True)
    model = add_vector_geometry(model, terrain)
    with tempfile.TemporaryDirectory(prefix="rowrun_", dir=ROOT / "_work") as temporary:
        folder = Path(temporary)
        save_json(folder / "植株行记录.json", model)
        export_nodes(folder, model)
        grid = export_grid(folder, xyz, model, cfg)
        checks = export_cloud(source, folder, model, terrain, cfg)
        plot_overview(folder, xyz, heights, model)
        np.save(folder / "地形节点.npy", terrain)
        if sha256(source) != input_hash:
            raise ValueError("Input changed during processing")
        checks.update(input=str(source), input_sha256=input_hash, source_xyz_bounds=[origin.tolist(), maximum.tolist()],
                      config=cfg, config_sha256=sha256(args.config), coarse_voxels=len(xyz),
                      angle_deg=model["angle_deg"], rows=len(model["rows"]), grid=grid,
                      began_at=timestamp, elapsed_s=round(time.perf_counter() - started, 3),
                      python=sys.version, packages={name: version(name) for name in
                        ["numpy", "scipy", "plyfile", "dendromatics", "csf-3dfin", "matplotlib"]},
                      detector_sha256=sha256(ROOT / "plant_row_prior.py"), runner_sha256=sha256(Path(__file__)),
                      role="row occupancy prior, not point semantic classification",
                      fitting_uses_semantic_labels=False)
        checks["output_sha256"] = {path.name: sha256(path) for path in folder.iterdir() if path.is_file()}
        save_json(folder / "运行记录.json", checks)
        # Commit the complete run together, preserving existing runs on failure.
        shutil.move(str(folder), str(destination))
    print(json.dumps(checks, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
