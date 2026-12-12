"""Geometry-only crop-row priors in a local metric point-cloud frame.

The detector accepts XYZ and height above terrain. Semantic labels are never
inputs to fit_rows or query_prior. Scores are heuristic support, not probability.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths
from dendromatics import clean_cloth, generate_dtm, normalize_heights
from plyfile import PlyData


def coarse_cloud(path, voxel_m, chunk_size=250_000):
    vertex = PlyData.read(path, mmap="r")["vertex"].data
    origin = np.array([vertex[key].min() for key in "xyz"])
    maximum = np.array([vertex[key].max() for key in "xyz"])
    if not np.isfinite([origin, maximum]).all():
        raise ValueError("Invalid point-cloud bounds")
    shape = np.floor((maximum - origin) / voxel_m).astype(np.int64) + 1
    if int(np.prod(shape.astype(object))) >= np.iinfo(np.int64).max:
        raise ValueError("Voxel indexing exceeds int64")
    parts = []
    for start in range(0, len(vertex), chunk_size):
        xyz = np.column_stack([vertex[key][start:start + chunk_size] for key in "xyz"])
        if not np.isfinite(xyz).all():
            raise ValueError("Non-finite coordinates")
        index = np.floor((xyz - origin) / voxel_m).astype(np.int64)
        codes = (index[:, 0] * shape[1] + index[:, 1]) * shape[2] + index[:, 2]
        parts.append(np.unique(codes))
    codes = np.unique(np.concatenate(parts))
    index = np.column_stack((codes // (shape[1] * shape[2]),
                             (codes // shape[2]) % shape[1], codes % shape[2]))
    return origin + (index + 0.5) * voxel_m, origin, maximum, len(vertex)


def terrain_features(xyz, cloth_m):
    terrain = clean_cloth(generate_dtm(xyz, cloth_resolution=cloth_m))
    if len(terrain) < 3:
        raise ValueError("Insufficient terrain nodes")
    heights = normalize_heights(xyz, terrain)
    if not np.isfinite(heights).all():
        raise ValueError("Invalid height above terrain")
    return terrain, heights


def rotated_coordinates(xy, origin, angle_deg):
    angle = np.deg2rad(angle_deg)
    along = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-np.sin(angle), np.cos(angle)])
    relative = xy - origin
    return relative @ along, relative @ across


def world_coordinates(along, across, origin, angle_deg):
    angle = np.deg2rad(angle_deg)
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-np.sin(angle), np.cos(angle)])
    return origin + np.asarray(along)[..., None] * u + np.asarray(across)[..., None] * v


def projection(candidate_xy, origin, angle, cfg):
    u, v = rotated_coordinates(candidate_xy, origin, angle)
    grid = cfg["projection_grid_m"]
    uedges = np.arange(u.min(), u.max() + grid * 1.0001, grid)
    vedges = np.arange(v.min(), v.max() + grid * 1.0001, grid)
    counts = np.histogram2d(u, v, bins=(uedges, vedges))[0]
    profile = gaussian_filter1d(np.log1p(counts).sum(axis=0),
                               cfg["projection_smooth_m"] / grid)
    peaks, properties = find_peaks(
        profile, distance=max(1, int(round(cfg["peak_distance_m"] / grid))),
        prominence=max(3, float(profile.max()) * cfg["peak_prominence_fraction"]))
    if not len(peaks):
        return 0.0, profile, peaks, vedges
    widths = peak_widths(profile, peaks, rel_height=0.5)[0] * grid
    minimum, maximum = cfg["row_width_m"]
    keep = (widths >= minimum) & (widths <= maximum)
    prominence = properties["prominences"][keep]
    peaks = peaks[keep]
    score = float(np.sum(prominence ** 2 / widths[keep])) if len(peaks) >= 2 else 0.0
    return score, profile, peaks, vedges


def fill_short_gaps(observed, max_gap):
    """Return inclusive indices of bounded gaps small enough to interpolate."""
    result = []
    known = np.flatnonzero(observed)
    for left, right in zip(known[:-1], known[1:]):
        if 1 < right - left <= max_gap + 1:
            result.extend(range(left + 1, right))
    return result


def fit_rows(xyz, heights, cfg):
    mask = (heights >= cfg["candidate_height_m"][0]) & (heights <= cfg["candidate_height_m"][1])
    candidate = xyz[mask]
    candidate_heights = heights[mask]
    origin = xyz[:, :2].mean(axis=0)
    if len(candidate) < cfg["local_min_voxels"]:
        return dict(origin=origin.tolist(), angle_deg=None, rows=[], direction_diagnostics=[])
    angles = np.arange(0, 180, cfg["direction_step_deg"])
    scores = np.array([projection(candidate[:, :2], origin, angle, cfg)[0] for angle in angles])
    if scores.max() <= 0:
        return dict(origin=origin.tolist(), angle_deg=None, rows=[], direction_diagnostics=[])
    angle = float(angles[np.argmax(scores)])
    _, profile, peaks, vedges = projection(candidate[:, :2], origin, angle, cfg)
    centers = vedges[peaks] + cfg["projection_grid_m"] * 0.5
    u, v = rotated_coordinates(candidate[:, :2], origin, angle)
    segment = cfg["segment_m"]
    start = float(np.floor(u.min() / segment) * segment)
    count = int(np.floor((u.max() - start) / segment)) + 1
    segments = np.floor((u - start) / segment).astype(np.int32)
    basins = np.r_[v.min(), (centers[:-1] + centers[1:]) / 2, v.max()]
    rows = []
    for index, center in enumerate(centers):
        in_basin = (v >= basins[index]) & (v <= basins[index + 1])
        nodes = []
        for seg in range(count):
            selected = in_basin & (segments == seg)
            values = v[selected]
            mid = start + (seg + 0.5) * segment
            node = dict(segment_index=seg, u=float(mid), status=0, center_v=None,
                        left_v=None, right_v=None, score=0.0, voxels=int(len(values)))
            if len(values) >= cfg["local_min_voxels"]:
                longitudinal = np.unique(np.floor(
                    (u[selected] - start - seg * segment) / cfg["projection_grid_m"]))
                coverage = min(1.0, len(longitudinal) * cfg["projection_grid_m"] / segment)
                lo, hi = np.quantile(values, cfg["width_quantiles"])
                width = hi - lo + 2 * cfg["boundary_margin_m"]
                if coverage >= cfg["local_longitudinal_coverage"] and width >= cfg["row_width_m"][0]:
                    local_heights = candidate_heights[selected]
                    layer_count = len(np.unique(np.floor(
                        (local_heights - cfg["candidate_height_m"][0]) / 0.25)))
                    node.update(status=1, center_v=float(np.median(values)),
                                left_v=float(max(basins[index], lo - cfg["boundary_margin_m"])),
                                right_v=float(min(basins[index + 1], hi + cfg["boundary_margin_m"])),
                                score=float((coverage + min(1, layer_count / 3)) / 2))
            nodes.append(node)
        observed = np.array([node["status"] == 1 for node in nodes])
        # A transverse end wall can support one isolated slice. Require a run.
        boundaries = np.flatnonzero(np.diff(np.r_[False, observed, False]))
        min_run = int(np.ceil(cfg["minimum_observed_run_m"] / segment))
        for left, right in boundaries.reshape(-1, 2):
            if right - left < min_run:
                observed[left:right] = False
                for node in nodes[left:right]:
                    node.update(status=0, center_v=None, left_v=None, right_v=None, score=0.0)
        known = np.flatnonzero(observed)
        if not len(known):
            continue
        extent = (known[-1] - known[0] + 1) * segment
        observed_fraction = float(observed[known[0]:known[-1] + 1].mean())
        if extent < cfg["minimum_row_length_m"] or observed_fraction < cfg["minimum_observed_fraction"]:
            continue
        typical_width = np.median([nodes[seg]["right_v"] - nodes[seg]["left_v"] for seg in known])
        for seg in known:
            width = nodes[seg]["right_v"] - nodes[seg]["left_v"]
            stability = np.exp(-abs(width - typical_width) / max(typical_width, 1e-9))
            nodes[seg]["score"] *= float(0.5 + 0.5 * stability)
        # A small median window stabilizes independent local estimates.
        for key in ["center_v", "left_v", "right_v"]:
            raw = np.array([node[key] if node[key] is not None else np.nan for node in nodes])
            for seg in known:
                neighbors = raw[max(0, seg - 1):seg + 2]
                nodes[seg][key] = float(np.nanmedian(neighbors))
        max_gap = int(np.floor(cfg["max_inferred_gap_m"] / segment + 1e-9))
        for seg in fill_short_gaps(observed, max_gap):
            left = known[known < seg][-1]
            right = known[known > seg][0]
            alpha = (seg - left) / (right - left)
            for key in ["center_v", "left_v", "right_v"]:
                nodes[seg][key] = float((1 - alpha) * nodes[left][key] + alpha * nodes[right][key])
            nodes[seg]["status"] = 2
            nodes[seg]["score"] = float(min(nodes[left]["score"], nodes[right]["score"]) * 0.5)
        rows.append(dict(row_id=len(rows) + 1, nominal_center_v=float(center),
                         basin_v=[float(basins[index]), float(basins[index + 1])],
                         observed_fraction=observed_fraction, length_m=float(extent),
                         nodes=nodes[known[0]:known[-1] + 1]))
    return dict(origin=origin.tolist(), angle_deg=angle, rows=rows,
                segment_origin_u=start, segment_m=segment,
                candidate_voxels=int(mask.sum()), profile_v=(vedges[:-1] + cfg["projection_grid_m"] / 2).tolist(),
                profile=profile.tolist(),
                direction_diagnostics=np.column_stack((angles, scores)).tolist())


def query_prior(xy, model):
    """Query positions in the source frame without using point semantic labels.

    row_id 0 means outside accepted bands; -1 means an unresolved interval
    inside a row search basin. Status 0 outside, 1 observed, 2 inferred, 3 unknown.
    A row hint describes XY membership and applies to points of all heights.
    """
    ids = np.zeros(len(xy), dtype=np.int32)
    scores = np.zeros(len(xy), dtype=np.float32)
    status = np.zeros(len(xy), dtype=np.uint8)
    if model["angle_deg"] is None or not model["rows"]:
        ids[:] = -1
        status[:] = 3
        return ids, scores, status
    u, v = rotated_coordinates(xy, np.array(model["origin"]), model["angle_deg"])
    segment = np.floor((u - model["segment_origin_u"]) / model["segment_m"]).astype(np.int32)
    for row in model["rows"]:
        for node in row["nodes"]:
            selected = segment == node["segment_index"]
            if node["status"] == 0:
                unresolved = selected & (v >= row["basin_v"][0]) & (v <= row["basin_v"][1])
                ids[unresolved] = -1
                status[unresolved] = 3
                continue
            selected &= (v >= node["left_v"]) & (v < node["right_v"])
            if not selected.any():
                continue
            old = ids[selected]
            if np.any(old > 0):
                raise ValueError("Overlapping row bands")
            center = node["center_v"]
            widths = np.where(v[selected] <= center, center - node["left_v"], node["right_v"] - center)
            relative_distance = np.abs(v[selected] - center) / np.maximum(widths, 1e-9)
            ids[selected] = row["row_id"]
            scores[selected] = node["score"] * (1 - 0.5 * np.minimum(1, relative_distance))
            status[selected] = node["status"]
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid prior score")
    return ids, scores, status
