"""Create a fixed RGB preview from the saved algorithm row hints."""
from pathlib import Path
import json
import numpy as np
from plyfile import PlyData

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "结果" / "植株行提示点云.ply"
TARGET = ROOT / "结果" / "算法候选行带_绿色预览.ply"
PALETTE = {"candidate": [40, 200, 70], "outside": [155, 155, 155], "unknown": [240, 160, 30]}


def main():
    vertex = PlyData.read(SOURCE, mmap="r")["vertex"].data
    dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment Algorithm XY row-band preview green=candidate gray=outside orange=unknown\n"
              f"element vertex {len(vertex)}\n"
              "property double x\nproperty double y\nproperty double z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    counts = {"candidate": 0, "outside": 0, "unknown": 0}
    with TARGET.open("wb") as stream:
        stream.write(header.encode("ascii"))
        for start in range(0, len(vertex), 200_000):
            source = vertex[start:start + 200_000]
            candidate = source["row_id"] > 0
            unknown = source["row_status"] == 3
            outside = ~candidate & ~unknown
            colors = np.empty((len(source), 3), dtype=np.uint8)
            for name, mask in [("candidate", candidate), ("outside", outside), ("unknown", unknown)]:
                colors[mask] = PALETTE[name]
                counts[name] += int(mask.sum())
            output = np.empty(len(source), dtype=dtype)
            for axis in "xyz":
                output[axis] = source[axis]
            for column, name in enumerate(["red", "green", "blue"]):
                output[name] = colors[:, column]
            output.tofile(stream)
    saved = PlyData.read(TARGET, mmap="r")["vertex"].data
    assert len(saved) == len(vertex)
    for start in range(0, len(vertex), 200_000):
        original = vertex[start:start + 200_000]
        actual = saved[start:start + 200_000]
        for axis in "xyz":
            assert actual[axis].tobytes() == original[axis].tobytes()
        colors = np.column_stack([actual[name] for name in ["red", "green", "blue"]])
        assert (colors[original["row_id"] > 0] == PALETTE["candidate"]).all()
        assert (colors[original["row_status"] == 3] == PALETTE["unknown"]).all()
        outside = (original["row_id"] == 0) & (original["row_status"] != 3)
        assert (colors[outside] == PALETTE["outside"]).all()
    info = dict(source=str(SOURCE), preview=str(TARGET), count=len(vertex), palette=PALETTE,
                counts=counts, xyz_and_color_readback_verified=True,
                role="All elevations inside geometric row bands are candidate green")
    (ROOT / "结果" / "绿色预览说明.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(info,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
