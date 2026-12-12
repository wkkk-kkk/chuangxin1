from pathlib import Path
import numpy as np
from plyfile import PlyData
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "结果"
font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
cloud = PlyData.read(RESULT / "算法候选行带_绿色预览.ply", mmap="r")["vertex"].data
sample = cloud[::80]
x, y, z = [sample[axis] for axis in "xyz"]
colors = np.column_stack([sample[name] for name in ["red", "green", "blue"]]) / 255
fig = plt.figure(figsize=(14, 7), layout="constrained")
top = fig.add_subplot(1, 2, 1)
top.scatter(x, y, s=0.4, c=colors, rasterized=True)
top.set_aspect("equal")
top.set_xlabel("X (m)")
top.set_ylabel("Y (m)")
top.set_title("俯视图", fontproperties=font, fontsize=15)
side = fig.add_subplot(1, 2, 2, projection="3d")
side.scatter(x, y, z, s=0.4, c=colors, depthshade=False, rasterized=True)
side.view_init(elev=24, azim=-60)
side.set_box_aspect((np.ptp(x), np.ptp(y), np.ptp(z)))
side.set_xlabel("X (m)")
side.set_ylabel("Y (m)")
side.set_zlabel("Z (m)")
side.set_title("三维斜视图", fontproperties=font, fontsize=15)
fig.suptitle("创新1 加高度粗定位的算法候选植株行", fontproperties=font, fontsize=17)
legend = [Line2D([], [], marker="o", linestyle="", color=np.array([40,200,70])/255,
                 label="绿色  算法候选植株行范围"),
          Line2D([], [], marker="o", linestyle="", color=np.array([155,155,155])/255,
                 label="灰色  行带外")]
fig.legend(handles=legend, loc="outside lower center", ncol=2, prop=font)
fig.savefig(RESULT / "加高度版_彩色点云预览图.png", dpi=160)
plt.close(fig)
print("Saved preview image; displayed source points", len(sample))
