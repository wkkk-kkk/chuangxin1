# 创新1：基于相对高度的种植行粗定位

输入温室点云，输出候选种植行中心、分段边界以及逐点的行带归属提示。流程包括体素采样、地形估计、相对高度筛选、平行行方向估计和横向投影找峰，再沿各行分段估计边界。

## 运行

本项目在 Windows 和 Python 3.12 下验证。生成中文预览图需要系统提供微软雅黑字体。

1. 在仓库目录中创建 Python 3.12 虚拟环境，并安装 requirements.txt 中的依赖。
2. 将自己的点云放在 data/input.ply，或编辑 config.json 中的 input。输入需为以米为单位、包含 x、y、z 的小端二进制点 PLY，Z 轴朝上。
3. 在该虚拟环境中运行 python run.py --config config.json。可用 python launch.py 自动为重复运行建立独立结果目录。

### PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --config config.json
```

默认结果目录为「结果」。主要输出有植株行记录 JSON、三维矢量节点 PLY、边界节点 CSV、行带提示栅格 NPZ、附带行带字段的点云 PLY 和预览图。

- row_id 为候选行带编号，row_status 记录观测、短缺口推断或未知状态。
- row_prior 表示几何支持强度。行带内可包含地面或其他物体，单点植株语义需要另行识别。
- 输入含相应人工标签字段时，会在检测后统计各类点落入候选行带的比例。
- 如需彩色预览，首次运行生成「结果」目录后，依次运行生成彩色预览.py 和生成点云预览图.py。
