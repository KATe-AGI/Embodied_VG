# EmbodiedVG

EmbodiedVG 是插头抓取的视觉侧工程。当前主线使用 YOLO 分割可见插头，在 ROI 裁剪的 `1920×1080` D2RGB 深度上完成飞点断崖滤除、体素下采样与 3D 连通分量去噪，再经 GPU 距离场粗提议 + 并行多尺度 Open3D 鲁棒 Point-to-Plane ICP + 遮挡感知 RGB-D（轮廓与度量深度）联合验证完成配准，最终输出相机系和机器人基座系下的抓取点、头尾语义点与有向长轴。

项目还提供夹爪抓取状态检测：通过 YOLO 检测模型判断夹爪是否抓住插头，支持单张 RGB 图像、离线视频和实时视频流。

## 单次视觉环节的统一状态

`status` 只取 `ok`（环节通过）或 `failed`（未通过）。线箱插头定位以输出最终抓取位姿为通过，端部定位以输出最终端部点为通过；仅检测到掩膜不算定位成功。夹持检测仅 `stable_grasp` 通过；原先从 `status` 读取夹持类别的调用方请改读 `grasp_state`。单图夹持 JSON 的字段在 `result` 下，视频和实时流按已处理帧判断。`failed` 不等于图像质量差：清楚地识别为未抓稳也属于环节未通过。

## 当前主线

```text
RGB 图像 ──YOLO-seg──> 原始掩膜 ──────────────────────────────────────┐
                         └─ROI 5 px 内缩                              │
D2RGB ─范围门控/4v 深度断崖滤除/4 mm 质心体素/3v 主连通分量─> 干净点云 │
                                                                      │
plugCAD ─缓存距离场粗提议/Pose NMS─> 并行多尺度 Open3D 鲁棒 P2Pl ICP   │
                                     └─无空洞 RGB-D (轮廓+深度) 联合验证/5DoF 微调─> T_camera_grasp
                                                                                         │
机器人当前位姿 + 手眼标定 ───────────────────────────────────────────────────────────────> T_base_grasp
```

配准只使用 YOLO 掩膜内的 D2RGB 点，不需要额外的场景 PLY。

## 任务语义与坐标系

本项目的核心任务不是恢复轴对称插头的唯一完整旋转，而是稳定估计：

- `grasp_center`：抓取点，同时是 CAD 抓取坐标系原点；
- `tail_center`：尾部端面中心；
- `head_center`：头部端面中心；
- `+X`：从 `tail_center` 指向 `head_center`；
- `+Y`：夹爪闭合方向；
- `+Z`：满足右手系的接近方向。

绕正确 X 轴的 roll 对当前抓取任务是等价自由度；仅 roll 不同不应判为配准失败。但长轴方向错误、头尾颠倒、沿轴错位或抓取中心偏离仍是真实失败。

基座系变换链为：

```text
T_base_grasp = T_base_end_current @ T_end_camera @ T_camera_grasp
```

`--robot-pose` 按 `[x, y, z, roll, pitch, yaw]` 传入，平移单位为米，角度单位为弧度，采用固定轴 XYZ RPY：`R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`。

## 项目结构

```text
infer_6d_single.py                 单帧 6D 抓取主入口
infer_6d_batch.py                  批量 6D 抓取入口
infer_gripper_plug_single.py       图像/视频/实时流夹爪抓取状态检测
infer_apriltag_cylinder.py         RGB AprilTag 中心与朝向相机的法向量，自动转换基座系
infer.py                           YOLO 分割调试入口
train.py                          YOLO 分割/检测训练
val.py                            分割验证
augmentation.yaml                 按任务选择的数据增强策略
plug_vg/                           点云、配准、语义点和坐标变换模块
evaluation/                        相机系真值评估与留一模块比较
configs/camera/plug_rgbd.yaml      RGB/D2RGB 相机内参
configs/plug_models/plugCAD.yaml   当前默认抓取模板
configs/plug_models/2175B.yaml     原始供应商模型配置
configs/robot/cs_robot.yaml        机器人位姿约定；实时接口尚未实现
plug_model/                        本地私有 CAD 资产目录（不上传 GitHub）
hand_eye_calibration/              手眼标定工具与结果
tools/                             数据集、CAD 资产和复核工具
tests/                             单元测试
```

数据集转换与合并说明见 `tools/DATASET_TOOLS.md`，手眼标定说明见 `hand_eye_calibration/README.md`。

## 环境安装

推荐 Python 3.11，环境名固定为 `embodiedvg`：

```bash
conda create -n embodiedvg python=3.11 -y
conda activate embodiedvg
```

PyTorch 需要根据实际 CUDA/CPU 环境安装。例如 NVIDIA CUDA 12.8：

```bash
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
```

然后在项目根目录安装其余依赖：

```bash
pip install -r requirement.txt
```

`requirement.txt` 会以 editable 方式安装项目内的 `./ultralytics`，因此迁移项目时必须保留该目录。日常推理不需要 CadQuery；只有重建 `plugCAD.stp` 时才需要额外提供 `cadquery` Python 包。

本项目随仓库保存的 Ultralytics 版本为 `8.4.138`。数据集、模型权重、CAD 资产和训练/推理结果保存在本地，不随 GitHub 仓库分发；在新环境运行前需准备相应资产，或通过命令行参数指定自己的路径。

### 安装验证

Ubuntu / bash：

```bash
conda activate embodiedvg
python -m py_compile infer_6d_single.py plug_vg/*.py
python infer_6d_single.py --help
python -m unittest discover -s tests
```

Windows PowerShell：

```powershell
conda activate embodiedvg
python -m py_compile infer_6d_single.py plug_vg\grasp_model.py plug_vg\model_registration.py plug_vg\visible_points.py
python .\infer_6d_single.py --help
python -m unittest discover -s tests
```

## 默认运行资产

| 用途 | 默认文件 |
|---|---|
| 抓取 YOLO 分割权重 | `ultralytics/runs/segment/plug_yolo26n_seg_20260814/weights/best.pt` |
| 夹爪状态 YOLO 检测权重 | `ultralytics/runs/detect/plug_yolo26n_det_20261030/weights/best.pt` |
| 插头模型 | `configs/plug_models/plugCAD.yaml` |
| 相机内参 | `configs/camera/plug_rgbd.yaml` |
| 手眼标定 | `hand_eye_calibration/eye_hand_data/calib_20260812_PARK/hand_eye_result_in-hand.yaml` |
| 机器人约定 | `configs/robot/cs_robot.yaml` |

当前 D2RGB 配置为 `1920 x 1080`，深度单位缩放为 `0.001 m`；输入支持项目已使用的 D2RGB PNG/NPY 格式。

## 单帧 6D 推理

### Ubuntu / bash

```bash
conda activate embodiedvg
python infer_6d_single.py \
  --rgb test_20260701/20260701_155018_359_color.png \
  --d2rgb test_20260701/20260701_155018_359_d2rgb.npy \
  --robot-pose -0.712547 0.000064 0.581025 -2.279 0.216 1.488 \
  --output-dir output/plug_6d_single \
  --model-config configs/plug_models/plugCAD.yaml \
  --save-ply \
  --save-review
```

### Windows PowerShell

```powershell
conda activate embodiedvg
python .\infer_6d_single.py `
  --rgb .\test_20260701\20260701_155018_359_color.png `
  --d2rgb .\test_20260701\20260701_155018_359_d2rgb.npy `
  --robot-pose -0.712547 0.000064 0.581025 -2.279 0.216 1.488 `
  --output-dir .\output\plug_6d_single `
  --model-config .\configs\plug_models\plugCAD.yaml `
  --save-ply `
  --save-review
```

PowerShell 的换行符是反引号 `` ` ``，反引号后不要再放空格。

常用参数：

- `--device 0` 指定 CUDA GPU，`--device cpu` 强制 CPU；
- `--min-depth` / `--max-depth`（默认 `0.1` / `1.0` m）：传感器有效深度门控；
- `--mask-erosion-px`（默认 `5` px）：分割掩膜边缘防渗漏内缩；
- `--voxel-size`（默认 `0.004` m）：全局空间分辨率基准，内部自动派生飞点断崖阈值（`4v`）、3D 连通分量半径（`3v`）、ICP 对应距离与 Tukey 鲁棒核尺度及 RGB-D 精修步长，零插头尺寸硬编码；
- `--min-visible-points`（默认 `200`）：最小有效可见点云数量下限；
- `--save-overlay` / `--save-ply` / `--save-review`：按需保存掩膜叠加图、可见点云或交互式配准复核产物。

当前基线采用统一的三段式工业配准主干：首先在多边形紧致 ROI 内完成掩膜内缩、深度断崖飞点剔除、体素下采样与 3D 主连通分量去噪；随后在静态缓存的轴向/径向 CAD 距离场上并行生成多初值 5-DoF 粗候选并做 Pose NMS 去重与快速 RGB-D 预筛；接着对 Top-K 互异候选（保留正反轴向假设）并行执行带相机朝向背面剔除的多尺度 Open3D 鲁棒 Point-to-Plane ICP（Tukey 核）；最后基于无空洞 Z-buffer Splatting 的遮挡感知 RGB-D（可见轮廓 IoU + 度量深度残差 + 深度内点率）联合代价完成最优位姿选择与多尺度 5-DoF 局部微调。

## 夹爪抓取状态判断

`infer_gripper_plug_single.py` 使用 YOLO 检测模型判断 RGB 图像或视频中的夹爪状态，不需要深度图、机器人位姿或 CAD 配准。

```bash
conda activate embodiedvg
python infer_gripper_plug_single.py \
  --rgb '检测标注（已标注）_yolo/images/val/v01_s000015_h1_t000015600_f0000468.png' \
  --output-dir output/gripper_plug_single \
  --save-visualization \
  --device 0
```

类别 `0` 输出 `no_plug`，类别 `1` 输出 `stable_grasp`，类别 `2` 输出 `unstable_grasp`；未检测到夹爪时输出 `no_detection`。终端打印英文状态、类别、置信度、输出目录和模型加载/YOLO/端到端耗时；单图结果 JSON 保存到 `<output-dir>/<图像名>_gripper_plug.json`。指定 `--save-visualization`（或 `--save-overlay`）时，单图额外保存 JPG，视频额外保存带检测结果的 MP4。默认输出目录为 `ultralytics/runs/gripper_plug_single`，默认权重为 `ultralytics/runs/detect/plug_yolo26n_det_20261030/weights/best.pt`；可通过 `--weights` 和 `--conf` 覆盖。

视频输入会复用同一个 YOLO 模型逐帧推理，结果 JSON 中包含每个已处理帧的状态、类别、置信度和时间戳。`--frame-stride 2` 可每隔一帧处理一次，减少推理量，同时保持可视化视频的原始帧率：

```bash
python infer_gripper_plug_single.py \
  --video input/gripper.mp4 \
  --output-dir output/gripper_plug_video \
  --frame-stride 1 \
  --save-overlay \
  --device 0
```

处理离线视频时，终端会显示 `tqdm` 帧进度。实时输入使用 `--camera`（或别名 `--stream`），参数可以是摄像头编号、设备路径或 RTSP/HTTP 地址。指定 `--show` 可打开实时检测窗口，按 `q` 退出；不打开窗口时可用 `Ctrl+C` 退出：

```bash
python infer_gripper_plug_single.py \
  --camera 0 \
  --output-dir output/gripper_plug_live \
  --show \
  --device 0
```

实时模式会定期在终端刷新当前帧的状态、类别和置信度，并在退出后保存汇总 JSON。需要限制测试时长可使用 `--max-frames N`；指定 `--save-overlay` 会把实时结果保存为 `live_gripper_plug.mp4`。

网络摄像头可使用 `--stream 'rtsp://camera-ip/stream'`。实时 JSON 保存为 `live_gripper_plug.json`，包含类别统计和最后一帧的结果；离线 JSON 保存全部已处理帧的结果。模型在每次运行中只加载一次，首次预测包含初始化/预热开销，终端的 YOLO 耗时包含预测调用的预处理与后处理。

## AprilTag 参考点、预设点与有向法向量

采集图像、手眼标定结果、STEP 模型、模型权重及推理输出仅保存在本地，不随代码提交。新环境需自行准备对应文件，或通过脚本参数指定本地路径；下方示例使用的图片及默认手眼标定路径不是仓库内附带的数据。

`infer_apriltag_cylinder.py` 保留原入口文件名，现改为纯 RGB 的中心与法向量估计。检测 `tagStandard41h12 / ID 0` 后，将原始四角点及单应矩阵传入迁入的官方 AprilRobotics `estimate_tag_pose()`，得到 `R_camera_tag` 和 `t_camera_tag`。中心为 `P_camera=t`；法向量为归一化的 `R[:,2]`，当 `dot(n,-P)<0` 时翻转，始终指向相机光心所在半空间。输出使用标记几何中心，而不是四个边角之一。

```bash
conda activate embodiedvg
pip install -r requirement.txt
# 首次运行需 C 编译器；Ubuntu 未安装时运行 sudo apt install build-essential
python infer_apriltag_cylinder.py \
  --rgb camera_data/20261010_144623_467_color.png \
  --tagsize 0.018 \
  --robot-pose -0.014293 0.460711 0.742759 2.167158 0.044541 -3.126827 \
  --output-dir output/apriltag_pose \
  --show
```

相机内参和手眼标定默认读取已有配置，无需特意传参。上述机器人位姿用于示例流程；实际定位请替换为拍摄时的末端位姿（米、弧度）。当前机器人位姿实时接口尚未实现，所以基座系转换仍需 `--robot-pose`。计算自动完成：

```text
T_base_camera = T_base_end @ T_end_camera
P_base = R_base_camera @ P_camera + t_base_camera
n_base = R_base_camera @ n_camera
```

法向量是方向，只乘旋转、不加平移，并保持单位长度；它在基座系满足 `dot(n_base, camera_origin_base-P_base)>=0`。JSON 同时输出两种坐标系的中心与法向量，`center_normal_base` 明确提供最终六个数 `center_x/y/z`（米）及 `normal_x/y/z`（无量纲单位向量）。

固定偏移在 [configs/placement/plug_placement.yaml](configs/placement/plug_placement.yaml) 统一管理，使用米。可用 `--placement-config` 指定其他配置。脚本同时输出 `placement_points_base_m`：

```text
reference   = P_base
preset      = reference + (0.200 + 0.020) * n_base
head_preset = preset + [0, 0,  0.082]
tail_preset = preset + [0, 0, -0.090]
```

200 mm 是沿法向的轴线偏移，额外 20 mm 是轴线到侧表面的偏移；两者保留为独立配置项。头尾偏移沿固定基座 Z 轴，不沿标记局部坐标。`approach_direction_base=-n_base` 给出接近方向。JSON 中 `placement_offsets` 记录使用的数值；HTML/PNG 标注四个点、220/82/90 mm 偏移，RGB 叠加可见的虚拟预设点。预设点只表示几何目标，不输出机械臂运动或夹爪动作。

终端按中文注释分组打印四个基座点、基座系法线 `tag_normal_base`、凹槽切平面定位点的基座 Y 值和文件路径。凹槽定位点按 `reference + groove_plane_normal_offset_m * n_base` 计算；偏移参数在 `configs/placement/plug_placement.yaml` 的 `reference.groove_plane_normal_offset_m` 中设置，默认 `0.055 m`（5.5 cm）。JSON 的 `groove_tangent_plane_base` 保存定位点、法线、偏移和平面方程。切平面可能倾斜，打印的 Y 值仅对应定位点。

`--tagsize` 可显式设置实际尺寸，默认 `0.018 m`（实测 18 mm），表示检测器四角所围成的蓝框：**5×5 白色定位环的外边界**。此尺寸直接传入官方 `estimate_tag_pose()`，无需乘 `5/9`。完整 9×9 编码图案的推导边长为 `0.018×9/5=0.0324 m`；灰色打印参考框不参与位姿尺寸定义。旧参数 `--tag-size` 已移除。纯 RGB 距离直接依赖实际打印尺寸，应按实物测量设置；测量蓝框不代表可以沿蓝框裁剪，完整图案及周围留白仍需保留。输入应为当前无畸变 RGB 或已校正图像，分辨率需与内参匹配。

旧 D2RGB 定位、深度回退、基座 −Y 偏移和 CAD 圆柱包络已删除。检测依旧使用 `pupil-apriltags`，仅取 ID/四角/单应矩阵，不调用其位姿接口。官方位姿与数学依赖的源码子集放在 `third_party/apriltag_pose/`，没有克隆整个官方仓库，算法源码保持原样并保留许可证与固定提交号；首次运行编译共享库，之后复用缓存。来源及构建说明见 [third_party/apriltag_pose/README.md](third_party/apriltag_pose/README.md)。

每张图像始终生成四个文件：

- `*_apriltag_pose.json`：检测信息、官方位姿误差、相机系/基座系的中心与单位法向量、变换矩阵。
- `*_overlay.jpg`：RGB 上的中心（绿色）、朝向相机的法向量箭头（橙色），两种坐标系的数值。
- `*_base_view.html`：RGB 标注图与标记平面、参考/预设/头尾预设点、相机光心、有向法向量及基座 XYZ 的交互三维视图。图片和 Plotly 均嵌入 HTML，离线可打开，也可复制到其他电脑查看。
- `*_base_view.png`：基座系三维静态预览。

箭头长度仅用于可视化，输出法向量始终为单位向量；正对相机时箭头在 RGB 上可能投影为很短的线，三维视图仍可见其方向。`--show` 在桌面会话中尝试用浏览器打开包含 RGB 标注与三维视图的 HTML，不再调用 OpenCV/Qt 窗口。SSH 或无桌面 Linux 会话（没有 `DISPLAY`、`WAYLAND_DISPLAY`）仍正常完成计算与文件保存，并输出 HTML 路径；可在有浏览器的电脑上打开该文件。浏览器启动失败也不影响已计算的结果。未检测到目标 ID、存在多个同 ID 标记、位姿无效或分辨率不匹配时，保存 `status=failed` JSON 并以非零状态退出。

## 单帧插头头尾侧表面端部点定位

`infer_plug_endpoint_single.py` 独立处理夹持插头的照片，不读取 AprilTag 结果，也不计算运动修正量。默认使用 `ultralytics/runs/segment/plug_yolo26n_seg_20260904/weights/best.pt` 的 `plug_head` / `plug_tail` 类别，只定位当前可见端。输入接口与 AprilTag 脚本对齐，并增加对齐到 RGB 的原始深度：

```bash
python infer_plug_endpoint_single.py \
  --rgb test_gt_20260902/20260902_133202_557_color.png \
  --d2rgb test_gt_20260902/20260902_133202_557_d2rgb.npy \
  --robot-pose -0.014293 0.460711 0.742759 2.167158 0.044541 -3.126827 \
  --output-dir output/plug_endpoint \
  --show
```

示例法兰位姿仅用于跑通流程，不能作为这些历史照片的真实拍摄位姿。RGB 与 D2RGB 必须是同一拍摄时刻、相同像素网格，默认 1920×1080。深度 PNG/NPY 保留传感器原始数值，由相机配置中的 `depth_scale` 转为米；不能传入深度彩色可视化。实际使用时将 `--robot-pose` 替换为曝光时刻的法兰位姿（米、固定轴 XYZ RPY 弧度），不是含工具偏移的 TCP 位姿。相机内参、手眼标定和偏移/定位配置均有默认值，分别可用 `--camera-config`、`--hand-eye-config`、`--placement-config` 覆盖。`--seg-weights`、`--conf`、`--imgsz`、`--device` 可调整分割推理设置。

点位定义为**靠相机侧表面的头端或尾端边缘中点，允许向插头表面内部退让**，不是端面圆心、插头轴心或 TCP 中心。处理步骤：

1. RGB 上下左右分别裁掉 12%、22%、40%、20%，把保留区域贴到原尺寸画布的同一像素位置，外围填灰（114）。YOLO26 保持端到端无 NMS。每帧只定位一个端部。多个候选必须类别相同，且所有两两掩膜 IoU 均达到 0.80，才保留最高 `conf` 的实例。最高置信度并列时按模型返回顺序取第一个。跨类别或重叠不足时报歧义。掩膜触到或越过裁剪边界时结束定位，避免把裁剪边误当作端部。
2. 用拍摄时的法兰位姿和手眼标定，将基座 +Z 投影到图像。头部沿投影正向寻找端缘，尾部沿反向寻找。细长掩膜用 PCA 检查长轴与先验的一致性，检查方式记录在 `localization.axis_check`。
3. 将掩膜像素投影到轴向与横向。取靠末端约 25% 的一段，在横向用第 2 和第 98 百分位估计两侧，取中点 `mid`。
4. 在固定 `mid` 的轴向直线上，找穿过掩膜最长的连续内部区间。取该区间朝头端或尾端的第一个出口交点作为 `localization.edge_pixel`。从交点沿轴向往内退 3–12 px，选择第一个位于腐蚀掩膜内且距原掩膜边界至少 3 px 的像素 `localization.target_pixel`。`localization.inset_actual_px` 记录实际退让距离。
5. 在目标周围圆盘与腐蚀掩膜的交集内取有效深度。默认半径 50 px，掩膜腐蚀 2 px。用 RANSAC 拟合逆深度平面或二次曲面，以留出的像素验证模型，并要求拟合目标位于内点凸包内。拟合不可靠时，在局部深度通过一致性检查的条件下使用中位数。将目标像素和估计深度反投影到相机系，再经手眼标定与法兰位姿转换到基座系。

输出 `*_plug_endpoint.json` 中的 `class_name`、`point_camera_m`、`point_base_m`、`localization`、`quality` 和变换矩阵。 `input.segmentation_roi_xyxy_px` 记录原图坐标中的保留区域（右、下边界不含在内），`segmentation_candidate_count` 记录选取前的头尾候选数。JSON 的 `status=ok / valid=true` 表示通过当前分割和数值拟合检查，**不表示已经实测达到 3 mm 精度或已验证端部语义点**；相应字段为 `physical_accuracy_verified=false`、`semantic_endpoint_verified=false`。局部拟合残差不包含分割边缘误差、退让偏差、手眼标定和法兰位姿误差。

同时生成 `*_endpoint_overlay.jpg`、`*_depth_fit_overlay.jpg` 和可离线查看的 `*_endpoint_review.html`。深度图复核图标出腐蚀掩膜、目标周围拟合候选范围、有效深度覆盖率、深度中位数、模型与拟合误差；绿色/紫色点分别表示拟合内点/剔除点，局部中位数兜底使用蓝色支持点。RGB 图显示全图与端部定位，HTML 还包含局部放大和基座系点云。`--show` 使用浏览器，无桌面时只打印路径。分割、端部定位或拟合失败时保存失败 JSON；已读入图像且完成分割推理的失败也保留可视化，退出码为 1。

这一版只处理单帧，不进行实时跟踪、机械臂控制或松夹爪。3 mm 为待验证的物理误差目标。退让参数改变目标点的物理位置，验证其与头尾预设点的对应关系时应固定点位定义；不自动把退让后的点补偿回严格边缘。

## 单帧插头入槽检验

`infer_groove_placement_single.py` 检验放置后的插头是否位于凹槽允许范围内。默认使用 `plug_yolo26n_seg_20261019/weights/best.pt` 分割，提取掩膜内深度点云并执行一次对称 CAD 配准。头上尾下先验只用于排除头朝下的配准候选；目标槽位不参与配准优化。

先使用 `infer_apriltag_cylinder.py` 保存装置参考点和朝向相机的法向量，再执行：

```bash
conda activate embodiedvg
python infer_groove_placement_single.py \
  --rgb 插头放置判断/true/20261009_160515_923_color.png \
  --d2rgb 插头放置判断/true/20261009_160515_923_d2rgb.npy \
  --apriltag-json output/apriltag_pose/20261013_131742_642_color_apriltag_pose.json \
  --robot-pose -0.30118 -0.49979 0.24279 1.65792 -0.08564 -3.14141 \
  --output-dir output/groove_placement \
  --device 0 \
  --show
```

检查脚本要求显式传入检查图像曝光时的法兰位姿 `--robot-pose x y z roll pitch yaw`；示例使用与 AprilTag 脚本相同的位姿，但实际运行时应替换为检查帧的真实位姿。结果 JSON 记录实际位姿及其来源。装置在采集参考和检查图像之间须相对机器人基座保持固定。参考图片、数据、权重和标定均为本地资产，示例路径不是随仓库分发的测试夹具。

目标轴线经过 `C = reference + groove_plane_normal_offset_m * normal`，默认沿法向偏移 **55 mm**。方向为基座 +Z 投影到法向正交平面后归一化；允许轴段从 `C + tail_base_z_offset_m * direction` 延伸到 `C + head_base_z_offset_m * direction`，当前为 **−90～+82 mm**。172 mm 范围相对 167.8 mm CAD 有意保留上下活动余量。此流程不使用 200 mm / 20 mm 进入装置前的预设偏移，也不改变原 AprilTag 预设点的固定基座 Z 定义。

允许轴段作为上窄下宽的**圆形截面圆台**的中轴线，两端面位于上述上下界。`configs/placement/plug_placement.yaml` 中的 `groove_check.top_radius_m=0.005`、`bottom_radius_m=0.020` 分别设置头部方向的上端半径 **5 mm** 和尾部方向的下端半径 **20 mm**；半径沿高度线性变化，所有横向方向均适用。判据为有限预测长轴在圆台内的长度占完整预测长轴长度的比例，`min_inside_fraction=0.80` 表示**至少 80% 在内才通过**；上下端面外的长度也计为在外，圆台边界计为在内。采用解析线段交点计算长度，不依赖采样密度。旧的头尾点到允许轴段的距离仅保留作诊断，不参与判定。输出状态和退出码为：

| 状态 | `is_seated` | 退出码 | 含义 |
|---|---|---|---|
| `seated` | `true` | 0 | 预测长轴至少 80% 的长度位于圆台内 |
| `not_seated` | `false` | 1 | 预测长轴在圆台内的长度比例小于 80% |
| `unknown` | `null` | 2 | 无目标、多目标歧义、深度不足、参考无效或配准失败 |

输出 `*_groove_placement.json`、`*_groove_overlay.jpg`、`*_groove_review.html`，点云提取成功时还保存相机系可见点云 PLY。JSON 的 `allowed_frustum` 保存上下端面中心、半径和比例阈值；`placement_check` 保存 `inside_fraction`、`outside_fraction`、轴长、在内长度和轴线参数区间。HTML 内嵌 RGB 和 Plotly，可离线查看基座系观测点、配准 CAD、蓝色半透明允许圆台及轴线在内（绿色）和在外（红色）的部分。RGB 同时投影圆台线框。能读入 RGB 的失败也保存叠加图；输入尚不可用时 HTML 记录失败原因。

配准成功后默认额外保存与 `infer_6d_single.py` 相同格式的 `*_point_cloud_comparison.ply` 和 `*_registration_review.html`，不需要增加命令行参数，入槽与未入槽结果均生成。两者使用 RGB 相机坐标系、单位为米：PLY 中绿色为观测点云、红色为已配准 CAD，黄色/青色/紫色点球分别标记抓取中心/尾部端面中心/头部端面中心；配准 HTML 提供全场景彩色点云、观测与 CAD 叠加、包围盒及语义点。JSON 的 `artifacts.point_cloud_comparison_ply` 和 `artifacts.registration_review_html` 记录路径，入槽复核 HTML 提供同目录文件链接；复制该页面时如需使用链接，应一并复制这两个文件。可视化导出失败会记录 `artifact_error`，不改变已经算出的入槽结论。

不进行子集重复配准或额外稳定性检查。`seated` 仅表示本次估计满足几何判据，不代表已验证测量精度、实际接触或支撑力。当前圆台判据的四帧验证见 [圆台入槽检验验证报告](docs/groove-frustum-validation.md)，两正两负均符合标签；这四帧用于设计与调试，不构成独立泛化验证。[旧版六帧验证报告](docs/groove-placement-validation.md)记录的是此前 5 mm 最大端点距离判据及旧参考，保留作历史记录。

## 检测数据集与训练

检测标注使用 LabelMe 矩形，YOLO 类别为 `0: no_plug`、`1: stable_grasp`、`2: unstable_grasp`。旧标签 `0: gripper_with_plug` 映射为 `stable_grasp`，旧标签 `1: gripper_without_plug` 映射为 `no_plug`。将原始数据放到 `检测标注（已标注）` 的各子目录后执行：

```bash
python tools/convert_gripper_detection.py \
  --source '检测标注（已标注）' \
  --output '检测标注（已标注）_yolo'
```

转换器仅纳入有对应 JSON 的图像；空标注作为背景样本。按类别分层进行 8:2 划分，默认随机种子为 `42`，输出包含 `images/train`、`images/val`、`labels/train`、`labels/val`、`data.yaml` 和划分清单。工具详情见 `tools/DATASET_TOOLS.md`。

使用 YOLO26n 检测模型训练：

```bash
python train.py \
  --task detect \
  --model yolo26n.pt \
  --data '检测标注（已标注）_yolo/data.yaml' \
  --epochs 150 \
  --project ultralytics/runs/detect \
  --name plug_yolo26n_det_20261009
```

`train.py` 根据 `--task` 从同目录的 `augmentation.yaml` 加载策略。检测策略采用 YOLO 默认增强并增加上下翻转（`flipud=0.5`）。默认 `imgsz=640`、`batch=32`、`workers=8`、`patience=10`；150 为 epoch 上限，连续 10 个 epoch 无提升时提前结束。需要完整运行 150 个 epoch 可设置 `--patience 0`。脚本默认任务仍为分割，检测训练需显式指定上面的模型、数据和输出目录。

本地本次数据集包含 402 张训练图像、100 张验证图像，训练在第 49 个 epoch 早停，最佳权重来自第 39 个 epoch。最佳模型在此验证集上 P/R/mAP50/mAP50–95 为 `0.954/1.000/0.995/0.969`；这些指标代表本次划分的结果。

## 输出产物

对于输入 `<sample>_color.png`，主要产物为：

| 文件 | 生成条件 | 含义 |
|---|---|---|
| `<sample>_color_6d_base.json` | 始终 | 状态、质量、语义点、位姿、变换链与耗时 |
| `<sample>_color_visible_mask.jpg` | `--save-overlay` 或 `--save-review` | YOLO 可见掩膜 |
| `<sample>_color_visible_points.ply` | `--save-ply` 或 `--save-review` | RGB 相机系下的目标可见点云 |
| `<sample>_color_rgb_projection.jpg` | `--save-review` 且存在候选变换 | 掩膜与 tail/grasp/head 的 RGB 投影 |
| `<sample>_color_registration_review.html` | `--save-review` | 全场景、可见点、CAD、包围盒、相机视锥与抓取轴的交互复核 |
| `<sample>_color_point_cloud_comparison.ply` | `--save-review` | RGB 相机系下的对比点云：绿色为 D2RGB 观测，红色为已配准 CAD；黄色、青色、紫色点球分别标记抓取中心、尾部中心、头部中心 |

PLY 只保存点和颜色，不能控制 IDE 插件的拖拽、坐标轴、背景或小窗口。使用 `kleinicke.ply-visualizer` 时，拖拽时出现的坐标轴原点是插件的当前旋转中心，不是 CAD 抓取原点；按 `W` 可将旋转中心设为 PLY 世界原点，按 `A` 切换坐标轴常驻显示。

JSON 的 `status` 可为：

- `ok`：得到有限最佳估计，并输出相机系与基座系位姿；
- `failed`：输入缺失、分割/深度/点数无效，或没有有限配准解；
- `ambiguous`：仅旧 `legacy` 方法可能返回的兼容状态。

只有 `status=ok` 时的 `grasp_pose_base` 才是可供下游使用的候选。主要 JSON 字段包括 `t_camera_grasp`、`grasp_pose_camera`、`semantic_points_camera`、`semantic_points_base`、`grasp_pose_base`、`tail_to_head_axis_base`、`registration_quality`、`artifacts` 和 `timing`。

## plugCAD 实际尺寸模板

`plug_model/` 已加入 `.gitignore`，其中的 STEP、OBJ、PLY、尺寸对比图和审核报告只保留在本地，不随 GitHub 仓库分发。新环境需要从受控存储中单独取得该目录，并保持下列文件路径不变，否则默认 `plugCAD` 配置无法完成配准。

- `plug_model/2175B.stp`：原始供应商数模，总长 `180.3 mm`，保持不变；
- `plug_model/plugCAD.stp`：当前修正尺寸数模，轴向 S1–S8 为 `29.3/1/8.5/50/21.7/23/22.3/12 mm`，总长 `167.8 mm`；
- 尾部 S1 为 `29.3 mm`，尾端到大圆环近侧（S1–S5）为 `110.5 mm`，大圆环 S6 为 `23 mm`；
- 仅沿尾到头的长轴做分段线性适配，两个横向坐标保持不变；
- 新抓取原点为距头部端点 `90 mm` 的任务指定位置，距尾部 `77.8 mm`；
- 抓取系语义点为 `tail=[-0.0778,0,0] m`、`grasp=[0,0,0] m`、`head=[0.09,0,0] m`。

详细尺寸和映射见 `plug_model/plugCAD_grasp_report.md` 与 `plug_model/2175B_vs_plugCAD_dimensions.png`。

如需重建 STEP、OBJ、PLY、YAML 和尺寸对比图：

```bash
conda activate embodiedvg
python tools/build_actual_plug_cad.py
```

该命令会覆盖当前 `plugCAD` 资产，只应在确认尺寸映射后执行。

## 分割调试、训练与验证

分割调试：

```bash
python infer.py --source test_20260703 --output ultralytics/runs/plug_stage1_seg_debug
```

插头头尾分割训练：

```bash
conda activate embodiedvg
python train.py \
  --task segment \
  --model ultralytics/yolo26n-seg.pt \
  --data train_data/yolo-plug_head_and_tail_dataset/data.yaml \
  --imgsz 640 --epochs 150 --batch 16 --patience 20 \
  --device 0 \
  --name plug_yolo26n_seg_20261116
```

该数据集包含 `0: plug_head`、`1: plug_tail` 两个分割类别。2026-11-16 合并 `gripper_calibration-1116（已标注）.zip` 中的 87 张已标注图片，将确认的拼写错误 `plug_hand` 统一为 `plug_head`，排除 3 张未标注图片；合并后训练集 507 张、验证集 56 张，保留原有划分。合并明细见 `train_data/yolo-plug_head_and_tail_dataset/meta/merge_gripper_calibration_1116.json`。

验证：

```bash
python val.py --device 0
```

可通过 `--model`、`--data`、`--weights`、`--batch`、`--imgsz` 和 `--device` 等参数覆盖默认训练/验证配置。

## 测试

```bash
conda activate embodiedvg
python -m unittest discover -s tests
python -m py_compile infer_6d_single.py plug_vg/*.py tools/*.py
```

相机系真值评估及与旧模块的逐帧留一比较：

```bash
python evaluation/evaluate_camera_pose.py \
  --gt-dir test_20260814 \
  --reference-dir output/test_0824 \
  --prediction-dir output/test_symmetric_final_batch \
  --output-json output/test_symmetric_final_batch/evaluation_with_loo.json \
  --output-csv output/test_symmetric_final_batch/evaluation.csv
```

主指标是相机系 `grasp/tail/head` 三点的全局 RMSE；绕长轴 roll 不计入任务误差。测试覆盖实际尺寸 CAD 映射、抓取坐标系语义、深度反投影、对称 profile、相机系评估、PCA/ICP 回归对照和复核产物。

## 已知限制

- `configs/robot/cs_robot.yaml` 中的实时机器人位姿提供器尚未实现，当前必须显式传入 `--robot-pose`。
- 单固定视角、近圆形端面和严重遮挡仍可能使有向长轴欠约束；`status=ok` 表示最佳有限估计，不代表低误差保证。
- 当前 12 帧相机系人工真值只覆盖 `test_20260814`，上线前仍需扩大独立工况测试集，并继续检查 RGB 投影、交互 HTML 和红绿 PLY。
- 没有逐帧真实机器人位姿时，重用同一 `--robot-pose` 只能用于相机系配准复核，不能用于声称基座系绝对精度。

### 当前默认点云预处理（2026-11-07 回退）

按用户要求，单帧、批量及评估入口默认恢复 `none`：掩膜内缩5px → 有效深度0.1–1.0m → 反投影 → 4mm体素质心采样 → 配准。symmetric 分支仍关闭全局Z-MAD。此前 edge_clean 方法保留用于显式实验，不再默认启用。
`--save-ply` 仅导出配准点云；`--save-review` 导出配准对比及交互可视化；不生成完整清洁点云。原始 Scene 与 Coarse CAD 默认隐藏。
历史实验输出保留；最新基线验证位于 `output/camera_restored_baseline_20261107`。

Mask 可视化说明：`*_visible_mask.jpg` 与 `*_rgb_projection.jpg` 展示原始分割多边形。点云清理使用的深度有效像素掩码可能包含孔洞与缺口，不用于替代分割轮廓显示。2026-11-07 已修复两种掩码混用，并更新最新176帧的352张图；点云与位姿结果不变。
