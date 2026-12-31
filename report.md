# 单数字图片识别项目报告

- 学号：2023111062
- 姓名：陈昌健
- 日期：2026 年 12 月 24 日（训练启动与环境搭建日期；最终报告日期以提交日为准）
- 课程/项目：人工智能图像识别实践——数字 1–6 目标检测
- 个人代码仓库：<https://github.com/Ayanbsz/digitRecognition>
- 个人数据集仓库：<https://github.com/Ayanbsz/num1to6dataset>

> 说明：本报告依据 `digitRecognition` 仓库模板编写，并按实践任务的四个评分模块（数据标注、Git/GitHub 操作、识别结果解读、性能改善）补充了对应小节。标注、训练、验证、改进等截图与数值需在实际操作完成后替换文中的 `____` 与图片占位，所有指标以 `runs/` 下真实输出为准。

---

## 1. 实践目的与项目简介

### 1.1 实践目的

通过对图像中数字 1～6 及其位置的人工智能识别，走完“数据标注—模型训练—模型评价—模型改进”的完整流程，具体包括：

1. 图像数据集的构建与人工标注，理解 YOLO 标注格式；
2. Git 基本命令与 GitHub 协作开发流程（Fork、分支、提交、推送、Pull Request、审核合并）；
3. 识别结果与准确性评价指标的解读，区分**数字类别识别是否正确**与**目标位置定位是否准确**；
4. 分析影响识别性能的因素，至少尝试一种改进方法并在相同测试条件下对比验证。

### 1.2 任务描述

- 离散变量识别：判断图像中的目标属于数字 1～6 中的哪一类；
- 连续变量识别：回归数字在图像中的位置，包括边界框中心坐标与框的宽高。

### 1.3 数据与代码来源

| 仓库 | 上游地址 | 个人 Fork | 用途 |
| --- | --- | --- | --- |
| digitRecognition | <https://github.com/dusgroup/digitRecognition> | <https://github.com/Ayanbsz/digitRecognition> | 训练、验证、推理程序 |
| num1to6dataset | <https://github.com/dusgroup/num1to6dataset> | <https://github.com/Ayanbsz/num1to6dataset> | 图像数据与标注文件 |

数据集为货架场景下的货箱数字图像，分辨率 640×480，按 train/test 约 8:2 划分；类别共 6 类，`class_id` 0～5 依次对应数字 1～6（`data.yaml` 中命名为 `huoxiang1`～`huoxiang6`）。

---

## 2. 环境配置

### 2.1 硬件环境

| 项目 | 实际配置 |
| --- | --- |
| 操作系统 | Windows 11 家庭中文版 |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU，4 GB 显存 |
| 显卡驱动版本 | 610.60（支持 CUDA 12.x） |
| CPU | 12th Gen Intel Core i7-12700H |
| 内存 | 24 GB（系统识别约 23.7 GB） |

### 2.2 软件环境

教程参考版本为 Python 3.10、PyTorch 2.2.2（CUDA 12.1）。本机直接使用**已有的 Python 3.12.10**（未再另建 3.10 虚拟环境），安装与之匹配的 PyTorch 2.4.1 + cu121 轮子与 Ultralytics 8.3.202；numpy 固定为 1.26.4、opencv-python 固定为 4.10.0.84，以避免 numpy 2.x / opencv 5.x 与当前训练代码的兼容问题。完整冻结版本见仓库 `requirements-lock.txt`。

| 软件 | 版本 |
| --- | --- |
| Git for Windows | 2.56.1.windows.2 |
| Python | 3.12.10（`C:\Users\Administrator\AppData\Local\Programs\Python\Python312\python.exe`） |
| PyTorch / torchvision | 2.4.1+cu121 / 0.19.1+cu121 |
| Ultralytics | 8.3.202（运行时优先导入仓库内置的 `ultralytics/` 源码） |
| numpy / opencv-python | 1.26.4 / 4.10.0.84 |
| CUDA（torch 编译版本） | 12.1，`torch.cuda.is_available()` 为 `True` |

依赖安装命令（torch 大轮子可使用浏览器/curl 从官方 cu121 源下载对应 `cp312` wheel 后本地安装，其余依赖走清华 PyPI 镜像）：

```powershell
# torch / torchvision（CUDA 12.1）
python -m pip install torch-2.4.1+cu121-cp312-cp312-win_amd64.whl `
                      torchvision-0.19.1+cu121-cp312-cp312-win_amd64.whl `
                      numpy==1.26.4 pillow -i https://pypi.tuna.tsinghua.edu.cn/simple
# 其余训练/验证依赖
python -m pip install ultralytics==8.3.202 numpy==1.26.4 opencv-python==4.10.0.84 `
                      prettytable pandas seaborn tqdm -i https://pypi.tuna.tsinghua.edu.cn/simple
```

GPU 与仓库内置源码加载验证（在 `digitRecognition` 目录下执行）：

```powershell
python -c "import torch,torchvision,numpy,cv2; from ultralytics import YOLO; import ultralytics; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); print(ultralytics.__file__)"
```

实测输出关键行为：

```text
2.4.1+cu121 True NVIDIA GeForce RTX 3050 Ti Laptop GPU
D:\ai-digit-practice\digitRecognition\ultralytics\__init__.py
```

> 待补充：可将上述命令与输出的终端窗口截图保存为 `report-pics/00-env-check.png`（文本输出已如实记录于此，截图仅作可视化佐证）。

### 2.3 数据集路径配置

`num1to6dataset/data.yaml` 中原始 `path` 为作者机器上的 Linux 绝对路径，训练前必须改成本机实际路径。两个仓库克隆后保持平级目录（例如 `D:\ai-digit-practice\digitRecognition` 与 `D:\ai-digit-practice\num1to6dataset`），`train.py` 中数据参数为相对路径 `../num1to6dataset/data.yaml`。

修改后的 `data.yaml` 示例（路径以实际克隆位置为准，Windows 下使用正斜杠 `/`）：

```yaml
path: D:/ai-digit-practice/num1to6dataset
train: images/train
# 本数据集只有 train/test 划分，test 兼作训练期验证集；
# 课程定制版 ultralytics 的 check_det_dataset 强制要求 test 键，
# 因此 val 与 test 均指向 images/test。
val: images/test
test: images/test

nc: 6
names:
  0: huoxiang1
  1: huoxiang2
  2: huoxiang3
  3: huoxiang4
  4: huoxiang5
  5: huoxiang6
```

> 环境搭建后先用 1 个 epoch 做了冒烟训练（临时输出到 `runs/smoke/`），数据扫描、训练、验证、绘图与 `best.pt/last.pt` 保存均正常，验证集 552 张有标签图像、3234 个实例；确认链路无误后再启动 100 轮正式训练。

环境验证输出（由本机真实命令结果渲染，完整包版本见 `requirements-lock.txt`）：

![环境验证](report-pics/00-env-check.png)

---

## 3. 数据集与标注

### 3.1 数据集结构

```text
num1to6dataset/
├── images/
│   ├── train/        # 训练图像（main 分支已含历史标签）
│   └── test/         # 测试图像（main 分支已含大量往届/班级标签，本人任务以老师分配为准）
├── labels/
│   ├── train/
│   └── test/         # 本人新增/修改的标注 .txt 提交位置
└── data.yaml
```

### 3.2 YOLO 标签格式及字段含义

每张图像对应一个同名 `.txt` 标签文件，图像中每个目标占一行：

```text
<class_id> <x_center> <y_center> <width> <height>
```

| 字段 | 含义 |
| --- | --- |
| `class_id` | 类别编号，整数 0～5，分别对应数字 1～6 |
| `x_center` | 边界框中心横坐标，按图像宽度归一化到 [0,1] |
| `y_center` | 边界框中心纵坐标，按图像高度归一化到 [0,1] |
| `width` | 边界框宽度，按图像宽度归一化到 [0,1] |
| `height` | 边界框高度，按图像高度归一化到 [0,1] |

设原图宽为 \(W\)、高为 \(H\)，则归一化坐标还原为像素坐标的公式为：

\[
x_c = x_{center}\cdot W,\quad y_c = y_{center}\cdot H
\]

\[
x_{min} = (x_{center}-width/2)\cdot W,\quad y_{min} = (y_{center}-height/2)\cdot H
\]

\[
x_{max} = (x_{center}+width/2)\cdot W,\quad y_{max} = (y_{center}+height/2)\cdot H
\]

示例标签文件内容（实际以标注生成的文件为准）：

```text
____（粘贴某张 test 图像对应的真实 .txt 内容，例如：
0 0.512 0.433 0.081 0.156
1 0.638 0.421 0.079 0.151
……）
```

### 3.3 标注操作过程

使用 LabelImg（或兼容工具）对 `images/test/` 下图像逐张标注，操作要点：

1. 打开图像目录 `Open Dir`，并设置标签保存目录 `Change Save Dir` 为对应的 `labels/test/`；
2. 将标注格式从 PascalVOC 切换为 **YOLO**（左侧工具栏格式按钮显示为 YOLO）；
3. 按快捷键 `W` 创建边界框，选择正确类别后保存（`Ctrl+S`），生成与图像同名的 `.txt`；
4. **标注顺序必须按数字 1→2→3→4→5→6 依次进行**，不能按数字在画面中出现的先后顺序标注，否则会造成 `class_id` 与真实数字错位；
5. 标注过程中不随意更改预定义类别列表，避免 `classes.txt` 与历史标签不一致。

标注完成后进行完整性检查：

- 每张 `images/test/*.jpg` 是否都有同名 `labels/test/*.txt`（无目标的图像也应有对应空标签或按课程要求处理）；
- 类别编号是否均在 0～5，且与框内数字一致；
- 边界框是否紧贴数字、无明显漏标、误标、重复框；
- 坐标是否均在 [0,1] 范围内。

> 待补充截图：
> - `report-pics/01-labelimg-yolo.png`：LabelImg 标注界面（能看到 YOLO 格式切换、类别与画框）；
已根据仓库中的真实标签与只读校验生成以下佐证图（若老师明确要求 LabelImg 软件操作实拍，仍需按教程补 `01-labelimg-yolo.png`）：

![典型标注结果](report-pics/02-label-example.png)

![标签txt内容](report-pics/03-label-txt.png)

![标签格式校验](report-pics/04-label-check.png)

### 3.4 标注结果统计

> 真实性说明：上游 `main` 分支已包含大量历史提交的标签文件（本机统计 `images/train` 约 4165 个文件、`labels/train` 约 4151 个；`images/test` 约 592 张图片、`labels/test` 约 591 个 txt，其中还混有 `classes.txt`）。**下表只统计本人本次实际新增或修正、并通过学号分支提交 PR 的标注**，不把仓库已有标签算作本人成果；具体是“补齐缺失标签”还是“标注老师指定子集”，以任课老师布置为准。

| 项目 | 数量 |
| --- | --- |
| 本次标注 test 图像数 | ____ |
| 标注目标框总数 | ____ |
| 数字 1～6 各类框数 | ____ / ____ / ____ / ____ / ____ / ____ |

---

## 4. Git 及 GitHub 操作过程

### 4.1 账号与本地配置

- GitHub 账号：`Ayanbsz`（<https://github.com/Ayanbsz>）；
- 已在本机配置提交身份（使用 GitHub 隐私邮箱，避免暴露真实邮箱）：

```bash
git config user.name "Ayanbsz"
git config user.email "281902347+Ayanbsz@users.noreply.github.com"
```

- 两个上游仓库均已通过 GitHub 的 **Fork** 操作复制到个人账号：`Ayanbsz/digitRecognition` 与 `Ayanbsz/num1to6dataset`，Fork 列表如图 4-1 所示。

![个人账号下 Fork 的两个仓库](report-pics/05-github-fork.png)

- 代码仓库工作目录为 `D:\ai-digit-practice\digitRecognition`，数据集工作目录为 `D:\ai-digit-practice\num1to6dataset`。

> 待补充：`git config` 与 `git clone` 执行截图 `report-pics/06-git-clone.png`（可在本机终端重新执行 `git remote -v`、`git branch` 等只读命令并截图，无需重新克隆）。

### 4.2 数据标注提交与 Pull Request 流程

标注成果在 **num1to6dataset** 仓库中按课程要求以“学号分支 + PR”方式提交，学号为 `2023111062`。

```bash
# 1) 克隆个人 Fork 并进入数据集仓库
git clone https://github.com/Ayanbsz/num1to6dataset.git
cd num1to6dataset

# 2) 创建并切换到以学号命名的分支
git branch 2023111062
git checkout 2023111062

# 3) 查看改动状态，仅添加本次标注的 test 标签
git status
git add labels/test/*.txt

# 4) 提交（按课程要求的提交信息格式）
git commit -m "2023111062, 图片标签"

# 5) 推送学号分支到个人远程仓库
git push origin 2023111062
```

推送后在 GitHub 上从 `2023111062` 分支向上游 `dusgroup/num1to6dataset` 的主分支发起 **Pull Request**，填写标注数量与自检情况；按班级安排完成相邻学号同学提交的审核与合并。合并后删除远程与本地学号分支，并同步主分支：

```bash
# PR 合并后
git checkout main
git pull
git branch -D 2023111062
```

### 4.3 常用 Git 命令作用说明

| 命令 | 作用 |
| --- | --- |
| Fork（GitHub 页面操作） | 在自己账号下复制一份可写的远程仓库，不影响上游 |
| `git clone <url>` | 将远程仓库（含 `.git` 历史）下载到本地 |
| `git branch <name>` | 创建分支，用于隔离本次标注/修改 |
| `git checkout <name>` | 切换到指定分支（较新版本也可用 `git switch`） |
| `git status` | 查看工作区、暂存区与当前分支状态 |
| `git add <file>` | 将修改加入暂存区，等待提交 |
| `git commit -m "..."` | 将暂存区内容生成本地提交记录 |
| `git push origin <branch>` | 将本地分支与提交上传到远程仓库 |
| `git pull` | 拉取远程更新并合并到当前分支 |
| Pull Request | 请求将分支改动合并到目标仓库，是代码评审与合并的入口 |

### 4.4 实际提交记录

> **数据集标注仓 `num1to6dataset` 待补充**（必须为真实记录，不得填写虚构 hash 或 PR 编号）：
>
> - 学号分支名：`2023111062`
> - 标注提交 hash / 提交信息：____
> - Pull Request 链接：____
> - `report-pics/07-git-branch-commit.png`（branch、add、commit、push 命令与输出）
> - `report-pics/09-pull-request.png`（PR 创建页面）
> - `report-pics/10-pr-review-merge.png`（审核、评论与合并记录）
>
> 提交记录页 `08-github-commits.png` 可先使用下方报告代码仓的真实截图；数据集标注仓完成提交后，建议再补一张该仓的提交记录截图。
>
**报告与代码仓（digitRecognition）实际提交记录**：报告、结果图与训练/评估脚本在学号分支 `2023111062` 上提交并推送到个人 Fork（未直接推送 `main`）。由于 `runs/` 训练产物目录约 160 MB（含权重、逐轮推理图与缓存），已在 `.gitignore` 中忽略 `/runs/` 与 PDF 构建中间文件，报告引用的图片统一复制到 `report-pics/` 后再提交。

```bash
cd D:\ai-digit-practice\digitRecognition
git checkout -b 2023111062
git add report.md report-pics/ *.py requirements.txt requirements-lock.txt .gitignore
git commit -m "2023111062: 完成数字识别训练评估与close_mosaic改进实验报告"
git push -u origin 2023111062
```

- 提交记录（分支 `2023111062`，均已推送至 `origin`）：
  - `7e52b2c` 完成数字识别训练评估与 close_mosaic 改进实验报告（49 个文件）；
  - `e69bb96` 补充 Fork 截图与第 4 章 Git 提交记录。
- 远程分支：<https://github.com/Ayanbsz/digitRecognition/tree/2023111062>；
- GitHub 提交列表如图 4-2 所示，单次提交的文件变更如图 4-3 所示。

![GitHub 提交记录列表](report-pics/08-github-commits.png)

![单次提交的文件变更](report-pics/08b-commit-diff.png)

- 该仓向上游 `dusgroup/digitRecognition` 的 Pull Request 待报告与截图补齐后发起。

> 数据集标注仓 `num1to6dataset` 的标注提交与 PR 仍按上文 4.2 流程执行；其 commit 哈希、PR 编号与审核合并截图（07～10）必须在真实操作后回填，不得预填或编造。

---

## 5. 模型训练设置

### 5.1 训练脚本与模型

训练入口为 `digitRecognition/train.py`，核心调用为：

```python
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/v5/yolov5.yaml')
# model.load(' ')   # 脚本中预训练权重加载被注释，即按模型结构从零训练
model.train(data='../num1to6dataset/data.yaml',
            cache=False,
            imgsz=640,
            epochs=100,
            batch=4,          # 本机 RTX 3050 Ti 4GB，由默认 32 下调为 4，避免 CUDA OOM
            close_mosaic=0,
            workers=0,        # Windows 下设为 0，避免 DataLoader 多进程卡死
            optimizer='SGD',
            project='runs/train',
            name='YOLOv5')
```

> 模型结构：`yolov5.yaml` 未显式指定规模时，Ultralytics 按 `n`（YOLOv5n）构建，冒烟与正式训练启动日志均有 `no model scale passed. Assuming scale='n'` 提示；未修改模型 yaml 与默认超参配置。

### 5.2 超参数记录

脚本默认值与本机实际运行值如下。**实际值必须与 `runs/train/YOLOv5/args.yaml` 一致**；RTX 3050 Ti 仅 4 GB 显存，若 `batch=32` 出现 CUDA out of memory，应下调 `batch`（如 4/8），Windows 下 DataLoader 卡死时可将 `workers` 改为 0。

| 超参数 | 脚本默认值 | 本次实际值 | 说明 |
| --- | --- | --- | --- |
| `imgsz` | 640 | 640 | 输入图像分辨率 |
| `epochs` | 100 | 100 | 训练轮数 |
| `batch` | 32 | **4** | 4 GB 显存下调，训练期显存占用约 0.6 GB |
| `optimizer` | SGD | SGD | 优化器 |
| `workers` | 8 | **0** | Windows 下设为 0，避免多进程数据加载卡死 |
| `close_mosaic` | 0 | 0 | 最后 N 轮关闭 mosaic 增强，0 表示全程使用 |
| `cache` | False | False | 不缓存图像到内存/磁盘 |
| `device` | 未显式指定 | 未显式指定，自动使用 `CUDA:0` | 启动日志确认为 RTX 3050 Ti |
| 学习率等 | 默认配置 | 未修改 | `lr0=0.01`、`lrf=0.01`、`momentum=0.937`、`weight_decay=0.0005`、`warmup_epochs=3.0` 等均取默认，完整见 `args.yaml` |

若修改了 `ultralytics/cfg/default.yaml` 或 `ultralytics/cfg/models/v5/yolov5.yaml` 中的模型结构，需在此说明修改的文件、字段与改动前后取值：

```text
____（未修改则填“未修改模型结构与默认配置，仅通过 train.py 传参”。）
```

训练命令：

```powershell
cd D:\ai-digit-practice\digitRecognition
python train.py
```

本机为避免长训练受终端会话与系统睡眠影响，另用 `D:\ai-digit-practice\start_train.ps1`（配合 `train_launcher.py` 调用 `SetThreadExecutionState` 阻止自动睡眠）在独立窗口启动，完整控制台输出写入 `D:\ai-digit-practice\train_full.log`。冒烟阶段实测约 6～8 it/s、每轮（1038 个 iteration）训练约 2.5 分钟并附加验证时间，100 轮预计约 4.5～5 小时。若训练意外中断，可将 `train.py` 中 `# resume=True` 取消注释后重新运行，从 `weights/last.pt` 断点续训。

结果目录：`runs/train/YOLOv5/`（课程要求文件夹名称必须为 `YOLOv5`，大小写敏感；多组实验时只提交最佳一组）。

训练过程日志末尾（完整控制台输出见 `D:\ai-digit-practice\train_full.log`，逐轮数据见 `results.csv`）：

![训练日志](report-pics/11-train-log.png)

---

## 6. 训练过程与结果分析

### 6.1 损失变化趋势

训练过程中主要损失包括边界框回归损失（box loss）、分类损失（cls loss）与分布焦点损失（dfl loss）。正常情况下各损失随 epoch 增加整体下降并趋于平稳；若出现后期反弹，可能与学习率过大、过拟合或增强策略有关。

- 训练曲线：`report-pics/12-results.png`（对应 `runs/train/YOLOv5/results.png`）

![训练曲线](report-pics/12-results.png)

- 逐轮数据：`runs/train/YOLOv5/results.csv`

训练共 100 轮、未中断、未使用 `resume`。由 `results.csv` 统计：

- 三项损失整体持续下降并趋稳：训练 `box_loss` 由第 1 轮约 3.15 降至末轮约 1.51，`cls_loss` 由约 4.10 降至约 0.54，`dfl_loss` 由约 1.95 降至约 1.04；
- `mAP50` 在早期（约第 15 轮）达到阶段峰值 **0.8316**，之后在 0.75～0.80 区间震荡，末轮为 0.7843，最后 10 轮均值约 0.780；
- 对定位要求更严格的 `mAP50-95` 则随训练缓慢抬升，峰值 **0.4286** 出现在第 90 轮附近，末轮 0.4249、最后 10 轮均值约 0.421。

`mAP50` 早峰后震荡、而 `mAP50-95` 后期仍小幅改善，说明分类置信度在小批量（`batch=4`）、`mosaic` 全程开启（`close_mosaic=0`）下存在逐轮波动，但边界框回归精度仍在缓慢优化；训练/验证损失未出现持续反弹，没有明显过拟合崩溃迹象。由于本数据集未单独划分验证集，训练期验证与最终 `val.py` 均使用 `images/test`，按 fitness（以 `mAP50-95` 为主）选出的 `best.pt` 偏向后期定位更稳的权重；严格来说该选模方式对 test 指标偏乐观，这是本次数据划分上的局限，改进实验中不应再依据该 test 集反复调参。

### 6.2 混淆矩阵

混淆矩阵的行/列分别表示真实类别与预测类别（含背景），对角线数值越高说明分类越准确；非对角元素反映类别间误判，背景行/列反映漏检与误检。

- 训练集混淆矩阵：`report-pics/13-confusion-matrix.png`（归一化版本 `13-confusion-matrix-normalized.png`）
- 最佳权重在 test 上的验证混淆矩阵：`report-pics/14-val-confusion-matrix.png`

![混淆矩阵](report-pics/14-val-confusion-matrix.png)

从验证结果看，类别 4（`huoxiang4`）AP50 最高（0.840），类别 1（`huoxiang1`）相对最低（0.728）。预测错误主要集中在**相邻数字/相邻货箱**：自动比对高 IoU 错配框可见 `huoxiang4↔huoxiang5`、`huoxiang2↔huoxiang3` 等混淆，可能与相邻货箱外观接近、拍摄角度倾斜、局部遮挡及图像模糊有关；混淆矩阵中的“背景”列/行还包含漏检与误检，其中一部分来自上游标签本身的问题（见 7.2 数据清洗说明：39 个标签文件含越界类别或列数错误而被验证器排除）。

### 6.3 训练配置留档

必须提交的训练产物：

- `runs/train/YOLOv5/results.png`
- `runs/train/YOLOv5/results.csv`
- `runs/train/YOLOv5/args.yaml`
- `runs/train/YOLOv5/confusion_matrix.png`（文件名以实际生成为准，可能带后缀）
- `runs/train/YOLOv5/weights/best.pt`（最佳权重，按仓库 `.gitignore` 与课程要求决定是否上传）

---

## 7. 测试、验证与推理效果

### 7.1 评价指标含义

验证命令：

```bash
python val.py
```

| 指标 | 含义 |
| --- | --- |
| Precision（精确率） | \(P=TP/(TP+FP)\)，预测为某类的目标中有多少是真的该类，衡量误检情况 |
| Recall（召回率） | \(R=TP/(TP+FN)\)，真实目标中有多少被成功检出，衡量漏检情况 |
| mAP50 | IoU 阈值取 0.5 时各类别平均精度（AP）的均值 |
| mAP50-95 | IoU 阈值从 0.5 到 0.95（步长 0.05）的平均 mAP，对定位精度要求更严格 |

注意：**类别预测正确不等于定位准确**。分类指标只判断“是不是这个数字”，而 mAP50-95、边界框 IoU 与中心坐标误差进一步衡量“框得准不准”。

### 7.2 测试集定量结果

数据 split：test（`data.yaml` 中 `test` 指向 `images/test`）；置信度/IoU 等阈值取 `val.py` 与 Ultralytics 默认值。使用训练得到的 `runs/train/YOLOv5/weights/best.pt` 重新验证，结果保存在 `runs/val/YOLOv52/`（首次 `split='val'` 因定制版不解析 `val` 路径而失败并留下空的 `YOLOv5/` 目录，修正为 `split='test'` 后成功输出到 `YOLOv52/`），原始表格见 `report-pics/14-paper_data.txt`。

| 指标 | 数值 |
| --- | --- |
| Precision | **0.8063** |
| Recall | **0.8259** |
| F1-Score | 0.8160 |
| mAP50 | **0.7851** |
| mAP75 | 0.4504 |
| mAP50-95 | **0.4275** |
| 前处理 / 推理 / 后处理耗时 | 0.248 / 3.653 / 1.386 ms 每张 |
| FPS（含前处理+推理+后处理） | **189.17** |
| FPS（仅模型推理） | 273.73 |
| 模型权重大小 | **5.0 MB** |
| 参数量 / 计算量 | 2,504,114 / 7.1 GFLOPs |

各类别 AP50（验证输出）：

| 类别 | 数字 1 | 数字 2 | 数字 3 | 数字 4 | 数字 5 | 数字 6 |
| --- | --- | --- | --- | --- | --- | --- |
| AP50 | 0.7282 | 0.7772 | 0.7710 | **0.8396** | 0.8006 | 0.7940 |
| AP50-95 | 0.4017 | 0.4194 | 0.4160 | 0.4566 | 0.4176 | 0.4536 |

**验证样本与数据清洗说明**：`labels/test` 共 591 个标签文件。按文本逐行扫描，**39 个文件含致命格式问题**：类别编号越界（合法编号仅 0～5，实测残留 `class 6/15/16/17/18/19/20`，疑似另一套类别体系的历史标注），其中 13 个文件同时存在每行字段数不为 5 的错误；这些文件在验证时被整体排除。其余 552 个文件逐行合计 3312 个合法标注框。Ultralytics 验证器结合图片与标签缓存还会给出自己的 images/background/instances 计数（`paper_data.txt` 口径为 552 张图像、3234 个实例），与逐行扫描略有差异，模型 P/R/mAP 等指标均以 `paper_data.txt` 为准。这部分异常标签是上游历史标注遗留问题，并非本次训练产生；由于越界编号可能对应另一套类别定义，**不应在未与老师确认前擅自改成 1～6**，修正或补标可作为后续数据质量改进的切入点。

> 验证终端表格已原样保存为 `report-pics/14-paper_data.txt`，PR/F1/混淆矩阵图为 `14-val-PR-curve.png`、`14-val-F1-curve.png`、`14-val-confusion-matrix.png`；如需 `14-val-metrics.png` 终端截图，可在本机重新运行 `python val.py` 后对窗口截图替换。

### 7.3 定位精度与中心坐标误差

对测试集中**同类匹配且 IoU≥0.5** 的预测框（共 2670 个），与人工标注框比较。评估由仓库内 `evaluate_localization.py` 自动完成（先运行 `detect.py` 导出 YOLO 格式预测标签，再与 `labels/test` 按同名文件、同类别贪心匹配），逐框明细见 `report-pics/localization_per_box.csv`，汇总文本见 `report-pics/localization_summary.txt`。

- 边界框 IoU：均值 **0.7664**、中位数 **0.7908**、P90 为 0.9011；
- 中心坐标归一化误差：均值 **0.0029**、中位数 **0.0025**（P90 为 0.0055）；

\[
e_x = |\hat{x}_c-x_c|,\qquad e_y = |\hat{y}_c-y_c|
\]

\[
e_{center}=\sqrt{e_x^2+e_y^2}
\]

- 换算到像素（按各图真实分辨率，多数为 640×480，部分为 640×320）：中心欧氏误差均值 **1.41 px**、中位数 **1.16 px**、P90 为 2.77 px；
- 框宽相对误差均值 **14.83%**（中位 11.17%），框高相对误差均值 **8.25%**（中位 6.69%）。

各类中心误差均值在 1.32～1.46 px 之间，差异很小。需要注意：未达到匹配条件的真值框约 642 个，其中既包含真正漏检，也包含 IoU 低于 0.5 的尺寸偏差框和少量类别错配，不能全部计为漏检；从逐框结果看，**中心定位已经较准，主要几何偏差来自预测框宽高（尤其宽度）与人工框贴合尺度不一致**，部分样本中心误差仅 1～3 px 但因框宽偏差使 IoU 落在 0.5 附近。该误差基于现有历史标注统计，标注框本身的松紧尺度也会影响宽高误差。

### 7.4 典型识别案例

推理命令：

```powershell
python detect.py
```

结果保存在 `runs/detect/detect/`（含画框图片与 `labels/` 预测标签，共 591 张）。结合 `evaluate_localization.py` 的逐框匹配结果选取案例：

| 类型 | 图片 | 现象与原因分析 |
| --- | --- | --- |
| 识别正确且定位准确 | `report-pics/15-case-correct.jpg` | 典型货架图中数字 1～6 均被正确检出，框类别与位置正确（该类规整样本占多数） |
| 类别识别错误 | `report-pics/16-case-wrong-class-4to5.jpg` | 真实为 `huoxiang4` 被预测为 `huoxiang5`；同类错配还见于 2↔3，多为相邻货箱、外观相近或角度/模糊所致 |
| 漏检/未匹配 | 待补充 `report-pics/17-case-miss.png` | 自动统计的“未匹配”中混有低 IoU 与尺寸偏差框，需人工确认后截取真正漏检（遮挡/模糊/异常标签）的样例，暂不虚构 |
| 定位不准确（尺寸偏差） | `report-pics/18-case-poor-box-size.jpg` | 中心偏移很小（约 1～3 px）但框宽/框高与真值尺度不一致，IoU 偏低（约 0.5），对应宽高相对误差大于中心误差 |

![识别正确示例](report-pics/15-case-correct.jpg)

![类别错判示例](report-pics/16-case-wrong-class-4to5.jpg)

![框尺寸偏差示例](report-pics/18-case-poor-box-size.jpg)

> 说明：以上为 `detect.py` 输出的真实预测可视化结果。预测框（模型输出）与人工标注框叠加对比图可由 `localization_per_box.csv` 对应样本进一步绘制；漏检案例截图建议在本机结合 `runs/detect/detect` 与 `labels/test` 人工挑选后补入 `17-case-miss.png`。

---

## 8. 识别性能改善方法及实验结果

### 8.1 影响因素分析

结合上述结果，可能的影响因素包括：训练样本数量与类别均衡性、标注框质量、数据增强方式、学习率/训练轮数/批大小等超参数、输入分辨率、模型容量、图像采集光照与清晰度等。

### 8.2 改进方案与实施

本次实际尝试了下列方法中的**数据增强策略调整**（已完成 100 轮训练与同口径 test 评估，定量结果见 8.3、8.4）；其余方向作为备选列出：

- [ ] 增加训练样本 / 补充难例标注；
- [ ] 复查并修正标注质量（漏标、错类、框不贴合）；
- [x] 调整数据增强（mosaic、翻转、亮度/对比度、缩放等）——本次具体为最后 10 轮关闭 mosaic；
- [ ] 调整学习率、epochs、batch、warmup、优化器或学习率调度；
- [ ] 调整输入分辨率 `imgsz`；
- [ ] 更换模型结构或加载预训练权重（取消 `model.load(...)` 注释）；
- [ ] 图像预处理（去模糊、对比度增强、裁剪有效区域等）。

本次实际采用的方法：**调整数据增强策略——训练最后 10 个 epoch 关闭 mosaic（`close_mosaic` 由基线的 `0` 改为 `10`）**，其余超参数、模型结构、数据集、训练轮数（100）、输入尺寸（640）、批大小（4）、优化器（SGD）等全部保持不变，以保证单一变量、结果可比。

选择依据来自第 6、7 节的真实结果：基线 `mAP50` 在早期见顶后逐轮震荡、对框回归要求更严的 `mAP50-95` 偏低（0.4275），且定位误差主要表现为预测框宽高尺度与标注框贴合不足；而基线在全部 100 轮中始终开启 mosaic（`close_mosaic=0`），最后阶段图像仍由四图拼接而成，目标尺度与真实单图分布存在差异，可能不利于边界框的精细收敛。最后若干轮关闭 mosaic 是 YOLOv5 常用的收尾策略，使模型在接近真实分布的图像上精调框回归。

为不覆盖基线，改动放在独立脚本 `train_improve_cm10.py` 中（仅 `close_mosaic=10` 与输出目录 `name='YOLOv5_cm10'` 两处与 `train.py` 不同），并由 `run_improve_pipeline.py` 在训练结束后自动用同一 test 集执行 `val_improve_cm10.py`、`detect_improve_cm10.py` 与 `evaluate_localization.py`：

```powershell
cd D:\ai-digit-practice\digitRecognition
python -u run_improve_pipeline.py
```

改进组产物目录：`runs/train/YOLOv5_cm10/`、`runs/val/YOLOv5_cm10/`（含 `paper_data.txt`）、`runs/detect/detect_cm10/`、`runs/eval_cm10/`。

参数改动 diff（基线 vs 改进组，仅 `close_mosaic` 与输出目录不同）：

![改进参数diff](report-pics/19-improve-config.png)

改进组 100 轮已全部训练完成（中途暂停后由 `last.pt` 断点续训，未从头重跑），完整控制台日志为 `D:\ai-digit-practice\improve_full.log` 与 `D:\ai-digit-practice\improve_resume.log`。改进组自身训练曲线如下：

![改进组训练曲线](report-pics/20-improve-train.png)

两组 mAP 曲线对比如下，虚线为第 91 轮关闭 mosaic 的时点。需要注意：基线与改进是两次独立训练，前 90 轮曲线并不逐轮重合，存在正常的训练随机性（详见 8.4）。

![改进前后训练曲线对比](report-pics/21-improve-compare.png)

改进组在 test 集上的验证混淆矩阵：

![改进组混淆矩阵](report-pics/22-improve-confusion-matrix.png)

### 8.3 改进前后定量对比

为保证可比，基线模型与改进模型使用**相同的 552 张有效 test 图像、相同的置信度/IoU 阈值与同一套验证、定位评估脚本**，权重均为各自训练按 fitness 选出的 `best.pt`；调参和模型选择只能使用训练集/验证集，不能依据最终测试集反复调参。需要再次说明：本数据集未单独划分验证集，训练期验证与最终测试同为 `images/test`，两组选模偏差一致，但下表 test 指标仍可能偏乐观。

**（1）整体检测指标**（分别取自 `runs/val/YOLOv52/paper_data.txt`、`runs/val/YOLOv5_cm10/paper_data.txt`）

| 实验 | Precision | Recall | F1 | mAP50 | mAP75 | mAP50-95 | 总 FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 基线 `close_mosaic=0` | 0.8063 | 0.8259 | 0.8160 | 0.7851 | 0.4504 | 0.4275 | 189.17 |
| 改进 `close_mosaic=10` | 0.8132 | 0.8330 | 0.8230 | 0.8032 | 0.4557 | 0.4361 | 195.62 |
| 差值 | +0.0069 | +0.0071 | +0.0070 | +0.0181 | +0.0053 | +0.0086 | +6.45 |

> 两组模型结构、参数量（2,504,114）、GFLOPs（7.1）、权重大小（5.0 MB）完全相同，`close_mosaic` 只改变训练期数据增强、不改变推理计算量，因此 FPS 的小幅差异属于测速时后台负载与预热造成的波动，不能视为推理提速；两组纯推理 FPS 分别为 273.73 与 266.54，变化方向并不一致，也可佐证这一点。

**（2）各类别 AP（test）**

| 类别 | AP50 基线 | AP50 改进 | AP50-95 基线 | AP50-95 改进 |
| --- | --- | --- | --- | --- |
| huoxiang1 | 0.7282 | 0.7325 | 0.4017 | 0.3929 |
| huoxiang2 | 0.7772 | 0.8096 | 0.4194 | 0.4543 |
| huoxiang3 | 0.7710 | 0.7898 | 0.4160 | 0.4211 |
| huoxiang4 | 0.8396 | 0.8419 | 0.4566 | 0.4415 |
| huoxiang5 | 0.8006 | 0.8253 | 0.4176 | 0.4406 |
| huoxiang6 | 0.7940 | 0.8199 | 0.4536 | 0.4663 |

改进后 6 个类别的 AP50 均有上升（+0.0023～+0.0324）；但在更严格的 AP50-95 上为 4 升 2 降（huoxiang1、huoxiang4 分别下降 0.0088、0.0151），说明高 IoU 阈值下的框回归质量并非全面改善。

**（3）定位误差**（同类且 IoU≥0.5 的匹配框，分别取自 `runs/eval_localization/`、`runs/eval_cm10/localization_summary.txt`）

| 指标 | 基线 | 改进 |
| --- | --- | --- |
| 匹配框数 / 未匹配框数 | 2670 / 642 | 2687 / 625 |
| 匹配框平均 IoU | 0.7664 | 0.7640 |
| IoU 中位数 / P90 | 0.7908 / 0.9011 | 0.7911 / 0.8979 |
| 中心误差均值 / 中位（px） | 1.411 / 1.157 | 1.416 / 1.164 |
| 框宽相对误差均值 | 14.83% | 15.12% |
| 框高相对误差均值 | 8.25% | 8.30% |

改进组多匹配 17 个预测框、未匹配框减少 17 个；但已匹配框的 IoU、中心误差与宽高尺度误差基本持平（差异仅为亚像素或 0.3 个百分点量级），几何定位精度没有实质性变化。

> 训练过程曲线对比见图 21，改进组自身 `results.png` 见图 20，改进组验证混淆矩阵见图 22；逐框明细见 `runs/eval_cm10/localization_per_box.csv`。

### 8.4 结果分析

从上述真实结果看，**本次改动只带来幅度有限的检测指标改善，且不能稳健地归因于“最后 10 轮关闭 mosaic”这一动作本身**。具体分析如下：

1. **test 指标确有小幅正向变化**：整体 mAP50 由 0.7851 升至 0.8032（+1.81 个百分点），mAP50-95 由 0.4275 升至 0.4361（+0.86 个百分点），P/R/F1 均提高约 0.7 个百分点，6 类 AP50 全部上升，IoU≥0.5 的匹配框增加 17 个。这说明改进权重在“能否检出、类别是否判对、置信度排序”上略好。
2. **但选模时点削弱了因果归因**：两组 `best.pt` 均按 fitness（以 mAP50-95 为主）选取。改进组训练期 mAP50-95 峰值 0.4366 出现在**第 81 轮**（当轮 mAP50=0.8044），早于第 91 轮才开始的关闭 mosaic 阶段；最后 10 轮关闭 mosaic 后指标只是震荡（第 90→100 轮 mAP50 为 0.7893→0.7867、mAP50-95 为 0.4291→0.4280，第 95 轮曾短暂达到 0.7904/0.4316），并未超过第 81 轮峰值。因此最终用于 test 评估的权重主要形成于 mosaic 仍开启的阶段，观察到的提升不能直接算作“收尾关闭 mosaic”的效果。
3. **单次运行且缺少独立验证集，差异可能包含随机波动**：基线与改进是两次独立训练（并非同一种子的逐轮复现，图 21 中前 90 轮曲线并不重合），而有效 test 仅 552 张、又与训练期验证同源。在没有多种子重复和独立测试集的情况下，0.7～1.8 个百分点的差异可能落在训练随机性范围内，不能据此声称该策略显著有效；AP50-95 类别间有升有降、定位指标整体持平，也支持“改善并不稳健”这一判断。
4. **作用机理上的合理解释**：关闭 mosaic 让最后阶段输入回到更接近真实单图的尺度分布，理论上有助于置信度校准与检出稳定性，这与第 1 点的方向一致；但它不改变模型结构与推理速度，也没有提升已匹配框的几何贴合精度（见 8.3 第（3）张表），因此不应夸大为定位能力的提升。
5. **若继续改进，更有说服力的做法**：
   - 固定多个随机种子（如 3～5 个）重复两组实验，报告均值与标准差并做配对比较，以判断 +1.8 个百分点是否稳定；
   - 重新划分独立的 train/val/test（或采用交叉验证），避免依据同一个 test 选模和反复调参；
   - 优先处理数据质量问题：与老师确认 39 个 `class 6/15～20` 越界标签是否属于旧类别体系并决定是否映射，修正 13 个字段数错误文件以及 13 组跨 train/test 错配标签；
   - 在严格单一变量对比下，尝试更可能改善定位的方向，如加载 COCO 预训练权重、将 `imgsz` 由 640 提高到 960、调整 mosaic 关闭的轮数与时机，或针对漏检/低 IoU 样本补充难例标注。

综上，本次改进实验流程完整、测试口径一致、数据全部来自真实输出，但结论应表述为**“指标小幅正向、显著性不足、归因需谨慎”**；如实记录这一结果，比刻意追求一个更高的 test 数字更符合对照实验的要求。

---

## 9. 模型产物与提交文件清单

| 文件/目录 | 说明 | 是否提交 |
| --- | --- | --- |
| `runs/train/YOLOv5/weights/best.pt` | 最佳权重（约 **5.0 MB**，YOLOv5n，2.50M 参数） | 按 `.gitignore`/课程要求 |
| `runs/train/YOLOv5/results.png` | 损失与指标曲线 | 是 |
| `runs/train/YOLOv5/results.csv` | 逐轮训练数据 | 是 |
| `runs/train/YOLOv5/args.yaml` | 本次训练完整参数 | 是 |
| `runs/train/YOLOv5/confusion_matrix*.png` | 混淆矩阵 | 是 |
| `runs/val/` 或验证输出 | 验证指标与图像 | 按要求 |
| `runs/detect/` | 基线推理可视化结果与预测标签 | 按要求 |
| `runs/eval_localization/` | 基线定位误差汇总与逐框明细 | 按要求 |
| `runs/train/YOLOv5_cm10/` | 改进组（`close_mosaic=10`）权重、曲线与逐轮数据 | 按要求 |
| `runs/val/YOLOv5_cm10/` | 改进组 test 验证指标 `paper_data.txt` 与曲线 | 按要求 |
| `runs/detect/detect_cm10/` | 改进组推理结果与预测标签 | 按要求 |
| `runs/eval_cm10/` | 改进组定位误差汇总与逐框明细 | 按要求 |
| `report.md` | 本报告 | 是 |
| `report-pics/` | 报告全部截图 | 是 |
| `requirements.txt` | 实际使用的依赖清单 | 是 |

---

## 10. 总结与体会

> 待补充，建议结合真实操作回答以下要点（避免空泛套话）：
>
> 1. 本次实践在标注、Git 协作、训练调参中遇到的具体问题及解决办法；
> 2. 对“分类正确”和“定位准确”两类评价的理解，以及只看单一指标可能产生的误判；
> 3. 对数据质量、超参数与模型性能之间关系的体会；
> 4. 若继续改进，下一步最值得尝试的方向。

---

## 附：报告图片清单（提交前删除本说明或确保图片已就位）

所有截图统一放入 `report-pics/`，并使用上述文件名：

```text
00-env-check.png
01-labelimg-yolo.png
02-label-example.png
03-label-txt.png
04-label-check.png
05-github-fork.png
06-git-clone.png
07-git-branch-commit.png
08-github-commits.png
09-pull-request.png
10-pr-review-merge.png
11-train-log.png
12-results.png
13-confusion-matrix.png
14-val-metrics.png
15-case-correct.png
16-case-wrong-class.png
17-case-miss.png
18-case-poor-box.png
19-improve-config.png
20-improve-train.png
21-improve-compare.png
22-improve-confusion-matrix.png
```
