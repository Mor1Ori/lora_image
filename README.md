# 画境 · LoRA 图像生成与评测工作台

画境是一个在本机运行的文生图工作台。输入一句画面描述，就能并排查看基础模型和加载 LoRA 后的两张图。拖动分界线可以检查局部变化，切换到热图可以定位差异，再通过图文相似度和匿名盲评判断画面是否保留了原意。

前端使用 Vue 3、TypeScript 和 Element Plus。FastAPI 接收任务，SQLite 保存参数和状态，独立的 GPU 进程依次执行生成任务。图像推理使用 PyTorch 和 Diffusers，CLIP 在 CPU 上离线评分。

## 快速开始

以下命令适用于 Windows PowerShell。准备好 Git、Python 3.10、Node.js 22.12 或更新版本，以及支持 CUDA 的 NVIDIA 显卡和驱动。依赖文件使用 CUDA 12.1 版 PyTorch。首次安装和下载权重需要联网。

### 1. 安装依赖并构建前端

```powershell
git clone https://github.com/Mor1Ori/lora_image.git
Set-Location lora_image
py -3.10 -m venv .venv-backend
$py = ".\.venv-backend\Scripts\python.exe"
& $py -m pip install -r requirements-local-inference.txt -r requirements-backend.txt
& $py -c "import torch; print(torch.cuda.is_available())"

Push-Location frontend
npm ci
npm run build
Pop-Location
```

如果 CUDA 检查输出 `False`，请先检查显卡驱动和当前 Python 环境中的 PyTorch 版本。前端构建完成后，后端会直接提供 `frontend/dist/` 中的页面。

### 2. 准备模型

在仓库根目录运行以下命令，准备 Stable Diffusion 1.5、两种风格的 LoRA 和 CLIP 评分模型。权重保存在本机的 `artifacts/` 中，仓库不包含模型文件。

```powershell
& $py -m scripts.prepare_local_sd15
& $py -m scripts.prepare_ghibli_background
& $py -m scripts.prepare_ink
& $py -m scripts.verify_clip_offline --prepare
```

如需更多底模，可执行 `& $py -m scripts.prepare_base_models` 下载 Counterfeit V2.5 和 StorybookRedmond。两者共用 SD 1.5 的模型结构、分词器和调度器，因此仍需先准备 SD 1.5。

| 工作台选项 | 模型来源 | 适合观察的变化 |
| --- | --- | --- |
| 吉卜力 | [GHIBLI_Background](https://www.modelscope.cn/models/MusePublic/75_lora_SD_1_5) | 手绘背景的配色、光影和轮廓 |
| 水墨风 | [墨心](https://www.modelscope.cn/models/MusePublic/405_lora_SD_1_5) | 墨色浓淡、笔触和留白 |

工作台使用上述第三方权重。界面「模型信息」中的训练步数是静态说明，实际加载的文件和版本可在[风格权重清单](scripts/style_adapters.py)、[底模清单](scripts/base_models.py)和任务导出包中核对。使用前请查看相应模型的许可与使用说明。

### 3. 启动工作台

双击 [启动工作台.cmd](启动工作台.cmd)，或在仓库根目录运行以下命令。

```powershell
.\.venv-backend\Scripts\python.exe -m backend --open
```

浏览器会打开 [本地工作台](http://127.0.0.1:8000/)。右上角显示「GPU 进程在线」后即可提交任务。首次生成或切换底模时需要等待模型加载。按 Ctrl+C 停止服务。

## 生成第一组对照图

选择 **Stable Diffusion 1.5** 和 **吉卜力**，点击「石桥」预设，或输入下面的英文提示词。

> An old stone arch bridge over a clear stream with trees on both banks.

使用种子 `42`、推理步数 `20`、CFG `7.5` 和 LoRA 强度 `1.0`，点击「生成对照图」。左图关闭 LoRA，右图加载所选风格。两张图从相同种子的初始噪声独立生成。可以先看桥拱是否完整，再比较河岸树木、石块纹理和水面倒影。

| 设置 | 调整时可以观察什么 |
| --- | --- |
| 底模与风格 | 底模影响两张图的整体表现，风格决定右图加载哪套 LoRA。 |
| 正向与负向提示词 | 正向提示词描述主体和环境。在「更多设置」中填写负向提示词，减少模糊、水印等不希望出现的内容。 |
| 随机种子 | 换种子可以探索不同构图。比较参数时，固定种子有助于减少随机差异。 |
| 推理步数 | 增加去噪步数可能改善细节，也会延长生成时间。 |
| 提示词引导强度（CFG） | 提高 CFG 通常会加强文本对画面的约束，过高可能导致失真。 |
| LoRA 强度 | 调高后风格特征通常更明显，主体结构也可能发生变化。 |

**比较强度时要注意提示词的变化。** 工作台在 LoRA 强度达到 `0.1` 时，会为右图追加风格描述。低于此值时两张图均使用原文。跨过这个阈值时，权重和提示词会同时改变。导出包中的 `images.csv` 记录了原文 `prompt` 和实际输入 `effective_prompt`。

## 评测与导出

- **对照评测** 支持并排、滑动和差异热图。热图越亮，对应位置的像素变化越大。页面还列出亮度、对比度、饱和度和边缘强度的变化。
- **图文一致性** 使用 CLIP ViT-B/32 计算每张图片与原始提示词的余弦相似度。分数反映图文匹配程度，画风是否贴合仍需单独判断。
- **匿名盲评** 随机排列图片并隐藏模型参数和自动分数。评分者按风格、语义、结构和画面干净程度打 1 至 5 分，提交后查看对应关系。
- **历史记录** 支持按底模、批次、种子和状态筛选，也可检索提示词或任务编号、复用参数或导出单个任务的 ZIP。压缩包含原图、参数、指标、热图和已提交的评分。

任务记录和图片保存在 `artifacts/backend/`。备份前先停止服务，再复制整个目录。服务默认只监听 `127.0.0.1`，没有账户和权限管理。盲评链接适合同一台电脑上的独立浏览器窗口使用。

## 训练与批量实验

工作台直接使用预先准备的权重。自行训练时，先准备有使用权限的图片，可用同名 `.txt` 文件填写描述。以下脚本的 `--help` 会列出输入目录、训练设置和输出路径。

```powershell
$py = ".\.venv-backend\Scripts\python.exe"
& $py -m scripts.preprocess --help
& $py -m scripts.train_lora_image --help
& $py -m scripts.infer_lora_image --help
& $py -m scripts.generate_prompt_comparison --help
```

[三档强度实验](scripts/run_image_eval.py)使用[固定评测协议](docs/image_eval_v1.json)，对 20 条提示词各取 3 个种子，每组比较关闭 LoRA、强度 0.5 和强度 1.0，共 180 张图。组内保持提示词不变。

该协议校验独立训练权重的 SHA-256，仓库不分发这份权重。使用自己的权重时，需同步调整[推理引擎](scripts/sd15_engine.py)中的权重目录和协议中的路径、哈希，并使用独立的实验目录。日常网页生成无需这份权重。

## 开发与测试

启动后端后，可在 `frontend/` 运行 `npm run dev` 进行前端开发。接口和请求参数可在本机的 [FastAPI 文档](http://127.0.0.1:8000/docs) 中查看。常用接口包括 `GET /health`、`GET /models`、`POST /jobs` 和 `GET /jobs/{job_id}`。

在仓库根目录运行后端测试和前端类型检查、构建。

```powershell
.\.venv-backend\Scripts\python.exe -m unittest discover -s tests -v
Push-Location frontend
npm run build
Pop-Location
```
