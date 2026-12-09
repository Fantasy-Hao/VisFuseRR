# VisFuseRR

页面检索流程为原始页面图像、AutoDL DeepSeek 页面摘要、PaddleOCR 页面 Markdown、图文双路 dense 编码和 Dense GQR。MMDocIR、DocScope、LongDocURL 搜索问题所属文档。ViDoRe V3 搜索每条查询所在子集的完整页面语料，允许跨 PDF 命中。

源码入口见[项目结构](#项目结构)，方法说明见[检索与重排方法](#检索与重排方法)，运行步骤见[准备、编码和检索](#准备编码和检索)。

## 项目结构

| 目录或入口 | 职责 |
|---|---|
| [`run.sh`](run.sh) | 准备、编码、检索、重排以及 OCR 和 Listwise 服务的命令入口。 |
| [`code/dataset/`](code/dataset/) | 四套数据适配器，负责加载查询、候选页、图像和标注。 |
| [`code/retriever/`](code/retriever/) | `prepare.py` 生成摘要和 OCR 文本，`encode.py` 编码图文并写入向量归档。 |
| [`code/retriever/search.py`](code/retriever/search.py) | 为 GQR 和融合检索提供图文候选并集，统一写出排序和指标。 |
| [`code/reranker/`](code/reranker/) | `pointwise.py` 和 `listwise.py` 各自包含模型和推理入口，`pipeline.py` 负责共享的候选加载和推理流程，`evaluate.py` 读取推理结果并评估。 |
| [`code/common/`](code/common/) | 共享的文件读写、页面处理、路径和运行参数。`pages.py` 按页 ID 读取并校验摘要和 OCR，分别提供 `summary` 和 `ocr` 字段。 |
| [`sync.ps1`](sync.ps1) | 在 Windows 将研究服务器的评估结果下载到本地 `results/`。 |

检索执行链路是 **数据集 → 页面准备 → 双路编码归档 → 双路召回与候选并集 → GQR 或融合打分 → 排序及评估**。候选 JSONL 写入 `output/`，评估 JSON 写入 `results/`。

`data/` 放原始数据，`model/` 放本地权重。每个阶段首次写出时会创建对应的 `output/` 或 `results/` 目录。历史运行可在 `temp/previous-runs-*/` 查阅。用 `bash run.sh --help` 查看全部入口，可用 `PYTHON=python3.12` 指定 Python 解释器。

## 检索与重排方法

1. **确定搜索范围。** 数据适配器为问题和页面分配内部 ID，把标注映射到这些 ID。MMDocIR、DocScope、LongDocURL 的搜索范围是问题所属文档，ViDoRe V3 的范围是问题所在子集的全部页面，可跨 PDF 命中。
2. **独立召回图文候选。** 同一个问题分别进入两路编码器。视觉路用问题向量与原图向量算点积，文本路用另一份问题向量与摘要加 OCR 的页面向量算点积。两路各取 Top-K 后按页 ID 求并集，因此靠图像或靠文本召回的页面都有机会进入最终排序。
3. **重算候选分数。** Dense GQR 把并集内两路分数转成概率，并取平均作为固定目标。随后以原始视觉查询为锚点，在单位球面上调整视觉查询向量，使候选上的视觉分布向共同目标靠拢。最终排名取精修查询与页面图像向量的点积。五种融合对照直接组合两路名次或归一化分数，使用相同候选池。
4. **重排与定位。** Pointwise 把问题与每张候选图分别送入模型，评估时按分数排序，同分沿用原检索顺序。Listwise 一次发送完整候选列表，每页同时附带数据集 OCR 或 PDF 文本及页面图像，由模型给出排名和证据框。两种方法均在原候选集合内调整顺序。Listwise 当前支持 MMDocIR、DocScope 和 LongDocURL。
5. **评估收益。** 排序指标在 1、3、5、10 四个截断位置统计。Micro 对查询等权平均，Macro 先求每组均值再对各组等权平均。证据定位对比预测框及标注框的 IoU，端到端指标同时计入证据页漏召回。

例如，视觉路召回第 2、7 页，文本路召回第 7、9 页。并集为第 2、7、9 页，三页在池内都保有两路原始分数。GQR 用两路分数共同调整视觉查询，因此第 9 页也可凭精修后的视觉得分排在前面。同一候选池可交给 RRF 等融合方法，比较排序公式如何影响出榜。

## 数据与模型

| 数据集 | 默认目录 | 页面与标注 |
|---|---|---|
| `mmdocir` | `data/mmdocir` | Parquet 页面图像、标注 JSONL 的证据页 |
| `docscope` | `data/docscope` | 渲染 PDF、benchmark JSON 的证据页，默认 `--split test` |
| `longdocurl` | `data/longdocurl` | 渲染 PDF、LongDocURL JSONL 的证据页 |
| `vidore_v3` | `data/vidore` | 读取各子集 `corpus/` 的图像、`queries/` 和 `qrels/`；可用 `--subset finance_en`、`--language english` 选择范围 |

ViDoRe V3 默认处理本地发现的所有子集和语言。每个子集保留自己的搜索范围，内部页面 ID 分开分配。分级 NDCG 使用 qrels 等级及 TREC 线性增益，Precision 和 MAP 也使用 TREC 的截断口径。召回和命中将正等级当作相关。编码与检索阶段的页面输入是生成的页面文本和原始页面图像。

| 用途 | 本地目录 |
|---|---|
| PaddleOCR 识别 | `model/PaddleOCR-VL-1.8/` |
| PaddleOCR 页面解析依赖 | `model/PP-DocLayoutV4/` |
| 两路支持的 dense 编码器 | `model/Qwen3-VL-Embedding-8B/`、`model/jina-embeddings-v4/` |

## 服务与依赖

在 Linux 服务器的项目根目录使用 Python 3.11 运行。编码检索环境使用 PyTorch CUDA 12.8，OCR 环境使用 PaddlePaddle CUDA 12.6，两套 wheel 依赖不同版本的 NVIDIA 库。vLLM 服务使用各模型官方推荐的环境，并从 `model/` 读取本地权重。[PyTorch 安装](https://pytorch.org/get-started/previous-versions/) · [PaddlePaddle CUDA 12.6 软件源](https://www.paddlepaddle.org.cn/packages/stable/cu126/paddlepaddle-gpu/)

```bash
python3.11 -m venv .venv/retrieval
.venv/retrieval/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/retrieval/bin/python -m pip install -r requirements.txt

python3.11 -m venv .venv/ocr
.venv/ocr/bin/python -m pip install paddlepaddle-gpu==3.2.1 \
  --index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/
.venv/ocr/bin/python -m pip install -r requirements-ocr.txt
```

摘要通过两个远程 API 生成，两者是同一个模型，并行调用只是为了加快速度。默认的 AutoDL 调用 `DeepSeek-V4.1-Flash-1017`，密钥取自 `AUTODL_API_KEY`。SiliconFlow 调用 `deepseek-ai/DeepSeek-V4.1-Flash`，密钥取自 `SILICONFLOW_DEEPSEEK_API_KEY`，接口地址默认 `https://api.siliconflow.cn/v1`，可用 `SILICONFLOW_BASE_URL` 覆盖。每个摘要进程同时使用所有已设置密钥的 API，页面按顺序交给空闲的 API，结果写入同一个 `summary/` 缓存，页面 JSON 的 `source` 字段记录生成它的 API。客户端将页面作为 Base64 JPEG 发送，并关闭思考模式。摘要在远端执行，可以和本地 GPU OCR 同时运行。两份缓存齐全后再编码。

密钥可以写入项目根目录的 `.env`，每行一个 `KEY=VALUE`，该文件已被 Git 忽略。`prepare` 启动时读取 `.env`，只补齐进程中尚未设置的变量。

OCR 默认用 `PaddleOCRVL(pipeline_version="v1.8")` 直接执行，使用官方 Paddle 推理权重。布局组件负责 OCR 的阅读顺序和表格解析，图表识别使用同一个 VL 识别器，页面检索使用输出的 Markdown。选用服务式 OCR 时，在官方 PaddleOCR v1.8 vLLM 环境运行 `bash run.sh serve-ocr`，在 OCR 客户端环境运行 `bash run.sh prepare --stage ocr --ocr-url http://127.0.0.1:8118/v1`。客户端加载 `PP-DocLayoutV4`，服务端从 `model/PaddleOCR-VL-1.8/` 读取 vLLM 兼容权重。切换 OCR 后端时，为 `prepare` 和 `encode` 选用同一个新的 `--prepared` 目录，并在该目录生成摘要和 OCR。[PaddleOCR-VL-1.8 官方运行说明](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) · [PP-DocLayoutV4 官方权重](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4)

Windows 本机配置好 OCR 虚拟环境后，可以在项目根目录通过 PowerShell 处理页面。下面先验证 MMDocIR 的第一条查询所覆盖的整份文档。

```powershell
$env:PYTHONPATH = 'code'
$env:OMP_NUM_THREADS = '1'
.\.venv\ocr\Scripts\python.exe -u -m retriever.prepare --dataset-name mmdocir --stage ocr --ocr-device gpu:0 --limit 1 --output output/ocr-gpu-validation
```

拍摄页存在倾斜或透视变形时，可加 `--ocr-layout-deform` 启用 PP-DocLayoutV4 的版面矫正。切换矫正选项时用新的 `--prepared` 或 `--output` 目录，缓存会记录该设置。[PaddleOCR 官方使用说明](https://www.paddleocr.ai/main/version3.x/pipeline_usage/PaddleOCR-VL.html)

### 本机 GPU 与百度 AI Studio 混合 OCR

`--ocr-backend hybrid` 使用一条本地 OCR 执行流和默认四个百度 OCR 作业槽，按内部页 ID 升序分配待处理页面，并行调用只是为了加快速度。两路都使用 PaddleOCR-VL-1.8，开启图表识别，逐页写入同一个 `ocr/` 缓存。页面 JSON 的 `source` 字段记录 `local` 或 `aistudio`。远程作业失败时默认重试到共 3 次，由 `--ocr-remote-attempts` 设置，仍失败的页改由本机处理。连续 8 页远程失败时，该数据集余下的页面才全部改由本机处理。重跑时自动跳过已完成的页，并可继续查询已提交的远程任务。[百度 AI Studio OCR](https://aistudio.baidu.com/paddleocr)

混合模式需要 `PADDLE_OCR_TOKEN`，可写入 `.env`。摘要与 OCR 可在两个终端同时运行。两份缓存齐全后使用 `--text-mode 'vlm+ocr'` 编码。

```bash
mkdir -p logs
set -o pipefail
bash run.sh prepare --dataset-name docscope --split all --stage summary \
  2>&1 | tee -a logs/summary-docscope.log
```

```bash
mkdir -p logs
set -o pipefail
bash run.sh prepare --dataset-name docscope --split all --stage ocr \
  --ocr-backend hybrid --ocr-device gpu:0 --ocr-remote-workers 4 \
  2>&1 | tee -a logs/ocr-docscope.log
```

## 准备、编码和检索

`--embedding-model-name` 选择视觉路，`--text-embedding-model-name` 选择文本路。省略后者时，两路使用同一个模型实例并分别执行查询编码。`bash run.sh --help` 列出 Qwen/Qwen、Jina/Jina、Qwen/Jina 和 Jina/Qwen 四种组合，按视觉路在前的顺序书写。

```bash
# 从空缓存开始跑 DocScope 全量，切换环境时沿用同一份 data 和 output
data_args=(--dataset-name docscope --split all)

# 在带有 httpx、Pillow、PyArrow 和 PyMuPDF 的环境生成摘要
read -rsp 'AutoDL API key: ' AUTODL_API_KEY
printf '\n'
export AUTODL_API_KEY
bash run.sh prepare "${data_args[@]}" --stage summary
# 在 OCR 环境执行 PaddleOCR
bash run.sh prepare "${data_args[@]}" --stage ocr --ocr-device gpu:0
# 回到编码环境，使用视觉 Qwen 和文本 Jina
model_args=(--embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4)
bash run.sh encode "${data_args[@]}" "${model_args[@]}" --text-mode 'vlm+ocr' --device cuda
# 用 CPU 读取编码归档并出榜
bash run.sh retrieve "${data_args[@]}" "${model_args[@]}" --text-mode 'vlm+ocr'
bash run.sh retrieve-fusion "${data_args[@]}" "${model_args[@]}" --text-mode 'vlm+ocr'
```

每套数据的摘要与 OCR 可供四种编码组合复用。DocScope 默认 `--split test`。ViDoRe 默认运行全部本地子集，可用 `--subset finance_en --language english` 选定子集和查询语言。准备、编码和检索阶段使用相同的数据集选择。快速验证可给每步统一加 `--limit 3 --output output/smoke`，其中 `--limit` 限制查询条数，每条查询覆盖的页面仍会全部处理。需要在同一环境执行两种准备任务时，可用 `--stage both`，运行环境需具备 OCR 依赖和摘要服务访问权限。缓存按每页原图哈希复用。

DocScope 使用 `--split all` 且没有查询条数限制时，摘要、OCR 和编码会覆盖 dev、test 标注中的全部 PDF，包括没有可回答问题的文档。这些文档的页面排在有可回答问题的文档之后，页 ID 与只按问题选页时保持一致。起始预算默认 2048 token，由 `--summary-max-tokens` 设置。API 输出截断时会逐步提高单页 token 预算。缓存只写入正常结束且正文非空的摘要，生成摘要的 API 和起始预算不影响已有缓存的复用。某个 API 连续失败时会停止向它分配页面，其余 API 继续处理。多次重试后仍缺摘要的页会记录在日志中，重跑时会继续补齐这些页。

摘要为页面检索提取可见证据，重点补充 OCR 容易遗漏的图表、地图、界面和产品信息。表格数字须对应行、完整列标题和单位，图上估读值须标为近似。正文以章节为单位提炼，完整转录由 OCR 提供。

提示词变更会改变摘要缓存的 `prompt_sha256`。已有旧摘要时，用新的 `--output` 生成摘要和向量，编码阶段用 `--ocr-dir` 直接读取同一数据选择已有的 OCR 目录。两份输入仍须逐页匹配原图哈希。以下以 DocScope `all` 为例，检索时沿用编码的 `--output` 和模型选择。

```bash
bash run.sh prepare --dataset-name docscope --split all --stage summary --output output/summary-v2
bash run.sh encode --dataset-name docscope --split all --text-mode 'vlm+ocr' --device cuda \
  --output output/summary-v2 --ocr-dir output/prepared/docscope/all/ocr
```

`output/prepared/<数据集>/` 保存逐页摘要和 OCR。编码器核对文本产物与原始图像对应，并在 `output/retriever/<数据集>/<编码器组合>/encode/embeddings.npz` 写入视觉查询 `queries`、文本查询 `text_queries`、页面文本 `texts`、页面图像 `images`，以及查询和页面 ID、模型与文本来源。检索读取同一个 `.npz`，只要求每路的查询和页面向量维度一致。可用 `--embeddings` 指定文件。旧三文件归档可用 `encode` 重建，已有摘要与 OCR 缓存可以复用。跨主机使用同一份归档时可加 `--allow-moved-archive`。[Qwen 图像编码](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/blob/main/scripts/qwen3_vl_embedding.py) · [Jina 编码](https://huggingface.co/jinaai/jina-embeddings-v4)

### 文本嵌入对照

用 `--text-mode` 选择页面文本。三种方案使用相同的查询文本、视觉路输入和检索流程。

| `--text-mode` | 文本路的页面输入 | 需要准备的缓存 |
|---|---|---|
| `vlm` | AutoDL DeepSeek 生成的页面摘要 | `prepare --stage summary` |
| `ocr` | PaddleOCR 页面 Markdown，空页使用 `NULL` | `prepare --stage ocr` |
| `vlm+ocr`（默认） | 按原格式拼接摘要与 OCR | 两份缓存 |

准备好两份缓存后，用同一套数据、编码器和候选深度运行三组实验。

```bash
for mode in vlm ocr vlm+ocr; do
  bash run.sh encode --dataset-name mmdocir --text-mode "$mode" &&
  bash run.sh retrieve --dataset-name mmdocir --text-mode "$mode" || break
done
```

`vlm` 和 `ocr` 分别在实验目录的编码器名称后加 `__vlm` 和 `__ocr`，`vlm+ocr` 沿用原目录。各方案的 `metrics_dense_gqr.json` 包含 `text_mode`、`text_sources`、Micro、Macro 和逐查询指标。对比时在三个文件中读取相同指标，例如 `micro.Recall@5` 或 `micro.NDCG@10`。运行融合对照或重排时，也传入对应的 `--text-mode`，以定位该方案的候选和产物。

### Dense GQR 候选与评估

`retrieve`、`retrieve-dense-gqr` 和 `retrieve-gqr` 调用同一个 Dense GQR 模块。编码完成后，检索和融合从 NPZ 读取向量，通过 CPU 计算。

1. 在数据集允许的页面范围内，图像路和文本路各自用对应的查询向量与页面向量计算点积。两路各取 Top-K 后按页面 ID 去重，求候选并集。默认各取 20 页，可用 `--image-topk` 和 `--text-topk` 调整。
2. 在并集内对两路原始分数分别做温度为 0.06 的 softmax，以两路初始概率的均值为固定软目标。在视觉空间内做 10 步球面投影梯度更新，步长 0.004，原始查询的锚点系数 1.0。最终按精修后的视觉查询与页面图像向量的内积排序。[GQR §2.3](https://arxiv.org/abs/2510.05038) · [SCOUT §3 与附录 B.5](https://arxiv.org/abs/2610.20367)
3. 使用预设参数在全部所选测试查询上执行检索和评估。最终返回深度默认 10，使用 `metrics.py` 的 Recall、RecallAll、Hit、Precision、NDCG、MAP、MRR 各自的 @1、@3、@5、@10，输出 Micro、Macro、分组和逐查询指标。

检索产物写入 `output/` 下对应的 `retrieval_dense_gqr/topk_candidates.jsonl`，指标写入 `results/` 下对应的 `retrieval_dense_gqr/metrics_dense_gqr.json`。

### 五组融合对照

融合对照复用 Dense GQR 的编码归档和图文候选并集。设置相同的数据选择、编码器、`--image-topk`、`--text-topk` 和 `--topk`，即可逐查询比较排序效果。缺省运行全部五组，也可通过 `--methods rrf softmax` 选其中几组。

| `--methods` 参数 | 排序规则 |
|---|---|
| `average-ranking` | 两路名次等权平均，平均名次越小越靠前。未进入某路列表的页面计作该路实际深度加 1。 |
| `rrf` | 将两路的 `1 / (60 + rank)` 相加，缺失名次沿用 Average Ranking 的定义。 |
| `min-max` | 每路分别在各自 Top-K 内做 Min-Max，池中未进入该路 Top-K 的页面在该路计 0，然后对两路等权平均。 |
| `softmax` | 每路分别在各自 Top-K 内做温度为 1 的 Softmax，池中未进入该路 Top-K 的页面在该路计 0，然后对两路等权平均。 |
| `sigmoid-zscore` | 两路各自在完整搜索范围内先做 sigmoid 再做 z-score，按文本 0.40、图像 0.60 计算融合分数，最后在候选并集中出榜。 |

前四组按 GQR 论文第 2 节及附录 C、D 实现，项目允许给两路分别设置 Top-K。相同融合分数使用页 ID 升序决定名次。原有 sigmoid-zscore 的分数计算口径保留，本次对照的候选范围固定为 Dense GQR 的并集。[GQR 论文](https://arxiv.org/abs/2510.05038)

```bash
bash run.sh retrieve-fusion --dataset-name mmdocir
bash run.sh retrieve-fusion --dataset-name docscope --split test
bash run.sh retrieve-fusion --dataset-name longdocurl
bash run.sh retrieve-fusion --dataset-name vidore_v3
```

每种方法将排序写入 `output/retriever/<数据集>/<编码器组合>/retrieval_fusion/<方法>/topk_candidates.jsonl`，将全部 28 项指标及 Micro、Macro、分组和逐查询结果写入 `results/retriever/<数据集>/<编码器组合>/retrieval_fusion/<方法>/metrics_fusion.json`。若编码使用了自定义模型组合、ViDoRe 子集或语言，运行对照时传入相同选择。

## Pointwise 重排

先为同一数据和查询范围生成检索候选，再分别运行推理和评估。Pointwise 支持 Qwen3-VL-Reranker-8B 和 jina-reranker-m0。它可以按批处理多个页面，每页得到独立分数。Qwen 使用 `yes` 与 `no` 的 logit 差计算相关性分数，Jina 使用其本地模型的图像文档打分接口。

```bash
bash run.sh pointwise --dataset-name mmdocir --limit 3 --output output/smoke
bash run.sh rerank pointwise --dataset-name mmdocir --output output/smoke
```

以上命令读取 `output/smoke` 下同一查询范围的 Dense GQR 结果。可用 `--candidates` 指定其他候选 JSONL。使用混合编码器或切换重排模型时，在推理和评估两步传入相同的模型选择。

## 本地 Listwise 重排

在 Linux 服务器上准备完整的 `Qwen/Qwen3.8-27B-FP8` 权重，放在 `model/Qwen3.8-27B-FP8/`。若权重放在项目根目录的 `Qwen3.8-27B-FP8/`，脚本也会识别。下面以支持 CUDA 13.0 的 NVIDIA 驱动为例。[官方 FP8 权重](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · [vLLM GPU 安装文档](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/) · [Qwen3.8-27B 部署文档](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)

```bash
python -m pip install -r requirements-server.txt \
  --extra-index-url https://download.pytorch.org/whl/cu130
vllm download-kernels
CUDA_VISIBLE_DEVICES=0 bash run.sh serve
```

服务脚本按单张 RTX PRO 6000 96 GB 配置。vLLM 从检查点识别 FP8 量化，计算 dtype 为 BF16。上下文上限为 131,072 token，默认 2 条并发，每条最多 10 张图，显存利用率为 0.95。可用 `QWEN38_MODEL_DIR` 和 `QWEN38_PORT` 指定路径和端口。

服务就绪后，在另一个终端用已有检索产物运行推理。以下命令需要先用 Dense GQR 生成覆盖同一查询范围的候选。

```bash
bash run.sh listwise --dataset-name mmdocir --topk 10 --limit 3 \
  --candidates output/retriever/mmdocir/Qwen3VLEmb8B/retrieval_dense_gqr/topk_candidates.jsonl \
  --output output/listwise-local-smoke
bash run.sh rerank listwise --dataset-name mmdocir --output output/listwise-local-smoke
```

客户端只连接本机回环地址，默认使用 `http://127.0.0.1:8000/v1`。自定义端口时传 `--base-url`。默认提交完整 OCR 和原尺寸页面图像。思考预算为 32,768 token，最终答案预留 16,384 token，生成总预算为 49,152 token，可给输入预留 81,920 token。预算可由 `--thinking-budget` 和 `--max-tokens` 调整。读取超时默认 1,800 秒，可用 `--read-timeout` 修改。

每条结果记录 `finish_reason`、`usage`、请求耗时和排序是否修补。达到生成上限的结果回退到原检索序。排序指标包含回退结果，`metrics_rerank.json` 的 `run` 字段单独统计实际完成重排、回退和排序修补的查询数量。模型加载和上下文限制由 vLLM 处理。

Listwise 将成功和回退结果增量写入重排输出目录下的 `checkpoint.jsonl`，每行是一个 UTF-8 JSON 结果。写入批大小是 `2 × --workers`，默认 2 路推理、每 4 条落盘，正常结束或按 Ctrl+C 中断时会写出已收集的余量。进度分别显示成功、回退、复用和已落盘条数。HTTP 失败会记录状态码和服务端错误消息。

同一 Listwise 输出目录同一时间由一个进程写入。并行实验可分别指定 `--output`。

使用相同的 `--output`、输入和推理参数重跑即可从 `checkpoint.jsonl` 续跑。程序会报告读取的成功记录数，发现未写完的末行时会移除该行，并重试失败或未完成的查询。JSONL 中保留历史回退记录。全部处理完后会生成每个查询一行、按 `qid` 排序的 `rerank_scores.jsonl`。更换后端权重或需要全新实验时，使用新的 `--output`，并通过 `--candidates` 指向已有候选文件。

## 产物与指标

| 阶段 | `output/` 推理产物 | `results/` 评估产物 |
|---|---|---|
| 编码 | `retriever/<数据集>/<编码器组合>/encode/embeddings.npz` | — |
| Dense GQR 检索 | `retriever/<数据集>/<编码器组合>/retrieval_dense_gqr/topk_candidates.jsonl` | 对应目录下的 `metrics_dense_gqr.json` |
| 融合对照 | `retriever/<数据集>/<编码器组合>/retrieval_fusion/<方法>/topk_candidates.jsonl` | 对应目录下的 `metrics_fusion.json` |
| 重排推理 | `reranker/<数据集>/<编码器>/rerank/<方式>/<模型>/rerank_scores.jsonl`，Listwise 另有 `checkpoint.jsonl` | — |
| 重排评估 | — | 对应的 `reranker/<数据集>/<编码器>/rerank/<方式>/<模型>/` 下写入 `rerank_rankings.jsonl` 和 `metrics_rerank.json`，Listwise 另有 `metrics_localization.json` |

使用默认目录时，MMDocIR 的 Qwen Listwise 推理产物在 `output/reranker/mmdocir/Qwen3VLEmb8B/rerank/listwise/Qwen/Qwen3.8-27B-FP8/`，评估产物在 `results/reranker/mmdocir/Qwen3VLEmb8B/rerank/listwise/Qwen/Qwen3.8-27B-FP8/`。重排时用 `--candidates` 指定覆盖该次查询范围的检索结果。

新推理文件包含原始检索顺序。Pointwise 评估根据模型分数排序，同分沿用检索顺序。Listwise 评估使用已保存的模型顺序和证据框。评估默认处理文件中的全部查询，`--scores` 可指定其他位置的推理文件。旧推理文件需要用 `--candidates` 指定该次推理的原始候选，例如历史 Pointwise 产物对应的 `retrieval_grid/topk_candidates.jsonl`。使用非默认编码器、重排模型或输出目录时，评估阶段传入对应的 `--embedding-model-name`、`--reranker-model-name` 或 `--output`。

`--output output/<实验名>` 对应 `results/<实验名>`。其他输出路径以其目录名在 `results/` 下建立子目录。重复运行同一配置会覆盖对应文件，做对照时可给每组指定独立的 `--output`。

`Hit@K` 表示至少命中一个证据页，`Recall@K` 表示命中的证据页比例，`RecallAll@K` 表示命中全部证据页。`IoU@0.5` 在召回且带有效框的标注页上计算，`end_to_end_IoU@0.5` 将未召回的标注页计为失败。DocScope 另报 `fact_coverage@0.5`，每条事实命中至少一个可接受的区域即记为覆盖。

## 回归测试

在项目根目录运行。测试覆盖混合维度归档、页面 ID 对齐、ViDoRe 分级指标、重排候选顺序、证据框校验、检查点恢复及互斥写入。测试使用小型输入，运行时无需加载模型权重。

```bash
PYTHONPATH=code python -m unittest discover -s tests -v
```

Windows PowerShell 中可运行同一套测试。

```powershell
$env:PYTHONPATH = 'code'
python -m unittest discover -s tests -v
```
