# VisFuseRR

页面检索流程为原始页面图像、Qwen4 页面摘要、PaddleOCR 页面 Markdown、图文双路 dense 编码和 Dense GQR。MMDocIR、DocScope、LongDocURL 搜索问题所属文档。ViDoRe V3 搜索每条查询所在子集的完整页面语料，允许跨 PDF 命中。

源码入口见[检索代码结构](#检索代码结构)，方法说明见[检索与重排方法](#检索与重排方法)，运行步骤见[准备、编码和检索](#准备编码和检索)。

## 检索代码结构

| 文件 | 职责与产物 |
|---|---|
| `run.sh` | 项目命令入口。`bash run.sh --help` 列出阶段、数据选择和四种编码器组合。 |
| `server.sh`、`server_ocr.sh` | 启动本地摘要服务和可选的 OCR 识别服务。 |
| `code/dataset/__init__.py` | 定义通用数据集参数，并按数据集名称构造适配器。 |
| `code/dataset/mmdocir.py` | 读取问题和 Parquet 页面图像，把标注页码映射到文档内候选页。 |
| `code/dataset/docscope.py` | 按 split 加载可回答问题，渲染所属 PDF 的页面并映射证据页。 |
| `code/dataset/longdocurl.py` | 读取带证据页的问题，按需解包 PDF，渲染文档内候选页。 |
| `code/dataset/vidore_v3.py` | 读取各子集的页面、查询和分级 qrels，每条查询搜索所在子集的全量页面。 |
| `code/retriever/prepare.py` | 生成 Qwen4 摘要与 PaddleOCR Markdown，按页面哈希复用缓存，校验并合并页面文本。 |
| `code/retriever/model.py` | 封装 Qwen 和 Jina 的本地 dense 编码接口，输出归一化的单向量。 |
| `code/retriever/encode.py` | 分批编码两路查询、页面图像和合并后的页面文本。 |
| `code/retriever/embeddings.py` | 读写 `embeddings.npz`，校验数据选择、查询 ID、页面 ID 和每路向量维度。 |
| `code/retriever/retrieve.py` | 读取归档，两路独立算分并各取 Top-K，再求候选并集。接收各方法的候选得分，统一处理排序、写出和评估。 |
| `code/retriever/retrieve_gqr.py` | 用两路概率构建固定共识，在候选池内精修视觉查询，返回精修后的视觉分数。 |
| `code/retriever/retrieve_fuse.py` | 计算五种融合对照的候选分数，保留各方法的归一化范围和缺失值定义。 |
| `code/retriever/metrics.py` | 计算逐查询指标、Micro、Macro 和分组统计。 |
| `code/retriever/__init__.py`、`code/retriever/run_encode.sh` | Python 包入口和旧编码脚本的兼容入口。 |
| `code/reranker/pipeline.py` | 读取候选并验证查询和页 ID，组织页面输入，保存包含原检索顺序的重排结果。 |
| `code/reranker/pointwise.py`、`code/reranker/model.py` | 用本地 Qwen 或 Jina 模型逐页打分。 |
| `code/reranker/listwise.py`、`code/reranker/listwise_model.py` | 组装整组候选并请求本地 vLLM，解析模型名次和证据框。 |
| `code/reranker/checkpoint.py` | 追加保存 Listwise 请求结果，复用内容相同的成功请求。 |
| `code/reranker/evaluate.py`、`code/reranker/metrics.py` | 从保存的推理产物重建排序，评估重排前后的检索指标及证据定位。 |
| `code/utils.py` | 提供路径、页面分组、PDF 页面渲染和原子写入等共享工具。 |
| `sync.ps1` | 在 Windows 将研究服务器的评估结果下载到本地 `results/`。 |

检索执行链路是 **数据集 → 页面准备 → 双路编码归档 → 双路召回与候选并集 → GQR 或融合打分 → 排序及评估**。候选 JSONL 写入 `output/`，评估 JSON 写入 `results/`。核查新排序方法时，可从 `retrieve_gqr.py` 或 `retrieve_fuse.py` 的 `score_pools` 追踪其得分，再到 `retrieve.py` 查看共同的排序与写出过程。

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
| 摘要 | `model/Qwen4-35B-A3B-FP8/` |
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

单 GPU 可以分阶段使用。先启动 Qwen4，生成所需数据的摘要后停止服务，再运行 PaddleOCR。OCR 完成后回到检索环境做编码和检索。

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh serve-generation
CUDA_VISIBLE_DEVICES=0 bash run.sh serve-ocr                 # 选用服务式 OCR 时启动
```

Qwen4 FP8 按官方 vLLM recipe 安装支持 Qwen4 的构建，例如该 recipe 提供的 Qwen4 镜像或 nightly wheel。脚本传入 `qwen4` reasoning parser 和 `--trust-remote-code`。部署参数直接写在 `server.sh` 中。摘要客户端默认连接 `http://127.0.0.1:8000/v1`，指定 Qwen4 模型 ID，并传入 `reasoning_effort=none`。[Qwen4 部署 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)

OCR 默认用 `PaddleOCRVL(pipeline_version="v1.8")` 直接执行，使用官方 Paddle 推理权重。布局组件负责 OCR 的阅读顺序和表格解析，图表识别使用同一个 VL 识别器，页面检索使用输出的 Markdown。选用服务式 OCR 时，在官方 PaddleOCR v1.8 vLLM 环境启动 `serve-ocr`，在 OCR 客户端环境运行 `prepare --stage ocr --ocr-url http://127.0.0.1:8118/v1`。客户端仍加载 `PP-DocLayoutV4`，服务端读取 `server_ocr.sh` 中指定的 vLLM 兼容权重目录。切换 OCR 后端时，为 `prepare` 和 `encode` 选用同一个新的 `--prepared` 目录，并在该目录生成摘要和 OCR。[PaddleOCR-VL-1.8 官方运行说明](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) · [PP-DocLayoutV4 官方权重](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4)

## 准备、编码和检索

`--embedding-model-name` 选择视觉路，`--text-embedding-model-name` 选择文本路。省略后者时，两路使用同一个模型实例并分别执行查询编码。`bash run.sh --help` 列出 Qwen/Qwen、Jina/Jina、Qwen/Jina 和 Jina/Qwen 四种组合，按视觉路在前的顺序书写。

```bash
# 启动 Qwen4 服务后，在 `.venv/retrieval` 环境生成摘要
bash run.sh prepare --dataset-name mmdocir --stage summary
# 释放 Qwen4 占用的 GPU 后，在 `.venv/ocr` 环境执行 OCR
bash run.sh prepare --dataset-name mmdocir --stage ocr
# 回到 `.venv/retrieval`，以视觉 Qwen、文本 Jina 为例
bash run.sh encode --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
bash run.sh retrieve-fusion --dataset-name mmdocir \
  --embedding-model-name Qwen3-VL-Embedding-8B --text-embedding-model-name jina-embeddings-v4
```

每套数据的摘要与 OCR 可供四种编码组合复用。DocScope 默认 `--split test`。ViDoRe 默认运行全部本地子集，可用 `--subset finance_en --language english` 选定子集和查询语言。准备、编码和检索阶段使用相同的数据集选择。快速验证可给每步统一加 `--limit 3 --output output/smoke`。需要在同一环境执行两种准备任务时，可用 `--stage both`，运行环境需具备 OCR 依赖且 Qwen4 服务可用。缓存按每页原图哈希复用。

`output/prepared/<数据集>/` 保存逐页摘要和 OCR。编码器核对文本产物与原始图像对应，并在 `output/retriever/<数据集>/<编码器组合>/encode/embeddings.npz` 写入视觉查询 `queries`、文本查询 `text_queries`、页面文本 `texts`、页面图像 `images`，以及查询和页面 ID、模型与文本来源。检索读取同一个 `.npz`，只要求每路的查询和页面向量维度一致。可用 `--embeddings` 指定文件。旧三文件归档可用 `encode` 重建，已有摘要与 OCR 缓存可以复用。跨主机使用同一份归档时可加 `--allow-moved-archive`。[Qwen 图像编码](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/blob/main/scripts/qwen3_vl_embedding.py) · [Jina 编码](https://huggingface.co/jinaai/jina-embeddings-v4)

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

历史 MMDocIR 实验见[融合检索报告](report/retriever/fusion_retrieval_20261006.md)。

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
