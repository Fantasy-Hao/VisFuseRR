# VisFuseRR

给定文本查询和所属文档，分别编码页面图像和页面文本，融合两路分数后召回候选页。逐点重排按单页相关性评分，列表式重排联合比较候选，输出页序、证据框和理由。

## 数据集

| --dataset-name | 默认目录与输入 | 评测标注 |
|---|---|---|
| `mmdocir` | `data/mmdocir/MMDocIR_annotations.jsonl`、`MMDocIR_pages.parquet`，定位评估另读取 `MMDocIR_layouts.parquet` | 证据页、区域框 |
| `docscope` | `data/docscope/benchmark.json` 和 `pdfs/` | 可回答查询的证据页、区域框、事实证据 |
| `longdocurl` | `data/longdocurl/` 下的 `LongDocURL_public_with_subtask_category.jsonl` 或 `LongDocURL_public.jsonl`，以及 `pdfs/` 或 `pdf_files.tar.gz` | 非空证据页，及可可靠映射到页面的区域框 |

三套数据的候选范围均为查询所属文档的全部页面。LongDocURL 优先读取带子任务的标注文件。从压缩包读取时，程序按需将 PDF 解到 `pdfs/`。文本路使用 PDF 的原生文本层，空文本按占位符编码。DocScope 默认使用 `test`。如果用 `dev` 调参，可以用 `--split test-unseen` 排除与开发集共用 PDF 的测试查询。

## 编码、检索和重排

环境要求 Python 3.10 或更高（代码使用 `zip(..., strict=True)`）。在项目根目录运行以下命令。脚本会设置模块搜索路径。直接调用 Python 时，可先设置 `PYTHONPATH="$PWD/code"`，再运行 `python -m retriever.encode` 等模块入口。将 Qwen3-VL-Embedding-8B 和 Qwen3-VL-Reranker-8B 的权重放入 `model/<模型名>/`。可用 `--embedding-model` 或 `--reranker-model` 指定本地目录。

```bash
python -m pip install -r requirements-qwen.txt
bash run.sh encode --dataset-name mmdocir
bash run.sh retrieve --dataset-name mmdocir --fusion sigmoid-zscore --alpha 0.60 --topk 50
bash run.sh pointwise --dataset-name mmdocir --topk 10
bash run.sh rerank pointwise --dataset-name mmdocir
```

- `bash run.sh --help` 显示各阶段入口。`pointwise` 和 `listwise` 保存模型推理产物。`rerank` 读取已保存的产物和数据集标注，生成最终排序和指标，省略方法时默认 pointwise。
- 改用其他数据集时，给各阶段传入相同的 `--dataset-name` 和适用的 `--split`、`--dataset`、`--limit`。快速检查可给各阶段加 `--limit 2 --output output/smoke`，评估文件会写到 `results/smoke/`。
- 用 `--alpha 0`、`--alpha 1` 分别跑文本和图像单路。独立评测时，用 `retrieve --alpha` 传入预先选定的权重。

### 三种检索模式

| 入口 | Python 模块 | 图像权重 | 输出子目录 |
|---|---|---|---|
| `retrieve` | `retriever.search` | 全部查询使用指定的 `--alpha`，默认 0.60 | `retrieval/` |
| `retrieve-grid` | `retriever.search_grid` | 在所选查询上按平均 Recall@5 粗搜再细搜，全部查询共享最优权重 | `retrieval_grid/` |
| `retrieve-query` | `retriever.search_query` | 对比纯文本、纯图像、两种固定 0.60 融合和逐查询权重搜索 | `retrieval_query/` |

```bash
# MMDocIR
bash run.sh retrieve --dataset-name mmdocir --fusion sigmoid-zscore --alpha 0.60 --topk 50
bash run.sh retrieve-grid --dataset-name mmdocir --fusion sigmoid-zscore --topk 50
bash run.sh retrieve-query --dataset-name mmdocir --topk 50

# DocScope test
bash run.sh retrieve --dataset-name docscope --split test --fusion sigmoid-zscore --alpha 0.60 --topk 50
bash run.sh retrieve-grid --dataset-name docscope --split test --fusion sigmoid-zscore --topk 50
bash run.sh retrieve-query --dataset-name docscope --split test --topk 50

# LongDocURL
bash run.sh retrieve --dataset-name longdocurl --fusion sigmoid-zscore --alpha 0.60 --topk 50
bash run.sh retrieve-grid --dataset-name longdocurl --fusion sigmoid-zscore --topk 50
bash run.sh retrieve-query --dataset-name longdocurl --topk 50
```

`retrieve-grid` 以 0.05 为步长粗搜，再以 0.01 为步长在最优粗搜点的 ±0.05 范围内细搜。`retrieval_grid/` 下的评估产物另含 `gridsearch.json`。

`retrieve-query` 使用同一批查询、向量和候选页完成五组对照。α 表示图像权重。

| 组别 | 方法 | α |
|---|---|---:|
| `text_only` | 纯页面文本 | 0.00 |
| `image_only` | 纯页面图像 | 1.00 |
| `raw_fixed` | 原始分数融合 | 0.60 |
| `calibrated_fixed` | `sigmoid-zscore` 校准分数融合 | 0.60 |
| `query_search` | `sigmoid-zscore` 校准分数融合 | 逐查询搜索 |

`query_search` 使用证据页标注，对每条查询在 0.00 到 1.00 上以 0.01 为步长最大化 Recall@5。同分时选择最接近 0.60 的权重，距离相同取较小值。该组给出权重网格下的 Recall@5 oracle 上界。默认将各组候选写入 `output/retriever/<数据集>/<编码器>/retrieval_query/<组别>/topk_candidates.jsonl`，汇总指标和逐查询权重写入 `results/retriever/<数据集>/<编码器>/retrieval_query/metrics_ablation.json`。

输入向量可用 `--embeddings` 指定。如果向量归档来自同一版本数据的其他路径，确认查询和页面 ID 对应后加 `--allow-moved-archive`。自定义 `--output` 时，可用 `--embeddings` 指向已有归档。

## 本地 Listwise 重排

在 Linux 服务器上准备完整的 `Qwen/Qwen3.8-27B-FP8` 权重，放在 `model/Qwen3.8-27B-FP8/`。若权重放在项目根目录的 `Qwen3.8-27B-FP8/`，脚本也会识别。下面以支持 CUDA 13.0 的 NVIDIA 驱动为例。[官方 FP8 权重](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · [vLLM GPU 安装文档](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/gpu/) · [Qwen3.8-27B 部署文档](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)

```bash
python -m pip install -r requirements-server.txt \
  --extra-index-url https://download.pytorch.org/whl/cu130
vllm download-kernels
CUDA_VISIBLE_DEVICES=0 bash run.sh serve
```

服务脚本按单张 RTX PRO 6000 96 GB 配置。vLLM 从检查点识别 FP8 量化，计算 dtype 为 BF16。上下文上限为 131,072 token，默认 2 条并发，每条最多 10 张图，显存利用率为 0.90。可用 `QWEN38_MODEL_DIR` 和 `QWEN38_PORT` 指定路径和端口。

服务就绪后，在另一个终端用已有检索产物运行推理。以下命令先跑 3 条，确认正常后可省略第一条命令的 `--limit`。第二条命令可在保存了推理产物和数据集的机器上单独运行。

```bash
bash run.sh listwise --dataset-name mmdocir --topk 10 --limit 3 \
  --candidates output/retriever/mmdocir/Qwen3VLEmb8B/retrieval/topk_candidates.jsonl \
  --output output/listwise-local-smoke
bash run.sh rerank listwise --dataset-name mmdocir --output output/listwise-local-smoke
```

客户端只连接本机回环地址，默认使用 `http://127.0.0.1:8000/v1`。自定义端口时传 `--base-url`。默认提交完整 OCR 和原尺寸页面图像。思考预算为 32,768 token，最终答案预留 16,384 token，生成总预算为 49,152 token，可给输入预留 81,920 token。预算可由 `--thinking-budget` 和 `--max-tokens` 调整。读取超时默认 1,800 秒，可用 `--read-timeout` 修改。

每条结果记录 `finish_reason`、`usage`、请求耗时和排序是否修补。达到生成上限的结果回退到原检索序。排序指标包含回退结果，`metrics_rerank.json` 的 `run` 字段单独统计实际完成重排、回退和排序修补的查询数量。模型加载和上下文限制由 vLLM 处理。

Listwise 将成功和回退结果增量写入重排输出目录下的 `checkpoint.jsonl`，每行是一个 UTF-8 JSON 结果。写入批大小是 `2 × --workers`，默认 2 路推理、每 4 条落盘，正常结束或按 Ctrl+C 中断时会写出已收集的余量。进度分别显示成功、回退、复用和已落盘条数。HTTP 失败会记录状态码和服务端错误消息。

使用相同的 `--output`、输入和推理参数重跑即可从 `checkpoint.jsonl` 续跑。程序会报告读取的成功记录数，发现未写完的末行时会移除该行，并重试失败或未完成的查询。JSONL 中保留历史回退记录。全部处理完后会生成每个查询一行、按 `qid` 排序的 `rerank_scores.jsonl`。更换后端权重或需要全新实验时，使用新的 `--output`，并通过 `--candidates` 指向已有候选文件。

## 产物与指标

| 阶段 | `output/` 推理产物 | `results/` 评估产物 |
|---|---|---|
| 编码 | `retriever/<数据集>/<编码器>/encode/embeddings.npz` | — |
| 固定权重检索 | `retriever/<数据集>/<编码器>/retrieval/topk_candidates.jsonl` | `retrieval/metrics_retrieval.json` |
| 全局权重搜索 | `retriever/<数据集>/<编码器>/retrieval_grid/topk_candidates.jsonl` | `retrieval_grid/metrics_retrieval.json`、`gridsearch.json` |
| 逐查询权重搜索 | `retriever/<数据集>/<编码器>/retrieval_query/<组别>/topk_candidates.jsonl` | `retrieval_query/metrics_ablation.json` |
| 重排推理 | `reranker/<数据集>/<编码器>/rerank/<方式>/<模型>/rerank_scores.jsonl`，Listwise 另有 `checkpoint.jsonl` | — |
| 重排评估 | — | 对应的 `reranker/<数据集>/<编码器>/rerank/<方式>/<模型>/` 下写入 `rerank_rankings.jsonl` 和 `metrics_rerank.json`，Listwise 另有 `metrics_localization.json` |

使用默认目录时，MMDocIR 的 Qwen Listwise 推理产物在 `output/reranker/mmdocir/Qwen3VLEmb8B/rerank/listwise/Qwen/Qwen3.8-27B-FP8/`，评估产物在 `results/reranker/mmdocir/Qwen3VLEmb8B/rerank/listwise/Qwen/Qwen3.8-27B-FP8/`。使用默认检索候选全量运行或续跑时，在项目根目录执行 `bash run.sh listwise --dataset-name mmdocir --topk 10`。

新推理文件包含原始检索顺序。Pointwise 评估根据模型分数排序，同分沿用检索顺序。Listwise 评估使用已保存的模型顺序和证据框。评估默认处理文件中的全部查询，`--scores` 可指定其他位置的推理文件。旧推理文件需要配套的原始检索候选，可通过 `--candidates` 指定。使用非默认编码器、重排模型或输出目录时，评估阶段传入对应的 `--embedding-model-name`、`--reranker-model-name` 或 `--output`。

`--output output/<实验名>` 对应 `results/<实验名>`。其他输出路径以其目录名在 `results/` 下建立子目录。重复运行同一配置会覆盖对应文件，做对照时可给每组指定独立的 `--output`。

`Hit@K` 表示至少命中一个证据页，`Recall@K` 表示命中的证据页比例，`RecallAll@K` 表示命中全部证据页。`IoU@0.5` 在召回且带有效框的标注页上计算，`end_to_end_IoU@0.5` 将未召回的标注页计为失败。DocScope 另报 `fact_coverage@0.5`，每条事实命中至少一个可接受的区域即记为覆盖。

历史 MMDocIR 实验见[报告索引](report/README.md)。报告记录当时的 API 实现与自适应加权等实验；当前 CLI 使用本地权重和全局图像权重，不包含这些历史功能。
