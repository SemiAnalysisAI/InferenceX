# 视频生成测试工具 [实验性]

[English](README.md) | **中文**

本目录是 `video-generation` 基准场景的客户端与服务端。每个任务中：

- 一个 diffusion 引擎在单节点或双节点上为模型（MiniMax-H3 或 Wan2.2）提供服务。
- 选定的冻结 YAML 工作负载按部署 `conc-list` 中的每个并发度发送（当前所有部署均为 C1）；
- 每段生成的视频都会被解码并校验；
- 每个单元的测量窗口会发布给 srt-slurm 的原生 GPU 功耗遥测。

本目录以 `/video-package` 挂载进任务。产物身份、复用校验与合并后发布见
[原生视频交付](../inferencex-e2e/docs/video-generation.md)。

## 调度

调度与结果由 InferenceX 负责：

1. `inferencex-e2e/configs/nvidia-master.yaml` 与 `amd-master.yaml` 声明部署
   （`<model>-<precision>-<sku>-<engine>-video`）。
2. `infx.matrix` 根据 `perf-changelog.yaml` 生成计划。
3. `run-sweep.yml` 通过 `benchmark-tmpl.yml` 运行 `video` 桶。
4. `python -m infx.launch run` 走 `srt-video` 路径。
5. `benchmarks/single_node/srt-slurm-recipes/h3/` 或 `wan22/` 下的 SKU 配方通过
   `python3 -m infx.bench video serve` 把引擎作为 generic service 启动。
6. 配方以 `benchmark.type: custom` 运行 `python3 -m infx.bench video client`。

## 入口

原生入口 `python3 -m infx.bench video` 调用 `evaluator.srt_selected`。
两个动作都会先加载 `specs/` 中选定的 spec 与集合，并核对其 `plan_sha256`
与绑定值一致。

- `serve` 记录封存的服务端 spec 与启动信息，然后在任务的 GPU 上 exec
  引擎（`sglang` 或 `vllm-omni`）。
- `client` 对服务端点以并发度 1 运行同一计划（校验后的行只携带这一个
  `CONC_LIST`），写入 `gpu/c1/` 单元并发布其测量窗口。

任务结束后，launcher 运行 `python -m evaluator.cli srt-finalize`，把各单元、
其功耗校验边车与服务端记录合并为仪表盘摄入的
`h3-results-<run>-<attempt>-<recipe-fingerprint>` 包。

## 工作负载

`specs/video_spec.py` 加载 YAML 工作负载、校验并对选定计划做哈希；
`infx.srt_slurm.video` 在绑定测试点时导入它。

- A100、H100、H200、B200 与 MI355X 选用 `h3-v2.yaml/release-v2`：在 C1 测量 20 个
  不同 prompt。
- Wan2.2 部署选用 `wan22-v2.yaml/release-v1`：以 1280×720 运行同一组 prompt
  和 seed。

[`specs/h3-v2.yaml`](specs/h3-v2.yaml) 提供独立的 H3 5 秒、20 个不同 prompt
合同，集合选择器为 `release-v1` 和 `release-v2`：

- `release-v2` 是与 `wan22-v2.yaml` 共用的长 prompt 集合。
- 两者都使用 49 次去噪更新，预期输出 124 帧，warmup prompt 与测量集不重叠。
- runner 按引擎发送显式 H.264 参数，并把编码策略计入计划哈希。
- 媒体解码验证可观察的流属性，并从 x264 的 SEI 头读取 CRF 和 preset 固定的
  参数加以核对。
- 计划只能使用这项检查能核对的 preset。实际编码器实现仍需单独证据。

## 参考 PSNR

[Video Quality](../.github/workflows/video-quality.yml) 将本仓库 Run Sweep 和
[经批准的外部 PR sweep](SUBMITTING.md#reference-quality-psnr) 的测量视频与
Diffusers 参考视频比较。

参考视频按[固定依赖与生成命令](reference/README.md)离线生成，不计入服务延迟。该任务在
GitHub 托管的 runner 上运行 main 分支的代码，sweep 的 `h3-results-*` 产物只作为
数据读取。

每个[描述文件](reference/README.md#descriptors)对应一个工作负载，即一个 spec 与
一个 set，并记录：

- 参考视频所在的 release、生成参数与实现身份；
- 每个 case 的 prompt、seed、MP4 的 SHA256 和字节数；
- Wan2.2 的描述文件还在 `hardware` 中列出同一 GPU 系列的 runner SKU，该系列
  共用其参考视频的初始噪声。

任务为每个描述文件下载 release 资源，哈希与描述文件不一致的资源直接拒绝，然后运行：

```bash
python -m evaluator.cli score-quality <artifact-id>=<bundle.zip|dir> ... \
  --descriptor reference/<descriptor>.json --references <release-mp4-dir> \
  --run-id <run> --source-revision <git-sha> --output <new-dir>
```

描述文件只为同时满足以下两个条件的 bundle 评分：

- bundle 密封 manifest 中的计划哈希等于描述文件 spec 与 set 的计划哈希；
- 若描述文件列出 `hardware`，该 manifest 中的 runner 名以其中某个 SKU 开头。

其余 bundle 留给各自的描述文件。manifest 无法校验或读取的 bundle 没有已知的
workload，因此每个描述文件都会把它列在 `unreadable` 中。在评分的 bundle 内：

- 只有视频记录的 prompt、seed、模型与生成参数都与描述文件一致时才评分，随后由
  `compare_media` 比较全部解码帧。
- 其余视频列在 `unscored` 中并注明原因：`invalid_candidate`、
  `checksum_mismatch`、`no_reference`，或 `settings_mismatch` 及不一致的字段。
- 无法读取的 bundle 列在 `unreadable` 中，其余 bundle 照常评分。
- 每个部署只取不晚于该 attempt 的最新 bundle。

每个描述文件的 `<artifact>-<run>-<attempt>` 产物包含 `quality.json`、描述文件
副本和 `SHA256SUMS`，只在列出了 bundle 时上传。PSNR 只衡量相对单一参考实现的
技术保真度，不代表跨引擎质量，因此 `quality_status` 仍为 `unjudged`。如需为较早
的运行补算，按其 `run_id` 与 `run_attempt` 手动触发该 workflow。

`score-pairs` 把同一规则用在两个 bundle 之间，而不是与参考视频比较：

```bash
python -m evaluator.cli score-pairs <artifact-id>=<bundle> <artifact-id>=<bundle> \
  --run-ids <run> <run> --pairing repeat|precision-twin \
  --source-revision <git-sha> --output <new-dir>
```

- `repeat` 配对同一 cell 的两次运行，`precision-twin` 配对同一 cell 的两种精度。
- 除此之外，集群、引擎、引擎版本、镜像、GPU 数量和服务端布局必须一致，否则每个视频都列为
  `pairing_mismatch` 并注明不一致的字段。
- 第一个 bundle 填入每对的 `reference`；它缺少的 cell 中的视频列为 `no_reference`。
- `repeat` 给出同一配置两次运行之间的 PSNR，`precision-twin` 的分数应对照它来读。

仪表板上的[质量指南](https://inferencex.semianalysis.com/zh/vgx/quality)说明如何用这些分数
评估有损加速，并按 GPU 展示一次已发布运行中每段视频的 PSNR。

## 本地检查

用离线的 [VideoGenX 事件基准](JUDGE_BENCHMARK.md) 检查自动评判器能看到或听到哪些事件。

```bash
cd video-generation
PYTHONPATH=../inferencex-e2e uv run --no-project --python 3.12 \
  --with 'av==16.1.0' --with 'numpy==2.3.5' \
  --with 'pyyaml>=6,<7' --with 'pytest==9.2.0' python -m pytest -q
```

[Test Video Harness](../.github/workflows/test-video-harness.yml) 会在相关
变更上运行这些 CPU 检查。它们不调用模型、调度器或 GPU；sweep 产物才是验收
证据。

## 提交部署

- [`STANDARD.md`](STANDARD.md)（英文）写明结果计入 VideoGenX v0.1 须满足的规则、
  BF16 精度规则，以及 `main` 上的代码检查到哪一步。
- 新增或修改部署的步骤见 [`SUBMITTING.md`](SUBMITTING.md)（英文）。
