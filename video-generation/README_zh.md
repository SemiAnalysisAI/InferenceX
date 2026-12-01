# 视频生成测试工具

[English](README.md) | **中文**

本目录是 `video-generation` 基准场景的客户端与服务端：MiniMax-H3 由一个
diffusion 引擎在单节点上提供服务，选定的冻结 YAML 工作负载按每个配置的并发度发送，每段生成的视频都会被解码并校验，每个单元的
测量窗口会发布给 srt-slurm 的原生 GPU 功耗遥测。

调度与结果由 InferenceX 负责。`inferencex-e2e/configs/nvidia-master.yaml`
与 `amd-master.yaml` 声明部署（`h3-bf16-<sku>-<engine>-video`），`infx.matrix` 根据
`perf-changelog.yaml` 生成计划，`run-sweep.yml` 通过 `benchmark-tmpl.yml`
运行 `video` 桶，`python -m infx.launch run` 走 `srt-video` 路径：
`benchmarks/single_node/srt-slurm-recipes/h3/` 下的 SKU 配方通过
`python3 -m infx.bench video serve` 把引擎作为 generic service 启动，
并以 `benchmark.type: custom` 运行 `python3 -m infx.bench video client`。
本目录以 `/video-package` 挂载进任务。H100、H200、B200 与 MI355X 选用
`h3-v2.yaml/release-v1`，在 C1 测量 20 个不同 prompt。
产物身份、复用校验与合并后发布见
[原生视频交付](../inferencex-e2e/docs/video-generation.md)。

## 入口

原生入口 `python3 -m infx.bench video` 直接调用 `evaluator.srt_selected`。
两个动作都会先加载 `specs/` 中选定的 spec 与集合，并核对其 `plan_sha256`
与绑定值一致。

- `serve` 记录封存的服务端 spec 与启动信息，然后在任务的 GPU 上 exec
  引擎（`sglang` 或 `vllm-omni`）。
- `client` 对服务端点以并发度 1 运行同一计划（校验后的行只携带这一个
  `CONC_LIST`），写入 `gpu/c1/` 单元并发布其测量窗口。

任务结束后，launcher 运行 `python -m evaluator.cli srt-finalize`，把各单元、
其功耗校验边车与服务端记录合并为仪表盘摄入的
`h3-results-<run>-<attempt>-<recipe-fingerprint>` 包。

`specs/video_spec.py` 加载 YAML 工作负载、校验并对选定计划做哈希；
`infx.srt_slurm.video` 在绑定测试点时导入它。

离线 Diffusers 参考媒体使用[固定依赖与生成命令](reference/README.md)。
参考生成与服务延迟测试分开，跨引擎质量仍为未评估。

[`specs/h3-v2.yaml`](specs/h3-v2.yaml) 提供独立的 H3 5 秒、20 个不同
prompt 合同，集合选择器为 `release-v1`。请求使用 49 次去噪更新，预期输出
124 帧，warmup prompt 与测量集不重叠。runner 按引擎发送显式 H.264 参数，
并把编码策略计入计划哈希。媒体解码验证可观察的流属性，并从 x264 的 SEI
头读取 CRF 和 preset 固定的参数加以核对。计划只能使用这项检查能核对的
preset。实际编码器实现和跨引擎质量仍需单独证据。比较器将跨引擎质量标为未评估；
同实现数值检查则要求封存的镜像、启动命令、环境、GPU 和算法身份一致。

## 参考 PSNR

[Video Quality](../.github/workflows/video-quality.yml) 在 Run Sweep 结束后，
以 Diffusers 参考视频为基准，为每段测量视频计算 PSNR。它在 GitHub 托管的
runner 上运行 main 分支的代码，sweep 的 `h3-results-*` 产物只作为数据读取。
每个工作负载有一个描述文件，记录参考视频所在的 release、生成参数与实现身份，
以及每个 case 的 prompt、seed、MP4 的 SHA256 和字节数：MiniMax-H3 用
[`reference/h3-v2.json`](reference/h3-v2.json)，H100 与 H200 上的 Wan2.2-T2V-A14B 用
[`reference/wan22-hopper.json`](reference/wan22-hopper.json)。Wan2.2 引擎在 GPU 上生成
初始噪声，不同代 GPU 生成的噪声不同，因此 Wan2.2 描述文件在 `hardware` 中列出所覆盖的
runner SKU。任务对每个描述文件先下载 release 资源，哈希与描述文件不一致的资源直接拒绝，然后运行：

```bash
python -m evaluator.cli score-quality <artifact-id>=<bundle.zip|dir> ... \
  --descriptor reference/h3-v2.json --references <release-mp4-dir> \
  --run-id <run> --source-revision <git-sha> --output <new-dir>
```

每个描述文件只为同一模型的 bundle 评分；列出 `hardware` 时，只为封存的 `ci.json` 中
runner 名以这些 SKU 开头的 bundle 评分。只有记录的 prompt、seed、模型与生成参数都与描述文件一致时才评分，随后由
`compare_media` 比较全部解码帧。其余视频列在 `unscored` 中并注明原因：
`invalid_candidate`、`checksum_mismatch`、`no_reference`，或 `settings_mismatch`
及不一致的字段。评分前先从封存的 manifest 与 `ci.json` 读取模型和 runner SKU，因此属于其他描述文件的 bundle 即使损坏也不会列入。属于本描述文件但无法读取的 bundle 列在 `unreadable` 中，其余 bundle 照常评分。
每个部署只取不晚于该 attempt 的最新 bundle。`h3-quality-<run>-<attempt>` 与 `wan22-hopper-quality-<run>-<attempt>` 产物各自包含
`quality.json`、描述文件副本和 `SHA256SUMS`，只在运行中有该描述文件覆盖的 bundle 时上传。PSNR 只衡量相对单一参考实现的技术保真度，因此
`quality_status` 仍为 `unjudged`。如需为较早的运行补算，按其 `run_id` 与
`run_attempt` 手动触发该 workflow。

仪表板上的[质量指南](https://inferencex.semianalysis.com/zh/vgx/quality)说明如何用这些分数
评估有损加速，并按 GPU 展示一次已发布运行中每段视频的 PSNR。

## 本地检查

```bash
cd video-generation
PYTHONPATH=../inferencex-e2e uv run --no-project --python 3.12 \
  --with 'av==16.1.0' --with 'numpy==2.3.5' \
  --with 'pyyaml>=6,<7' --with 'pytest==9.2.0' python -m pytest -q
```

[Test Video Harness](../.github/workflows/test-video-harness.yml) 会在相关
变更上运行这些 CPU 检查。它们不调用模型、调度器或 GPU；sweep 产物才是验收
证据。
