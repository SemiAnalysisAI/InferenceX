# 提交 VideoGenX 厂商预览结果

[English](PREVIEW_SUBMITTING.md) | **中文**

厂商预览结果是硬件厂商在自有系统上测得的结果，Huawei 提交 Ascend 950PR 的方式即是如此。
它在 `/vgx` 上显示为带 Preview 标签的点，与同一冻结工作负载的官方结果并列。它不会进入官方
History，不会获得 `/use` 评论，也不会取代 sweep。官方结果请改按 [SUBMITTING.md](SUBMITTING.md)
提交。

| 步骤 | 负责方 |
| --- | --- |
| [1. 运行冻结工作负载](#1-运行冻结工作负载) | 厂商 |
| [2. 组装 bundle](#2-组装-bundle) | 厂商 |
| [3. 检查 bundle](#3-检查-bundle) | 厂商，随后由维护者复核 |
| [4. 提交](#4-提交) | 厂商 |
| [5. 导入与审核](#5-导入与审核) | 维护者提交 InferenceX-app PR |
| [6. 展示](#6-展示) | InferenceX owner 批准该 app PR |

## 1. 运行冻结工作负载

针对你的引擎，按每个芯片数各运行一次 `evaluator/runner.py`，并发度为 1，使用
[`specs/`](specs/README.md) 中已发布的集合：MiniMax-H3 用 `h3-v2.yaml/release-v2`，
Wan2.2 用 `wan22-v2.yaml/release-v1`。不要缩减集合。重复次数或 warmup 次数不同的计划
哈希也不同，检查无法通过。

- 将 `runtime_revision` 设为引擎在公开仓库中的 40 字符 commit。
- 将 `hardware_label` 设为 `<hardware name> x<chip count> / <PRECISION>`，例如
  `Ascend 950PR x8 / BF16`。
- 每段测量视频都必须有效，并保留解码得到的 `media.video.duration_seconds`，仪表盘的每小时视频秒数轴依赖该值。`status` 不是 `complete` 的运行不能作为预览结果。
- 与官方运行一样，引擎不得使用 step caching、量化、LoRA 或 sparse attention。

## 2. 组装 bundle

把各运行文档放进同一个以 bundle ID 命名的目录，格式为
`<vendor>-<hardware>-<yyyymmdd>`：

```text
huawei-ascend950pr-20261213/
  manifest.json
  1/run.json
  2/run.json
  4/run.json
  8/run.json
```

每个 `run.json` 都按 runner 写出的原样复制。目录中的每个文件都必须列在 manifest 中，
且不得有链接文件。

| 字段 | 取值 |
| --- | --- |
| `schema_version` | `1` |
| `preview` | `true` |
| `id` | 目录名 |
| `vendor` | 提交方组织 |
| `hardware.sku` | InferenceX 硬件键，例如 `ascend950pr` |
| `hardware.interconnect` | 芯片间互连，例如 `UB` 或 `NVLink` |
| `precision` | 小写的模型精度，例如 `bf16` |
| `engine.name`、`engine.repo`、`engine.revision` | 引擎名、公开的 `https://` 仓库、40 字符 commit |
| `model.id`、`model.revision` | checkpoint 及其 40 字符 revision，与计划中记录的一致 |
| `workload.id` | `<spec file>/<release set>` |
| `workload.frozen_spec_sha256` | 该集合的 `plan_sha256`，由 `python specs/video_spec.py specs/<spec file>` 打印（不是其 `spec_sha256`） |
| `runs[]` | `chip_count`、`run_json`（`<chip_count>/run.json`）及文件字节的 `run_json_sha256` |
| `evidence[]` | 可选的附加文件（`path`、`sha256`），例如设备清单输出 |
| `contact` | GitHub 账号或团队名，不得使用邮箱地址 |
| `submitted_at` | 带 UTC 偏移的 ISO 8601 时间 |

[`previews/example-h100-20261213/`](previews/example-h100-20261213/) 是一个完整的
SYNTHETIC（合成）bundle。其中数字均为虚构，并非真实提交。

## 3. 检查 bundle

在 `video-generation` 目录下运行：

```bash
uv run --no-project --python 3.12 --with 'pyyaml>=6,<7' \
  python -m evaluator.cli preview-check path/to/huawei-ascend950pr-20261213
```

该命令打印一份 JSON 报告，`status` 为 `valid` 时以 0 退出。它检查：

- manifest 恰好包含上表中的字段，且取值格式正确（导入工具还会按 InferenceX 硬件注册表检查
  `hardware.sku`）；
- 每个运行文件都存在、只列出一次，且与其 `run_json_sha256` 一致；
- 每个运行记录的计划哈希等于其 `plan_sha256`，且与指定的已发布集合相同；
- 每个运行均为 `complete`、并发度 1 的闭环测试，从提交请求计时到媒体下载完成，
  且每段计划内的测量视频都有效、有计时并带有解码时长；
- 每个 `hardware_label` 写明其芯片数和 manifest 中的精度；
- 每个运行的引擎与模型 revision 与 manifest 一致；
- 每个 evidence 文件都与其哈希一致，且没有未列出的文件。

`private_fields` 列出仪表盘从不显示的值：端点主机、任意 URL 中的内网主机和 IP 地址、本地绝对路径、
provider 任务 ID 以及请求错误的自由文本。它们不会导致检查失败，但正因为有这些值，原始 bundle 不进入公开仓库。

该检查独立于官方 CI。它不运行 sweep，也不会使结果可复用。

## 4. 提交

将 bundle 以 zip 形式通过共享的厂商频道或文件夹私下发送给 SemiAnalysis。不要提交包含
原始运行文档的公开 PR。请告知 bundle ID 和 `preview-check` 的输出。

## 5. 导入与审核

维护者重新运行 `preview-check`，然后在 InferenceX-app 中导入该 bundle：

```bash
cd packages/app
bun run vgx:preview path/to/huawei-ascend950pr-20261213
```

导入器会对同样的文件重新计算哈希，只写入 History 使用的字段，不含主机、路径或联系方式。
其输出放进一个附带 `/vgx` 截图的 InferenceX-app PR 供审核。

## 6. 展示

InferenceX owner 批准并合并该 app PR 后，`/vgx` 会显示带 Preview 标签的点。只有当官方
History 中存在同一工作负载的已批准结果时，这些点才会出现；它们不会进入 History 及其 CSV，
也不参与任何官方比较。
