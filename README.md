# astrbot_plugin_media_memory

按需媒体记忆：归档对话中出现过的图片与视频证据，生成可检索的图片档案和视频笔记，让模型之后还能「想起」并查看它们。

- 当前版本：**v0.7.0**
- 许可证：MIT License（见 [LICENSE](LICENSE)）
- 包名：`astrbot_plugin_media_memory`

## 功能

- **图片档案**：当图片消息已经进入模型请求时，归档原始附件与元数据（按会话 UMO 隔离）。
- **短描述与检索**：可为归档图片生成模型短描述；`recall_image` 按 ID / 关键词 / 语义候选（再退到同义改写）取回旧图。
- **OCR 读字**：可选外部 OCR 服务读小字/表格；支持固定网格局部放大（`zoom_image`）。
- **视频笔记**：对当前消息里的 B站视频或符合条件的 QQ 视频附件，后台分析（下载/转写/抽帧/OCR），由当前会话模型生成笔记；`recall_video` 按 ID/关键词/时间点读取证据。
- **自动通知**：视频笔记就绪后可调用 AstrBot 的 `wake_main_agent` 在本会话自动接着汇报（可关）。
- **容量与保留**：置顶、TTL、数量/容量上限；不同会话互不可见。

## 前置条件：外部服务（均不在本仓库）

| 服务 | 默认地址 | 用途 | 不部署时的影响 |
|---|---|---|---|
| OCR / 视频分析服务 | `http://127.0.0.1:8770`（`service_url`） | `GET /health`、`POST /v1/ocr` 读字；`POST /v1/video/analyze` 等做转写/抽帧/OCR | 图片仍可归档与短描述检索，但 `read_image_text` 不可用；视频分析不可用 |
| 内容提取器 | `http://127.0.0.1:8765`（`video_extractor_url`） | 与 `link_parse` 相同的契约 v1：解析/下载 B站视频 | 视频分析不可用；图片功能不受影响 |

这两个服务需要你自行部署兼容实现。本插件只负责编排、存储、检索与向当前会话模型提问。

## 环境与依赖

- AstrBot **≥ 4.30.0**（在 4.30.5 上验证），Python ≥ 3.12。
- 无额外 requirements（`Pillow`、`mcp` 由 AstrBot 4.30.x 自带）。
- 图片短描述与语义检索使用**当前会话的主模型**（不额外配置 provider）。

## 安装

1. AstrBot WebUI → 插件 → 从 GitHub 安装 `https://github.com/love240227/astrbot_plugin_media_memory`；或把仓库放到 `AstrBot/data/plugins/astrbot_plugin_media_memory/`。
2. 重启 / 重载插件。
3. 按需配置 `service_url`、`video_extractor_url`；不配置 OCR 时图片基础功能仍可用。

## 工具（由模型调用）

| 工具 | 用途 |
|---|---|
| `read_image_text` | 用 OCR 读已归档图片里的文字（需要 8770 服务） |
| `recall_image` | 按 `image_id`、文字线索、`query` 或 `recent=true` 取回本会话的旧图 |
| `zoom_image` | 对图片固定网格放大局部再读（单轮有次数上限） |
| `remember_image` | 主动记录/标记一张图片 |
| `watch_video` | 提交 B站视频或 QQ 视频附件做后台分析，立即返回（入队） |
| `recall_video` | 按 `video_id` / 关键词 / 时间点取回本会话视频笔记与证据 |

## 关键配置

| 配置键 | 默认 | 说明 |
|---|---|---|
| `enabled` | `true` | 总开关 |
| `service_url` | `http://127.0.0.1:8770` | OCR / 视频分析服务地址 |
| `ocr_timeout_seconds` | 见配置页 | 单张 OCR 等待上限 |
| `retention_days` / `max_images` / `max_images_mb` | `30` / `500` / `500` | 未置顶图片的保留天数与上限 |
| `max_archive_mb` / `max_image_pixels` | 见配置页 | 单张可归档图片的大小/像素上限 |
| `caption_enabled` | `true` | 是否为归档图片自动生成模型短描述 |
| `query_rewrite_enabled` / `semantic_recall_enabled` | 见配置页 | 关键词搜不到时的兜底（同义改写 / 语义候选） |
| `video_enabled` | `true` | 视频分析总开关 |
| `video_extractor_url` | `http://127.0.0.1:8765` | 内容提取器地址 |
| `video_auto_notify_enabled` | `true` | 笔记就绪后是否自动唤醒会话汇报 |
| `video_max_duration_s` / `video_max_source_mb` | 见配置页 | 视频时长 / 源文件大小上限 |
| `video_max_frames` / `video_quality` | 见配置页 | 关键帧数量 / 清晰度 |
| `video_session_per_hour` / `video_queue_max` | 见配置页 | 每会话每小时任务数 / 全局排队上限 |

完整项（含敏感度/检索上限/保留期）见插件配置页或 `_conf_schema.json`。

## 自检

```powershell
python -m pip install "astrbot==4.30.5"
python -X utf8 -B tests/selftest.py
python -X utf8 -B tests/caption_core_test.py
python -X utf8 -B tests/store_caption_test.py
python -X utf8 -B tests/query_rewrite_test.py
python -X utf8 -B tests/semantic_recall_test.py
python -X utf8 -B tests/video_core_test.py
python -X utf8 -B tests/video_store_test.py
python -X utf8 -B tests/video_pending_test.py
python -X utf8 -B tests/video_worker_test.py
python -X utf8 -B tests/video_notify_test.py
```

上述 10 个离线脚本在 CI 中全部运行；`tests/live_ocr_check.py` 需要真实 OCR 服务，不在 CI 中运行。

## 数据与隐私

- 数据目录：`AstrBot/data/plugin_data/astrbot_plugin_media_memory/`（`media.sqlite3`、图片原件、视频笔记/关键帧等）。**按 UMO 会话隔离**，不同会话不共享文件与索引。
- 删除操作只删本插件记录与派生文本，不删 AstrBot 事件库副本、QQ 或大模型服务方的记录。
- 短描述/改写/笔记由模型生成，可能出错，仅作检索线索；模型看到的仍是原图/转写证据。

## 已知限制

- 视频只支持 B站链接与 QQ 视频附件，不支持抖音、本地路径、更早历史链接、跨会话素材。
- 需要外部 8770 与 8765 服务才能完整使用 OCR / 视频功能。
- 详细开发记录与设计依据见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)。

## 许可证

本项目使用 **MIT License**，详见 [LICENSE](LICENSE)。
