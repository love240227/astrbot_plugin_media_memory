# astrbot_plugin_media_memory

按需媒体记忆：归档对话中出现过的图片与视频证据，生成可检索的图片档案和视频笔记，让模型之后还能「想起」并查看它们。

- 当前版本：**v0.8.1**
- 许可证：MIT License（见 [LICENSE](LICENSE)）
- 包名：`astrbot_plugin_media_memory`

## 功能

- **图片档案**：当图片消息已经进入模型请求时，归档原始附件与元数据（按会话 UMO 隔离）。
- **短描述与检索**：可为归档图片生成模型短描述；`recall_image` 按 ID / 关键词 / 语义候选（再退到同义改写）取回旧图。
- **OCR 读字**：可选外部 OCR 服务读小字/表格；支持固定网格局部放大（`zoom_image`）。
- **视频笔记**：对当前消息里的 B站视频或符合条件的 QQ 视频附件，后台分析（下载/转写/抽帧/OCR），由当前会话模型生成笔记；`recall_video` 按 ID/关键词/时间点读取证据。
- **自动通知**：视频笔记就绪后可调用 AstrBot 的 `wake_main_agent` 在本会话自动接着汇报（可关）。
- **容量与保留**：图片配额按会话（默认每会话 500 张/500MB），另有全库封顶（默认 2000 张/2000MB，只拒绝新增、不淘汰其他会话）；置顶默认仅管理员、上限每会话 50/全库 200（历史置顶保留）；视频笔记配额按会话（默认 200 条/1GB），启动清理一次并按周期（默认 60 分钟，可配 0 关闭）在运行期继续清理；不同会话互不可见。
- **安全边界**：`media.sqlite3` 的 `schema_version` 在打开前只读校验，高于本插件支持版本或非法时拒绝加载且不修改数据库与 `archive/`（fail-closed）。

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
| `remember_image` | 置顶/取消置顶/删除本会话的一张图片：`action="pin"`（缺省）/`"unpin"`/`"delete"`；置顶与删除默认仅管理员可做（`pin_admin_only` / `image_delete_admin_only` 可配置放开），置顶受上限约束 |
| `watch_video` | 提交 B站视频或 QQ 视频附件做后台分析，立即返回（入队） |
| `recall_video` | 按 `video_id` / 关键词 / 时间点取回本会话视频笔记与证据 |
| `view_context_image` | 按群聊上下文占位符标注的 `ctximg_...` ID 查看近期未触发群图的临时原图（需开启 `context_image_view_enable`，默认关闭） |

## 关键配置

| 配置键 | 默认 | 说明 |
|---|---|---|
| `enabled` | `true` | 总开关 |
| `service_url` | `http://127.0.0.1:8770` | OCR / 视频分析服务地址 |
| `ocr_timeout_seconds` / `ocr_max_concurrency` | `20` / `2` | 单张 OCR 等待上限（秒）/ 全局 OCR 最大并发数（1~8） |
| `retention_days` / `max_images` / `max_images_mb` | `30` / `500` / `500` | 未置顶图片的保留天数；**每个会话**最多保留的图片条数/体积（MB）；满时只清本会话最久未用的未置顶图 |
| `max_total_images` / `max_total_mb` | `2000` / `2000` | 全库图片总条数/总体积封顶（0=不限）；只在新增归档时检查，超限返回 `quota_full`，**不会跨会话淘汰**旧图 |
| `pin_max_per_umo` / `pin_max_total` | `50` / `200` | 每会话 / 全库最多置顶张数（0=不限）；只拒绝新增置顶，历史置顶保留 |
| `pin_admin_only` / `image_delete_admin_only` | `true` / `true` | 置顶/取消置顶、删除默认仅管理员可做；设为 `false` 放开给所有成员（仍受上限约束） |
| `max_archive_mb` / `max_image_pixels` | 见配置页 | 单张可归档图片的大小/像素上限 |
| `caption_enabled` / `caption_max_concurrency` | `true` / `3` | 是否为归档图片自动生成模型短描述；后台短描述并发上限（1~8） |
| `query_rewrite_enabled` / `semantic_recall_enabled` | 见配置页 | 关键词搜不到时的兜底（同义改写 / 语义候选） |
| `video_enabled` | `true` | 视频分析总开关 |
| `video_extractor_url` | `http://127.0.0.1:8765` | 内容提取器地址 |
| `video_auto_notify_enabled` | `true` | 笔记就绪后是否自动唤醒会话汇报 |
| `video_max_duration_s` / `video_max_source_mb` | 见配置页 | 视频时长 / 源文件大小上限 |
| `video_max_frames` / `video_quality` | 见配置页 | 关键帧数量 / 清晰度 |
| `video_session_per_hour` / `video_queue_max` | 见配置页 | 每会话每小时任务数 / 全局排队上限 |
| `video_max_notes` / `video_max_notes_mb` | `200` / `1024` | **每个会话**最多保留的视频笔记条数/体积（MB）；超限只淘汰本会话最久未用的笔记，总量随会话数增长 |
| `video_prune_interval_minutes` | `60` | 运行期视频清理周期（分钟）；`0`=只在启动时清理一次 |

完整项（含敏感度/检索上限/保留期）见插件配置页或 `_conf_schema.json`。

## 自检

```powershell
python -m pip install "astrbot==4.30.5"
python -X utf8 -B -m compileall -q .
python -X utf8 -B tests/selftest.py
```

`tests/selftest.py` 会自动发现并运行 `tests/` 下全部离线测试脚本（`selftest.py` 及所有 `*_test.py` / `test_*.py`，排除 `_*`/`live_*`/`e2e_*`），并校对每个脚本定义与执行的用例数一致；`tests/live_ocr_check.py` 需要真实 OCR 服务，不在 CI 中运行。也可加 `--self-only` 只跑 `tests/selftest.py` 自身用例，或单独运行任意 `tests/*_test.py`。

## 数据与隐私

- 数据目录：`AstrBot/data/plugin_data/astrbot_plugin_media_memory/`（`media.sqlite3`、图片原件、视频笔记/关键帧等）。**按 UMO 会话隔离**，不同会话不共享文件与索引。
- 本地 SQLite 仅在本地记录 `sender_id` / `requested_sender_id` 等元数据；送入云端 LLM 的工具返回（如 `recall_image`、`view_context_image`、`recall_video`）不包含原始 QQ 号。
- 启动孤儿文件清理在数据库对应表（`images` / `video_notes`）为空而磁盘目录非空时会跳过删除并记录 `WARNING`，防止空库/异常恢复误删归档文件。
- 删除操作只删本插件记录与派生文本，不删 AstrBot 事件库副本、QQ 或大模型服务方的记录。
- 短描述/改写/笔记由模型生成，可能出错，仅作检索线索；模型看到的仍是原图/转写证据。

## 配额、置顶权限与清理（v0.7.1）

- **图片配额**：`max_images` / `max_images_mb` 是**每个会话**的上限（默认 500 张 / 500MB）。满时只淘汰本会话最久未用的未置顶图，不会动其他会话；已置顶的图永远不会因配额被淘汰。
- **全库封顶**：`max_total_images` / `max_total_mb`（默认 2000 张 / 2000MB，`0`=不限）是全局池，只在新增归档时检查；达到封顶后所有会话的新图暂停归档（`quota_full`），**不会**为了腾空间删任何会话的旧图；可取消置顶/删除旧图释放。判定顺序为「全局预检 → 本会话淘汰 → 全局复核」，全局预检不通过时不会先删本会话旧图。
- **置顶上限**：`pin_max_per_umo=50`、`pin_max_total=200`（`0`=不限），只检查新增置顶；历史已置顶（包括超过上限的）保留且可继续更新备注，不会自动取消；取消置顶后按 30 天/配额规则正常清理。
- **权限**：`remember_image` 的 `pin`/`unpin` 默认仅管理员（`pin_admin_only=true`），`delete` 默认仅管理员（`image_delete_admin_only=true`），按 `event.is_admin()` 判定；需要开放给普通成员时可在配置页设为 `false`。`unpin` 保留用户备注；`delete` 删除本插件档案记录与归档原图，不影响 AstrBot 事件库/QQ/模型服务方副本。
- **视频清理**：`video_max_notes` / `video_max_notes_mb` 改为每会话上限（默认 200 条 / 1GB），`prune` 按 UMO 分组 LRU；本版**没有**视频全局封顶，总占用随会话数增长。TTL 与旧 job 清理仍为全局。启动先清理一次，之后每 `video_prune_interval_minutes` 分钟（默认 60，`0`=关闭周期）在后台单线程执行；清理与视频 worker 处理 job 互斥（`activity_lock`），不会误删正在分析的视频帧；`terminate` 会等待进行中的清理结束后才关闭数据库。

## schema 版本保护（v0.7.1）

- 打开 `media.sqlite3` 时，`MediaStore` 在任何写 PRAGMA / DDL / 迁移 / 孤儿清理**之前**只读 `meta.schema_version`：
  - 版本高于本插件支持的 `SCHEMA_VERSION`（当前 4）→ 抛 `SchemaTooNewError`；非整数（如 `abc`、`4.0`、空串）或负数 → 抛 `SchemaVersionError`。插件构造失败，加载失败（fail-closed）：不注册工具/钩子，不写数据库文件，不创建/修改 `archive/` 目录，也不删除任何文件。
  - 缺 `meta` 表、缺版本行、版本 `0`～`3` → 按新库/旧库走幂等迁移（补列 + 视频表），全部成功后最后写入 `schema_version=4` 与 `schema_owner=astrbot_plugin_media_memory`；已是 4 时重开仍会幂等补齐缺失列并刷新 owner（不改数据行）。
  - 迁移中途失败会抛错并关闭连接，旧版本号保持不变，下次打开可重试；部分幂等 DDL 可能已落盘，但不破坏旧数据。
- 运维处置：日志出现 `schema_version=... 高于本插件支持的 4` 或「无法解析」时，**不要手工把版本号改小**，应升级插件到支持该版本的发布，或恢复使用写入该库的旧版插件/升级前备份。升级/降级前建议先备份 `media.sqlite3`、`archive/`、`video/`。
- 说明：该保护只对包含本改动的版本生效（更早的旧代码打开未来版本库时没有这道闸门）；本版不处理 SQLite 文件损坏的隔离/恢复（不属于本次范围）。

## 已知限制

- 视频只支持 B站链接与 QQ 视频附件，不支持抖音、本地路径、更早历史链接、跨会话素材。
- 需要外部 8770 与 8765 服务才能完整使用 OCR / 视频功能。
- 本版视频配额仅按会话，没有视频全局封顶（总占用随会话数增长）；图片全库封顶达到后新图会被拒绝，需要手动取消置顶/删除旧图释放。
- 普通成员默认不能置顶/取消置顶/删除图片档案（可由管理员改配置放开）；历史置顶即使超过新上限也不会被自动取消。
- 详细开发记录与设计依据见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)。

## 许可证

本项目使用 **MIT License**，详见 [LICENSE](LICENSE)。
