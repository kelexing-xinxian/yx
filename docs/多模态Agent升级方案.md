# 硬件说明书智能体 · 多模态化升级详细方案

> **文档状态**: 待用户确认后方可执行  
> **版本**: v1.0  
> **目标**: 从"单一文字问答"升级为「图文输入·图文输出·演示视频·多Agent协作」的全链路多模态智能体

---

## 一、现状与差距分析（代码已调研）

### 1.1 现有基础（可直接复用）

| 模块 | 文件 | 现状 | 可复用度 |
|---|---|---|---|
| 状态容器 | [state.py](file:///d:/Agent实训/sxxm/src/multiagent/state.py) | 已有 `user_images`、`kb_images`、`web_images`、`ocr_results`、`relevant_images` 字段 | ★★★★★ |
| 调度官 | [orchestrator.py](file:///d:/Agent实训/sxxm/src/multiagent/orchestrator.py) | 已有意图分析+充分性评估+任务路由，可扩展 | ★★★★☆ |
| 多Agent管理器 | [manager.py](file:///d:/Agent实训/sxxm/src/multiagent/manager.py) | 流式 step/token/image/video 事件已完备 | ★★★★★ |
| 检索专家 | [retrieval_agent.py](file:///d:/Agent实训/sxxm/src/multiagent/agents/retrieval_agent.py) | 知识库文本检索 + 百度文搜 + 百度图搜 | ★★★★☆ |
| 视觉专家 | [vision_agent.py](file:///d:/Agent实训/sxxm/src/multiagent/agents/vision_agent.py) | 支持用户上传图 OCR + 描述 + 图片相关性打分 | ★★★★☆ |
| 内容专家 | [content_agent.py](file:///d:/Agent实训/sxxm/src/multiagent/agents/content_agent.py) | 文本回答 + 图片/视频/图表生成已有骨架 | ★★★★☆ |
| 百度文搜 | [baidu_search.py](file:///d:/Agent实训/sxxm/src/multiagent/tools/baidu_search.py) | 已接入百度智能云 OAuth 2.0 + 文搜，DuckDuckGo兜底 | ★★★★★ |
| 百度图搜 | [baidu_image_search.py](file:///d:/Agent实训/sxxm/src/multiagent/tools/baidu_image_search.py) | 已接入百度图搜，有 fallback 爬取 | ★★★★☆ |
| UI 主题 | [theme.css](file:///d:/Agent实训/sxxm/frontend/theme.css) | 浅蓝玻璃拟态主题，含画廊动效 | ★★★★★ |
| 配置体系 | [settings.py](file:///d:/Agent实训/sxxm/config/settings.py) | 已有百度/ModelScope/DashScope/DeepSeek 全套密钥配置 | ★★★★★ |

### 1.2 核心差距（需补齐）

| # | 能力差距 | 表现 | 影响 |
|---|---|---|---|
| G1 | **图文联合检索**缺失 | 知识库仅做文本向量检索，不返回"知识库中内嵌的图片/插图元数据"，`kb_images` 字段始终为空 | 回答时无法引用知识库权威配图，可能AI生成错图（如经验521545的"石榴配香蕉"）|
| G2 | **充分性评估"图文双通道"缺失** | [COMPLETENESS_PROMPT](file:///d:/Agent实训/sxxm/src/multiagent/orchestrator.py#L76) 只看文字，不区分"文字够不够/图片够不够/视频脚本够不够"三个维度 | 资料不足时搜索引擎只补文字，不补图片；触发不了"再搜一轮图片"的逻辑 |
| G3 | **多Agent协作的"资料收集子循环"缺失** | 当前只有"检索→评估→内容生成"的单轮线性流程，没有调度官→检索专家→视觉专家→调度官…反复迭代直到图文均达标的闭环 | 用户场景2"资料不足时多Agent协作查找+评估+再查"无法实现 |
| G4 | **图文结合的答案排版不规范** | 图片只是拼在回答末尾，没有"[步骤X] → 对应图片N"的结构性对应；缺少标准化的回答章节模板（概述/操作步骤/注意事项/附录） | 用户反馈的"规范化、标准化"要求达不到 |
| G5 | **图片语义锚点缺失** | 生成图片仅靠模糊prompt，缺少结构化字段 `{image_type: 产品外观图/接口位置图/操作步骤图/对比示意图, anchor_keyword: X5 Pro, USB-C 接口}` （经验521545教训） | 存在"AI生成图片答非所问"的风险 |
| G6 | **视频生成由"图文脚本驱动"未实现** | 当前视频生成是单句prompt，不是"分镜头脚本(每镜旁白+画面描述+持续时间)→转视频"的专业流程 | 生成的视频与文字回答内容不同步，像"外挂" |
| G7 | **TTS磁性女声参数未锁定** | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` 需要明确"有磁性的女性播音员"的 voice preset / speaker 配置 | TTS音色可能不稳定，不满足要求 |
| G8 | **LLM模型未升级到 deepseek-v4-pro** | 配置中默认是 `deepseek-chat`，要求升级为推理更强的v4-pro | 复杂图文编排+方案制定能力上限受限 |
| G9 | **知识库图片入库流程缺失** | 文档解析环节只把文本/表格入库，图片被丢弃（或存磁盘不入库）→ 检索时拿不到知识库原图 | 违背用户"在知识库中查找相应问题的图片和文本"要求 |

---

## 二、升级目标（对齐用户需求）

### 2.1 用户场景拆解

```
场景1 ─ 图文结合知识问答（图文检索→图文生成→图文回答）
  输入: 文字问题 + 可选上传图片
  流程: KB文本检索 + KB图片检索 ─┐
                                 ├→ 充分性评估（文字+图片双维度）
        不足时 ─ 百度文搜+百度图搜 ─┘
                 │
                 ↓ 图文均达标
        内容专家: 规范结构回答 + 锚定图片生成（参考KB/搜索图）
                 │
                 ↓
        输出: 分段图文对 + 溯源引用

场景2 ─ 图文结合 + 演示视频生成（资料不足的子循环）
  输入: 明确要求"视频演示"的问题
  流程: KB检索 ─→ 评估不达标
           │
           ↓ 调度官触发子循环
     ┌→ 检索专家（Web文搜 + 图搜 + KB补充）
     │       ↓
     ├→ 视觉专家（相关性筛选+OCR+描述）  ← 最多3轮
     │       ↓
     └→ 调度官评估：文字充分？图片充分？脚本素材充分？
              │
              ↓ 达标
        内容专家: 1) 生成规范文字答案
                  2) 生成配图（锚定素材）
                  3) 写分镜视频脚本（每镜旁白+画面）
                  4) 脚本→通义万相生成视频
                  5) 旁白→磁性女声TTS合成并合成到视频音轨
```

### 2.2 成功验收标准

| 验收项 | 标准 |
|---|---|
| 图文联动 | 用户上传产品图片+提问时，OCR结果进入RAG上下文，回答能引用图片中的特征 |
| 知识库优先 | 回答里的图片80%优先引用知识库文档内嵌的原图（带溯源角标），没有才百度搜，再没有才AI生成（经验521545） |
| 充分性闭环 | 当知识库回答只有文字无配图时，系统自动百度图搜并进入下一轮评估，而非直接出图 |
| 语义锚点 | 每张AI生成图都带有 `{type, anchor_keyword}` 记录，UI上显示为悬停提示，避免错配 |
| 规范排版 | 回答格式统一：概述→操作步骤（每步可选配图）→注意事项→附录：引用+来源 |
| 视频专业度 | 视频生成前UI会先显示分镜脚本（用户可修改），脚本逐镜转视频后拼接 + TTS磁性女声音轨 |
| 模型配置 | LLM默认 `deepseek-v4-pro`；TTS强制"有磁性女性播音员"预设；图片走 Z-Image-Turbo |
| 端到端稳定 | 3个典型问题（Air3充电/X5 Pro功能/蓝牙耳机配对）全部生成文字+图片+视频（若勾选）|

---

## 三、总体架构图（目标态）

```
                          ┌──────────────────────────────┐
                          │  UI (Gradio 浅蓝主题)         │
                          │  · 文字输入 + 图片上传       │
                          │  · 图文回答分Tab展示         │
                          │  · 视频分镜预览+编辑         │
                          │  · 3个模态开关               │
                          └──────────▲──┬────────────────┘
                                     │  │ event: token/image/video/chart/audio
                                     │  │  + step_start/step_done (时间线UI)
                                     │  ▼
                          ┌──────────────────────────────┐
                          │  MultiAgentManager           │
                          │  · 流式事件编排 + Fallback   │
                          │  · 用户开关→modalities注入   │
                          └──────────┬───────────────────┘
                                     │ graph.stream()
                                     ▼
                          ┌──────────────────────────────┐
┌─────────── 子循环最多3轮 ─│  Orchestrator 调度官        │
│                         │  · 意图分析（7模态标签）    │
│                         │  · 三维充分性评估           │
│                         │     text_score / img_score   │
│                         │     / script_score          │
│                         │  · missing_aspects→关键词    │
│                         └──────┬──────┬──────┬────────┘
│                                │      │      │
│                ┌───────────────┘      │      └──────────┐
│                ▼                      ▼                 ▼
│      ┌────────────────┐    ┌────────────────┐  ┌────────────────┐
│      │ RetrievalAgent │    │  VisionAgent   │  │ ContentAgent   │
│      │ 检索专家       │    │ 视觉专家       │  │ 内容专家       │
│      │                │    │                │  │                │
│      │ · KB文+图检索  │    │ · 用户OCR     │  │ · 规范排版    │
│      │ · 百度文搜     │    │ · KB图+搜图   │  │ · 锚点图片生成│
│      │ · 百度图搜     │    │   相关性筛选  │  │ · 分镜脚本    │
│      │ · missing词    │    │ · 语义锚打标  │  │ · 视频生成    │
│      │   强化搜索     │    │                │  │ · 磁性女声TTS │
│      └───────┬────────┘    └───────┬────────┘  └───────┬────────┘
│              │                     │  返回标注好的图     │ 生成文字/图/视频
│              │ 检索结果 + 评分     │                    │
│              └──────────┬──────────┘                    │
│                         ▼                               │
│                  [ 充分性评估 ]  ───────────────────────┘
│                         │
│             ┌── 有一项不达标？ ──┐
│             是（<threshold）      否（全部达标）
│             │                       │
│             └── iteration++ < 3 ───┘
│                         │
└─────────────────────────┘ （或资料仍不足则搜索引擎兜底）
                          ▼
                    输出最终答案
                 （文字 · 锚定图片 · 演示视频 · 语音）
```

---

## 四、工具与模型配置（按用户指定）

### 4.1 已对齐配置项（settings.py 中已有密钥名，需默认值修正）

| 工具 | 用户指定 | 当前 settings | 修改点 |
|---|---|---|---|
| 搜索引擎 | 百度智能云百度搜索 API | `BAIDU_API_KEY / BAIDU_SECRET_KEY` + OAuth token | **无需新增**，[baidu_search.py](file:///d:/Agent实训/sxxm/src/multiagent/tools/baidu_search.py) 已对接 |
| 图片识别 OCR | OCR（笔误orc → 应是 OCR） | 已有 `BAIDU_OCR_API_URL` + [ocr_tool.py](file:///d:/Agent实训/sxxm/src/multiagent/tools/ocr_tool.py) | **需补**：确认百度OCR general_basic 调通；必要时增加百度"文字识别-高精度版"作为兜底 |
| 语音播报（TTS） | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` · **有磁性女性播音员** · ModelScope API | `MODELSCOPE_TTS_MODEL` 已是此模型 | **需补**：TTS调用时固定 speaker / voice preset / prosody 参数 = "磁性女声 播音腔 语速适中" |
| 图片生成 | `Tongyi-MAI/Z-Image-Turbo` · ModelScope API 或 阿里云百炼 | `MODELSCOPE_IMAGE_MODEL` 已是此模型 | **需补**：优先ModelScope；失败自动回退到 `DASHSCOPE_API_KEY`（百炼）同款模型 |
| LLM 大模型 | `deepseek-v4-pro` | `DEEPSEEK_MODEL = "deepseek-chat"` | **修**：默认值改为 `"deepseek-v4-pro"` |
| 视频生成 | 通义万相（图文驱动） | `DASHSCOPE_VIDEO_MODEL` 已有 wan2.7-t2v | **扩展**：支持"每镜图片+旁白"图文脚本批量驱动视频生成+拼接（必要时用moviepy把多张AI生成图+TTS音轨合成为视频，作为通义万相不可用的兜底）|

### 4.2 LLM 调用入口统一

[deepseek_client.py](file:///d:/Agent实训/sxxm/src/llm/deepseek_client.py)（假设存在，需确认）：
- `DEFAULT_MODEL` 从配置取：`DEEPSEEK_MODEL`
- 提供 `chat_json(prompt, schema)` 封装（自动重试JSON解析），供充分性评估、意图识别、分镜脚本三个强结构化场景使用

---

## 五、详细模块级改造清单（按执行顺序）

> 以下每一条都对应具体文件的具体修改点，避免"空方案"。执行时将按此编号逐条落地并验证。

### 阶段A · 数据层补全（解决 G9 + G1 知识库图片入库+可检索）

| # | 文件/模块 | 改造内容 | 输入/输出契约 |
|---|---|---|---|
| A1 | [ingest.py](file:///d:/Agent实训/sxxm/src/pipeline/ingest.py) + document_parser | 文档解析时，对PDF/Word中内嵌的图片：(1) 保存到 `data/media/kb_images/{doc_id}/img_XX.png`；(2) 提取图片附近标题+说明文字做"图片元数据"；(3) 元数据写入新表 `kb_image_metadata`（MySQL+本地json双写），字段：`doc_id, page, seq, image_path, caption, heading_path, keywords(摘要提取5个关键词)` | 输入: MinerU/docx解析输出；输出: `kb_image_metadata.json` 每行一张图元数据 |
| A2 | [milvus_store.py](file:///d:/Agent实训/sxxm/src/vector_store/milvus_store.py) 或 新增 `src/vector_store/kb_image_index.py` | 对每张知识库图的 `caption + heading_path + keywords` 用 BGE Embedding 建独立的 `kb_images` 向量集合（或同一集合带 `type=image_meta` 标识） | `search_images(query, top_k=5) -> [{image_path, doc_id, score, caption, heading_path}]` |
| A3 | [retriever.py](file:///d:/Agent实训/sxxm/src/rag/retriever.py) · 新增 `retrieve_with_images()` | 同时做 `文本top_k + 图片元数据top_k`，返回 `RAGContext = {text_context, kb_chunks, kb_images}` | 新输出字段 kb_images: list[dict]，和 state.kb_images 对接 |

### 阶段B · 检索专家升级（解决 G1 · 图文双通道检索）

| # | 文件 | 改造点 |
|---|---|---|
| B1 | [retrieval_agent.py](file:///d:/Agent实训/sxxm/src/multiagent/agents/retrieval_agent.py) `_search_knowledge_base` | 除了现有文本检索，追加调用 A2 新增的 `search_images(query)`，结果写入 `state["kb_images"]`（字段：`path, doc_id, heading, caption, score, origin=kb`）|
| B2 | `_search_images`（在 needs_images=True 时）| 需求明确：不仅百度图搜，若 `missing_aspects` 有具体关键词（调度官评估出来），则"用户原query + missing关键词"组成强化query分别搜，例如 `missing_aspects=["USB-C接口位置","指示灯颜色"]` → 分别搜 "Air3 USB-C 接口位置" 和 "Air3 充电指示灯" 两张图 |
| B3 | 新增 `_download_search_images` | 把 URL 图下载到 `data/media/web_images/{ts}_{hash}.jpg`，失败则保留URL并标记 `downloaded=False`；后续视觉专家只对下载成功的图做OCR/打分 | （避免防盗链/网络抖动导致视觉专家崩溃）|

### 阶段C · 充分性评估与多轮子循环（解决 G2 · G3 三维评估+闭环）

| # | 文件 | 改造点 |
|---|---|---|
| C1 | [orchestrator.py](file:///d:/Agent实训/sxxm/src/multiagent/orchestrator.py) `COMPLETENESS_PROMPT` | 升级 prompt，要求输出三维评分 + 对应缺失关键词：<br>`{"text_score": 0-1, "image_score": 0-1, "video_script_score": 0-1,`<br>` "missing_keywords": {"text":[..], "image":[..], "video_script":[..]},`<br>` "needs_more_search": bool, "missing_aspects": [...]}` |
| C2 | `assess_completeness()` 逻辑 | 启发式兜底：如果 `len(kb_images)+len(web_images)=0 AND ("image" in modalities)` → 强制 `image_score=0.2, needs_more_search=True` |
| C3 | state.py · 新增字段 | `missing_keywords: dict[str, list[str]]`（text/image/video_script 三组）、`search_round_reports: list[dict]`（每轮摘要供UI显示）|
| C4 | graph.py 路由 | `completeness_assessed` 阶段，若 `needs_more_search AND iteration<3` → 回到 `retrieval` 节点，且下一轮检索用 `state.missing_keywords` 做强化query；路由同时支持并行视觉过滤（若图搜出结果） |
| C5 | manager.py `_predict_next_agent` / 路由 | 支持"retrieval→vision→orchestrator_assess→retrieval再循环"；UI timeline增加"资料补充第N轮"显示 |

### 阶段D · 视觉专家升级（解决 G5 · 语义锚打标 + 相关性筛选）

| # | 文件 | 改造点 |
|---|---|---|
| D1 | [vision_agent.py](file:///d:/Agent实训/sxxm/src/multiagent/agents/vision_agent.py) · 新增 `_tag_semantic_anchor(image_info, question)` | 用LLM（或关键词规则兜底）对每张可用图标注结构化锚点：<br>`{ anchor_keyword: "USB-C接口", image_type: "interface_diagram" }`<br>**image_type 枚举**：产品外观/接口位置/操作步骤/参数对比表/菜单界面/配件清单/结构爆炸图/其他 |
| D2 | `_filter_web_images` + 新增 `_filter_kb_images` | 相关性评分阈值从0.3 提升到 0.5（避免"石榴配香蕉"经验521545），输出到 `state.relevant_images` 时每张都附带上一步的 semantic_anchor |
| D3 | `_compile_relevant_images` | 给三类来源分别标优先级：`origin=kb → rank=1`（优先，经验521545）；`origin=web_search → rank=2`；`origin=ai_gen_pending → rank=3`。内容专家会按 rank 高低选用图片 |
| D4 | 用户上传图片的OCR深度融合 | 在 `ocr_results[path]["full_text"]` 外，`image_descriptions` 用 LLM 提问增强："结合这张Air3的界面图片，回答中是否有需要特别指出的按钮/菜单位置？" → 描述并入后续回答生成上下文 |

### 阶段E · 内容专家升级（解决 G4 · G5 · G6 规范排版+锚点图+视频脚本）

| # | 文件 | 改造点 |
|---|---|---|
| E1 | [content_agent.py](file:///d:/Agent实训/sxxm/src/multiagent/agents/content_agent.py) · 新增 `_build_structured_sections()` | 内容专家生成回答前先定义章节结构：<br>`1 概述`<br>`2 操作步骤（分step1..N，每步含step_text + required_image_type + anchor_keyword）`<br>`3 注意事项`<br>`4 故障排查（可选）`<br>`5 附录：引用来源` |
| E2 | 新 prompt `STRUCTURED_ANSWER_PROMPT` | 显式指令："每个段落最多绑定1张图；优先选用 origin=kb 的图写入 `[图片N: 标题]` 角标标注原图 `(来源：知识库文档《XX》第X页)`；KB无图则用 web 搜图；最后不够才 AI 生成，并在 answer 中注明 `(AI生成示意图：锚点关键词=USB-C接口位置)`" |
| E3 | 图片生成：增强 `_generate_images()` | 调用 [image_gen_tool.py](file:///d:/Agent实训/sxxm/src/multiagent/tools/image_gen_tool.py) 时，**输入不是自由文本**，而是结构化的：<br>`prompt_template = f"{anchor_keyword}，{image_type的中文说明}，产品说明书风格，专业清晰，白底或浅色背景，无水印"`<br>同时生成失败时回退链：Z-Image-Turbo ModelScope → DashScope百炼同款 → 用relevant_images的top图作占位图+UI角标"暂用网络示意图"（避免出问题空白）|
| E4 | 新增 `_build_video_storyboard()` （当 modalities 含 video 时）| 用 `deepseek-v4-pro` 输出严格 JSON 分镜脚本：<br>`{"shots": [{"index":1, "narration":"将USB-C线插入办公本右侧接口", "visual":"特写镜头，展示一只手拿起USB-C线缆对准办公本右侧USB-C接口插入，背景为干净桌面，产品为科大讯飞智能办公本Air3，银灰色金属质感，光线明亮柔和", "duration_s":5, "required_images":["插入动作特写", "机身右侧USB-C接口特写"]}]}` |
| E5 | 视频脚本UI交互前验 | 生成脚本后作为 `event: video_script` yield 回前端展示（可折叠/用户可点击"确认并生成"或"编辑后再生成"）；这样"详细的方案"在UI上是可见的可审阅环节，符合用户"然后制定详细的方案，为用户完成任务"这一表述 |
| E6 | 视频生成驱动：`_generate_videos()` 由脚本驱动 | 逐 shot 调通义万相（wan2.7-t2v），`prompt=visual`，`duration=duration_s`；若通义不可用，**兜底链路**：调用 Z-Image 为每 shot 生成1张关键帧（visual作prompt） + 用 `moviepy` 做2D平移/缩放转场 + TTS旁白合成音轨 | （兜底非常重要，避免通义额度耗尽时功能完全不可用）|

### 阶段F · 语音专家升级（解决 G7 · 磁性女声锁定）

| # | 文件 | 改造点 |
|---|---|---|
| F1 | [tts_tool.py](file:///d:/Agent实训/sxxm/src/multiagent/tools/tts_tool.py) + audio_agent.py | `MODELSCOPE_TTS_MODEL` 固定为 `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`；调用时传参：`speaker_id / voice_preset = "female_magnetic_anchor"` 或显式 instruction="一位有磁性的女性播音员，语速适中，清晰专业，适合产品说明书朗读"；输出采样率 24kHz+；保存为 mp3/aac |
| F2 | 新增 `_mix_audio_to_video(video_path, audio_path)`（moviepy）| 把F1合成的TTS音轨 与 E6 生成的视频画面合成，最终输出 `data/media/videos/gen_{ts}_with_audio.mp4`，这才是UI展示用的视频 |
| F3 | 音频专家也处理纯文字回答的语音（保留现有） | （无改造，仅确认） |

### 阶段G · LLM配置与统一（解决 G8）

| # | 文件 | 改造点 |
|---|---|---|
| G1 | [settings.py](file:///d:/Agent实训/sxxm/config/settings.py) L88 | `DEEPSEEK_MODEL = _env_str("DEEPSEEK_MODEL", "deepseek-v4-pro")` （默认值从 deepseek-chat 改为 v4-pro）|
| G2 | 所有需要结构化输出的地方（orchestrator意图/评估、content章节/脚本、视觉锚点打标） | 统一走 DeepSeekClient.chat_json() 封装，带3次JSON解析重试 + regex 反抽取兜底 |

### 阶段H · UI展示与交互（确保用户可感知全链路）

| # | 文件 | 改造点 |
|---|---|---|
| H1 | [app.py](file:///d:/Agent实训/sxxm/app.py) · 聊天输入区 | 确认图片上传 `gr.File(file_types=["image"], file_count="multiple")` 已正确绑定到 `user_images` 并通过 chat_multiagent 传进 manager（之前单Agent链路需核对）|
| H2 | app.py 多模态输出区 · 图片Tab | 每张图下方/悬停显示：① 来源角标（"知识库《Air3使用手册》P12"/"百度图搜：来源URL"/"AI生成：锚点=USB-C接口·类型=接口位置图"）②下载按钮 ③ 在回答中定位对应段落（点击跳转到对应[图片N]标记）|
| H3 | app.py · 新增视频脚本预览卡片 | 接收 event:video_script，渲染可折叠卡片（逐镜展示"旁白/画面描述/时长"）+【确认并生成视频】【编辑（填prompt覆盖）再生成】两按钮；用户确认后再进入E6真正调API生成 |
| H4 | theme.css 多模态卡片强化 | 图片/视频卡片加 shimmer 生成中骨架屏；下载按钮和来源角标用渐变微背景；视频脚本卡片用"时间线"视觉样式（每镜一个竖向节点）|
| H5 | 状态时间线（manager的step事件） | 新增状态徽章文案：`🔍 检索专家 · 补充搜索第2轮 · 强化关键词：USB-C接口`；`👁️ 视觉专家 · 筛选后保留 3/8 张相关图`；`🎬 内容专家 · 等待用户确认分镜脚本…` |

---

## 六、执行顺序与里程碑（8个阶段共41个改造点，分三批交付）

```
批1：基础设施（阶段A+B+C · A1~C5）
  └ 里程碑M1: "知识库图文双通道检索 + 多轮子循环"跑通
     验证：提问"Air3如何充电" → kb_images返回手册内的充电示意图
           资料不足时 → 自动再搜一轮图 → UI状态显示"补充搜索第2轮"

批2：内容生产（阶段D+E+F · D1~F3）
  └ 里程碑M2: "视觉锚打标 + 规范排版 + 视频脚本 + 磁性女声"落地
     验证：每张图都有 semantic_anchor 日志；
           回答分章节；视频脚本JSON合法含逐镜旁白+画面；
           TTS输出为女声播音腔

批3：整合与UI（阶段G+H · G1~H5）
  └ 里程碑M3: "端到端3个典型问题验收" + 兜底链路完整
     验证：3个必测问题 文字/图片/视频（勾选时）全部产出；
           通义万相额度为0时，自动走"关键帧+转场+TTS音轨"兜底链路
```

---

## 七、兜底与风险应对（经验教训总结）

| 风险 | 概率 | 影响 | 应对（已经写入方案）|
|---|---|---|---|
| 百度API密钥未配置 | 中 | 文搜/图搜不可用 | 代码层面：已DuckDuckGo文搜兜底 + 百度图搜爬取兜底 |
| 通义万相（视频生成）额度耗尽或超时 | 高 | 视频功能不可用 | **E6兜底**：Z-Image逐帧生成 + moviepy转场 + TTS合成（完全离线可走）|
| ModelScope Z-Image服务抖动或503 | 中 | AI生图失败 | **E3回退链**：ModelScope→DashScope→搜索图占位→分类占位图（经验521545：错配图不如占位图）|
| AI生成图片语义错配（石榴配香蕉）| 高 | 严重用户不信任 | **D1锚点 + E2优先KB图 + 角标明示来源** 三重防线（经验521545）|
| Milvus KB图片索引未建 | 中 | 阶段A产出的图无法召回 | 提供脚本 `build_kb_image_index.py` 一键补建，并在服务启动时自动检查索引是否存在，不存在则自动跑一次 |
| 视频API单次90s不返回 | 中 | 前端超时 | **H3**：先确认脚本再异步生成，后端生成中持续 yield status "正在生成第N镜/M镜"，完成后推送 `event:video` |

---

## 八、3个端到端验收用例（里程碑M3必过）

| # | 输入（多模态模式，三开关全开） | 期望输出 |
|---|---|---|
| TC1 | 问题：`Air3 如何充电？` 不上传图片 | 文字：分"连接电源/充电状态指示/注意事项"三章，每步规范<br>图片：至少1张（优先知识库《Air3使用手册》的USB-C位置图，百度图搜兜底，最次AI生成USB-C接口特写）<br>视频：分镜（取线→对准→插入→指示灯解释→注意）+ 磁性女声旁白合成音轨 |
| TC2 | 问题：`X5 Pro 支持哪些功能？` 不上传图片 | 文字：按功能分类列点（手写/办公/会议/AI）+ 对比表格<br>图片：产品外观图（知识库）+ 关键功能操作界面示意图（2张以上）<br>视频：功能快速展示（逐镜=各功能截图/动画+概述旁白）|
| TC3 | 问题：`帮我看看这个设备怎么配对？`<br>**上传**一张蓝牙耳机Air2或类似产品的照片（手机相册随便一张TWS耳机图） | OCR结果并入上下文；描述中明确指出"根据您上传的TWS耳机外观图，这是类似Air2的双耳真无线耳机"<br>配图：①用户上传图缩略图（角标=用户上传）+②知识库《Air2配对指南》配对示意图<br>视频：开盖→手机蓝牙→点"iFLYTEK Air2"连接 三步演示 |

---

## 九、需要您确认的 7 个决策点 ⚠️（执行前必答）

请您对以下 7 点逐条确认（或提出修改建议）：

1. **执行范围**：是否采纳 阶段A→H 全部 41 个改造点？ 还是只做一部分（如只做"图文问答不做视频"）？
2. **兜底视频生成**：兜底方案使用 moviepy 合成（需要 `pip install moviepy`，并需要用户本地有 ffmpeg）—— 您的机器是否已装 ffmpeg？若未装，是否允许方案自动 `choco install ffmpeg` 或下载便携版？
3. **知识库图片解析（阶段A）**：当前已有一批已入库的 PDF/Word。是否允许对这些已入库文档**重新跑一次解析**以抽取内嵌图片？会花费几分钟到几十分钟，是否接受？
4. **视频脚本人工确认**（H3）：生成视频前弹出"脚本预览+确认/编辑"环节，会多一步交互，但可避免"生成的视频完全不想要"的浪费。您接受这个交互流程吗？还是希望"直接用脚本自动生成，不确认"？
5. **TTS磁性女声预设**：Qwen3-TTS-1.7B 的"女性磁性播音员"需要通过 instruction 或 speaker_id 控制。若 ModelScope 实际调用时返回的音色不满意，是否允许我们在代码里预设 2~3 套 voice instruction 候选并让您在 UI 设置里快速切换？
6. **百度OCR vs 多模态LLM OCR**：OCR我们倾向百度通用OCR（对接简单、中文强），但部分手写/复杂场景可能识别不到。备选方案是用 DeepSeek-VL（多模态大模型）做图片描述补充识别——两种都跑，结果合并。是否接受？（会额外消耗少量多模态token）
7. **执行方式**：您希望我现在就**按方案开始落地（先批1，再批2、批3）**，每批完成后给您演示？还是您先把方案转给同事评审后，我们下周再开工？

> 📝 答复建议模板：
> `1. 采纳全部 / 仅做XX；2. 已装ffmpeg/未装可自动装；3. 允许重跑解析/不允许；4. 要人工确认/不用直接生成；5. 允许切换预设；6. 两者都跑/只用百度OCR；7. 立即落地/评审后再说`

---

（文档完 · 待用户确认）
