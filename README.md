# 硬件说明书 RAG + 智能体平台

科大讯飞硬件产品 **RAG 知识库 + LangChain 智能问答** 平台：文档入库 → 语义检索 → 智能体对话（知识库 + 联网）。

**MinerU 解析 → 智能切块 → BGE 向量化 → Milvus 存储 → Web 检索 / DeepSeek 智能体**

## 功能概览

| 模块 | 说明 |
|------|------|
| **文档入库** | PDF/Word/PPT/图片/MD/TXT，MinerU 或直读 |
| **语义检索** | BGE 向量检索，支持 auto/standard/hyde/rewrite/multi_query + 重排 |
| **硬件智能体** | DeepSeek + LangChain（ReAct / Plan-Solve / Reflection） |
| **智能路由** | 快速 RAG → 混合联网 → 完整 Agent，KB 不足自动联网 |
| **流式体验** | 检索结果先展示，回答流式输出 |
| **MySQL** | 文档元数据、切块、Markdown 原文持久化 |
| **文档目录** | 产品分类与文档树管理 |

## 架构

```
文档 → MinerU/直读 → SmartSplitter → BGE → Milvus
                              ↓
                    Gradio Web UI
                    ├─ 硬件智能体（DeepSeek + 联网）
                    ├─ 语义检索
                    └─ 文档管理
```

## 快速开始

```bash
cd sxxm
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env         # 填入 MINERU / DEEPSEEK / MySQL 等
python app.py                  # 或 start_ui.bat
```

浏览器访问：**http://localhost:7860**

### 必需配置

| 变量 | 说明 |
|------|------|
| `MINERU_API_TOKEN` | Office/PDF 等格式解析 |
| `DEEPSEEK_API_KEY` | 智能体对话 |
| `MYSQL_PASSWORD` | 可选，原数据持久化 |

### 开发 / 测试

```bash
pip install -r requirements-dev.txt
pytest tests/test_router.py -q
npm install && npx playwright test   # UI 冒烟测试（需先启动 app.py）
```

## CLI

```bash
# 入库
python build_knowledge_base.py --file "./data/raw/manual.pdf"

# 检索
python build_knowledge_base.py --search "如何充电" --top-k 5

# 交互检索
python chat.py
```

## 智能体路由说明

`范式=auto` 时按优先级：

1. **快速 RAG** — 知识库高置信命中，单次 LLM
2. **混合/联网检索** — KB 不足、无结果、或需开放信息（如其他产品、学习机）
3. **ReAct Agent** — 复杂多步推理

## 性能调优（`.env`）

| 变量 | 默认 | 说明 |
|------|------|------|
| `AGENT_CHAT_STRATEGY` | standard | 聊天检索策略 |
| `AGENT_CHAT_TOP_K` | 3 | 聊天返回片段数 |
| `BGE_QUERY_CACHE_SIZE` | 256 | 查询向量缓存 |
| `AGENT_WEB_SEARCH_TIMEOUT` | 8 | 联网超时（秒） |
| `AGENT_KB_SUFFICIENT_THRESHOLD` | 0.40 | KB 足够判定阈值 |

## 项目结构

```
sxxm/
├── app.py                    # Gradio Web UI
├── build_knowledge_base.py   # CLI 入库/检索
├── config/settings.py        # 统一配置
├── src/
│   ├── assistant/            # 智能体、路由、工具
│   ├── rag/                  # 检索、缓存、高级策略
│   ├── pipeline/             # 入库管道
│   ├── embedding/            # BGE
│   ├── vector_store/         # Milvus
│   ├── storage/              # MySQL、文档目录
│   └── services/             # 缓存失效等
├── tests/                    # pytest + Playwright
└── frontend/theme.css
```

## License

MIT
