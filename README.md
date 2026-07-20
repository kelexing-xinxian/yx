# 硬件说明书 RAG 知识库

通用硬件产品说明书 RAG 平台：上传文档 → 自动解析入库 → 语义检索，**无需接入大模型**。

**文档解析（MinerU / 直读）→ 智能切块 → BGE 向量化 → Milvus 存储 → Web 语义检索**

## 架构

```
文档（PDF/Word/PPT/Excel/图片/HTML/MD/TXT）
   │
   ├─ TXT/MD ──▶ 直接读取
   │
   └─ 其他格式 ──▶ MinerU API 解析
         │
         ▼
┌─────────────────┐
│  SmartSplitter  │  标题感知切块 + 递归细分 + 元数据
└────────┬────────┘
         ▼
┌─────────────────┐
│  BGE Embedder   │  bge-large-zh-v1.5（1024 维向量）
└────────┬────────┘
         ▼
┌─────────────────┐
│  Milvus Store   │  Zilliz Cloud 向量存储与检索
└─────────────────┘
```

## 环境准备

- Python 3.10+
- [MinerU API Token](https://mineru.net/apiManage/docs)
- Milvus Lite（本地默认）或 [Zilliz Cloud](https://cloud.zilliz.com/)
- 可选：NVIDIA GPU + CUDA（加速 BGE 推理）

### 安装依赖

```bash
cd d:\实训\sy_1
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 配置环境变量

```bash
copy .env.example .env
```

编辑 `.env`，填入真实配置：

| 变量 | 说明 |
|------|------|
| `MINERU_API_TOKEN` | MinerU API 密钥（Office/图片/PDF 等格式解析必需） |
| `USE_MILVUS_LITE` | 本地开发设为 `true`（默认） |
| `MILVUS_LITE_PATH` | 本地向量库路径，默认 `./data/milvus.db` |
| `MILVUS_URI` / `MILVUS_TOKEN` | 生产环境 Zilliz Cloud 连接 |
| `MILVUS_COLLECTION` | Collection 名称，默认 `rag_knowledge_base` |
| `BGE_MODEL_DIR` | BGE 模型本地缓存目录 |
| `CHUNK_SIZE` | 切块最大字符数，默认 500 |
| `CHUNK_OVERLAP` | 切块重叠字符数，默认 50 |
| `GRADIO_SERVER_PORT` | Web 界面端口，默认 7860 |

> **安全提示**：请勿将 API Token 提交到 Git 仓库。`.env` 已加入 `.gitignore`。

## 快速开始

### 1. 从 PDF URL 构建知识库

```bash
python build_knowledge_base.py --url "https://cdn-mineru.openxlab.org.cn/demo/example.pdf"
```

### 2. 从本地文件构建

支持 **PDF、Word、PPT、Excel、图片、HTML、Markdown、TXT** 等格式：

```bash
python build_knowledge_base.py --file "./data/raw/manual.pdf"
python build_knowledge_base.py --file "./data/raw/guide.docx"
python build_knowledge_base.py --file "./data/raw/notes.txt"
```

### 3. 从已有 Markdown 构建（跳过 MinerU）

```bash
python build_knowledge_base.py --markdown "./data/markdown/example.md"
```

### 4. 检索验证

```bash
python build_knowledge_base.py --search "如何充电" --top-k 5
```

### 5. 列出 / 删除文档

```bash
python build_knowledge_base.py --list-docs
python build_knowledge_base.py --delete-doc T2使用说明书
```

## MinerU 接入指南

MinerU v4 API 采用异步模式：提交任务 → 轮询状态 → 下载结果。

### 提交解析任务

```python
import os
import requests
from dotenv import load_dotenv

load_dotenv()

token = os.getenv("MINERU_API_TOKEN")
url = "https://mineru.net/api/v4/extract/task"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {token}",
}
data = {
    "url": "https://cdn-mineru.openxlab.org.cn/demo/example.pdf",
    "model_version": "vlm",
}

res = requests.post(url, headers=headers, json=data)
print(res.status_code)
print(res.json())
print(res.json()["data"])
```

### 查询任务状态

```python
task_id = res.json()["data"]["task_id"]
status_url = f"https://mineru.net/api/v4/extract/task/{task_id}"
status_res = requests.get(status_url, headers=headers)
result = status_res.json()["data"]
# state: pending | running | done | failed
# done 时通过 full_zip_url 下载结果
```

项目已封装为 `src/document_parser/mineru_client.py`，支持：

- `submit_task(url)` — 提交 URL 解析任务
- `poll_task(task_id)` — 轮询至完成
- `download_and_extract(zip_url, output_dir)` — 下载并提取 Markdown
- `parse_file_to_markdown(file_path)` — 本地文件上传后解析

## 智能切块说明

`src/text_splitter/smart_splitter.py` 采用混合策略：

1. **标题感知切分**：按 Markdown 标题（`#` ~ `###`）分组，保留 `heading_path`
2. **递归细分**：超过 `CHUNK_SIZE` 的段落用 `RecursiveCharacterTextSplitter` 按句/段切分
3. **重叠窗口**：`CHUNK_OVERLAP` 字符重叠，保持上下文连贯
4. **噪声过滤**：跳过空块、纯图片块、过短文本（< 20 字符）

切块结果缓存至 `data/chunks/{document_id}_chunks.json`。

### 参数调优建议

| 场景 | CHUNK_SIZE | CHUNK_OVERLAP |
|------|-----------|---------------|
| 短问答文档 | 300 | 30 |
| 通用文档（默认） | 500 | 50 |
| 长段落技术文档 | 800 | 80 |

> BGE-large-zh-v1.5 最大 token 为 512，中文建议单块不超过 500 字符。

## BGE 模型下载与使用

### 手动下载（ModelScope）

```bash
pip install modelscope
modelscope download --model BAAI/bge-large-zh-v1.5 --local_dir ./models/bge-large-zh-v1.5
```

### 自动下载

首次运行 `build_knowledge_base.py` 时，若本地无模型文件，会自动从 ModelScope 下载。

### 代码示例

```python
from src.embedding.bge_embedder import BGEEmbedder

embedder = BGEEmbedder()

# 文档入库（不加 instruction）
doc_vectors = embedder.encode_documents(["段落1", "段落2"])

# 检索查询（自动加 BGE 检索前缀）
query_vectors = embedder.encode_queries(["什么是RAG"])
```

- 模型：`BAAI/bge-large-zh-v1.5`
- 向量维度：**1024**
- 距离度量：COSINE

## Milvus 存储配置

### Zilliz Cloud 连接

在 [Zilliz Cloud 控制台](https://cloud.zilliz.com/) 获取：

- **Public Endpoint** → `MILVUS_URI`
- **API Key** → `MILVUS_TOKEN`

### Collection Schema

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | VARCHAR(64) PK | chunk_id |
| `document_id` | VARCHAR(128) | 文档标识 |
| `content` | VARCHAR(65535) | 切块文本 |
| `source` | VARCHAR(512) | 来源 |
| `heading_path` | VARCHAR(1024) | 标题路径 |
| `chunk_index` | INT64 | 块序号 |
| `embedding` | FLOAT_VECTOR(1024) | BGE 向量 |

索引：`AUTOINDEX` + `COSINE`（首次插入时自动创建）。

## 项目结构

```
sy_1/
├── README.md
├── requirements.txt
├── .env.example
├── build_knowledge_base.py      # CLI 入库 / 检索
├── config/settings.py           # 配置
├── src/
│   ├── document_parser/mineru_client.py
│   ├── text_splitter/smart_splitter.py
│   ├── embedding/bge_embedder.py
│   ├── vector_store/milvus_store.py
│   ├── storage/mysql_store.py           # MySQL 原数据持久化
│   ├── pipeline/
│   │   ├── ingest.py                # 通用入库管道
│   │   └── file_types.py            # 支持格式定义与校验
│   └── rag/retriever.py                 # RAG 检索
├── app.py                         # Gradio Web 界面（上传 + 检索）
├── chat.py                        # CLI 检索入口
├── frontend/theme.css             # 界面样式
├── start_ui.bat                   # Windows 启动脚本
├── data/
│   ├── raw/                     # 原始文档
│   ├── markdown/                # MinerU 输出
│   ├── chunks/                  # 切块 JSON
│   └── milvus.db                # Milvus Lite 向量库
└── models/                      # BGE 模型缓存
```

## Web 界面（推荐）

参考 [Hello-Agents 第八章](https://hello-agents.datawhale.cc) 的 RAG 检索思路，提供可视化界面：

```bash
python app.py
# 或 Windows: start_ui.bat
```

浏览器访问 `http://localhost:7860`：

1. **上传文档** — 左侧选择说明书（PDF/Word/PPT/Excel/图片/MD/TXT 等），点击「开始入库」
2. **语义检索** — 输入自然语言问题，返回最相关的手册片段
3. **文档管理** — 查看已入库文档、按文档筛选检索、删除旧文档

支持多产品并存：每个文档以独立 `document_id` 存储，检索时可勾选特定文档范围。

**支持格式：**
- MinerU 解析：PDF、Word(doc/docx)、PPT(ppt/pptx)、Excel(xls/xlsx)、图片、HTML
- 直接入库：Markdown、TXT（无需 MinerU，即时完成）

### CLI 检索

```bash
# 交互模式
python chat.py

# 单次检索
python chat.py -q "如何充电"

# 限定文档
python chat.py -q "WiFi 连接" --doc-id T2使用说明书

# 列出文档
python chat.py --list-docs
```

## MySQL 原数据持久化

文档元数据、切块文本、Markdown 原文会同步写入 MySQL 数据库 **`yingjianzhushou`**（向量仍存 Milvus）。

### 配置

**首次使用（推荐）：**

```bash
python setup_mysql.py --password "你的MySQL密码" --sync
```

脚本会自动：测试连接 → 创建数据库和表 → 写入 `.env` → 同步本地已有数据。

或在 `.env` 中手动填写：

```env
USE_MYSQL=true
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=你的密码
MYSQL_DATABASE=yingjianzhushou
```

### 初始化表结构

```bash
python sync_mysql.py --init-only
```

### 同步已有本地数据

将 `data/chunks/*.json` 及对应 Markdown 一次性导入 MySQL：

```bash
python sync_mysql.py
# 仅同步单个文档
python sync_mysql.py --doc-id T2_manual
```

新文档通过 Web 界面或 `build_knowledge_base.py` 入库时会**自动写入 MySQL**。

### 数据表

| 表名 | 说明 |
|------|------|
| `documents` | 文档元数据（来源、路径、片段数等） |
| `chunks` | 切块原文（chunk_id、heading_path、content） |
| `markdown_artifacts` | 解析后的 Markdown 全文 |

## 常见问题

### MinerU Token 无效或过期

- 检查 `.env` 中 `MINERU_API_TOKEN` 是否正确
- 在 [MinerU 控制台](https://mineru.net/apiManage/docs) 重新生成 Token

### BGE 模型下载慢

- 使用 ModelScope 镜像或提前手动下载到 `BGE_MODEL_DIR`
- 首次下载约 1.2GB，请确保磁盘空间充足

### Milvus 连接失败

- 确认 `MILVUS_URI` 和 `MILVUS_TOKEN` 正确
- 检查 Zilliz Cloud 集群是否处于 Running 状态
- 确认网络可访问 Zilliz Cloud 公网端点

### 检索无结果

- 确认已上传文档或执行构建流程且 `store.count() > 0`
- 检查 Collection 名称是否与 `.env` 一致
- 尝试更换查询关键词或取消文档范围限制

### 文档入库失败

- 确认 `.env` 中 `MINERU_API_TOKEN` 有效（Office/图片/PDF 等格式需要）
- 检查文件是否损坏、加密或格式不支持
- TXT/MD 文件可直接入库，无需 MinerU
- 首次入库需下载 BGE 模型，请耐心等待

### MySQL 连接失败

- 确认 MySQL 服务已启动
- 检查 `.env` 中 `MYSQL_HOST`、`MYSQL_USER`、`MYSQL_PASSWORD`
- 数据库名默认为 `yingjianzhushou`，首次运行 `python sync_mysql.py --init-only` 自动建库建表

### CUDA 不可用

BGE 默认在 CPU 上运行。若有 GPU，安装对应 PyTorch CUDA 版本可显著加速：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## License

MIT
