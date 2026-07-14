# RAG 知识库构建

纯 Python 离线管道，将 PDF/文档转换为可检索的向量知识库：

**MinerU（文档转 Markdown）→ 智能切块 → BGE 向量化（ModelScope）→ Milvus 存储（Zilliz Cloud）**

## 架构

```
PDF/文档
   │
   ▼
┌─────────────────┐
│  MinerU API     │  POST /extract/task → 轮询 → 下载 Zip → 提取 .md
└────────┬────────┘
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
- [Zilliz Cloud](https://cloud.zilliz.com/) 账号（URI + Token）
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
| `MINERU_API_TOKEN` | MinerU API 密钥 |
| `MILVUS_URI` | Zilliz Cloud 集群 URI |
| `MILVUS_TOKEN` | Zilliz Cloud API Token |
| `MILVUS_COLLECTION` | Collection 名称，默认 `rag_knowledge_base` |
| `BGE_MODEL_DIR` | BGE 模型本地缓存目录 |
| `CHUNK_SIZE` | 切块最大字符数，默认 500 |
| `CHUNK_OVERLAP` | 切块重叠字符数，默认 50 |

> **安全提示**：请勿将 API Token 提交到 Git 仓库。`.env` 已加入 `.gitignore`。

## 快速开始

### 1. 从 PDF URL 构建知识库

```bash
python build_knowledge_base.py --url "https://cdn-mineru.openxlab.org.cn/demo/example.pdf"
```

### 2. 从本地文件构建

```bash
python build_knowledge_base.py --file "./data/raw/report.pdf"
```

### 3. 从已有 Markdown 构建（跳过 MinerU）

```bash
python build_knowledge_base.py --markdown "./data/markdown/example.md"
```

### 4. 检索验证

```bash
python build_knowledge_base.py --search "什么是机器学习" --top-k 5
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
├── build_knowledge_base.py      # 主入口
├── config/settings.py           # 配置
├── src/
│   ├── document_parser/mineru_client.py
│   ├── text_splitter/smart_splitter.py
│   ├── embedding/bge_embedder.py
│   ├── vector_store/milvus_store.py
│   ├── llm/spark_client.py              # 讯飞星火 LLM
│   ├── rag/retriever.py                 # RAG 检索
│   ├── memory/conversation_memory.py    # 对话记忆
│   └── assistant/hardware_assistant.py  # 硬件助手核心
├── app.py                         # Gradio Web 界面
├── chat.py                        # CLI 对话入口
├── data/
│   ├── raw/                     # 原始文档
│   ├── markdown/                # MinerU 输出
│   ├── chunks/                  # 切块 JSON
│   ├── memory/                  # 对话记忆
│   └── milvus.db                # Milvus Lite 向量库
└── models/                      # BGE 模型缓存
```

## 讯飞星火 T2 硬件助手

参考 [Hello-Agents 第八章：构建智能文档问答助手](https://hello-agents.datawhale.cc/#/./chapter8/%E7%AC%AC%E5%85%AB%E7%AB%A0%20%E8%AE%B0%E5%BF%86%E4%B8%8E%E6%A3%80%E7%B4%A2?id=_84-%e6%9e%84%e5%bb%ba%e6%99%ba%e8%83%bd%e6%96%87%e6%a1%a3%e9%97%ae%e7%ad%94%e5%8a%a9%e6%89%8b)，在 RAG 知识库基础上接入讯飞星火大模型，实现 T2 智能办公本硬件问答助手。

### 架构

```
用户提问
   │
   ▼
┌─────────────────┐     ┌─────────────────┐
│  BGE 向量检索    │ ──▶ │  Milvus 知识库   │  T2使用说明书 173 片段
└────────┬────────┘     └─────────────────┘
         │ 检索上下文
         ▼
┌─────────────────┐     ┌─────────────────┐
│  对话记忆        │ ──▶ │  讯飞星火 LLM    │  生成准确回答
└─────────────────┘     └─────────────────┘
```

### 配置星火 API

在 [讯飞开放平台](https://console.xfyun.cn/) 创建应用，获取 HTTP 接口的 APIPassword，填入 `.env`：

```env
SPARK_API_KEY=your_spark_api_password
SPARK_MODEL=generalv3.5
```

### 启动 Web 界面

```bash
pip install gradio
python app.py
```

浏览器访问 `http://localhost:7860`，点击「初始化助手」后即可提问。

### CLI 对话

```bash
# 交互模式
python chat.py

# 单次提问
python chat.py -q "如何给设备充电？"
```

### 示例问题

- 如何给设备充电？
- 电源按键有哪些功能？
- 笔记如何加密？
- 如何连接 WiFi？
- 邮件怎么登录 QQ 邮箱？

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

- 确认已执行构建流程且 `store.count() > 0`
- 检查 Collection 名称是否与 `.env` 一致
- 尝试更换查询关键词

### 星火 API 调用失败

- 确认 `.env` 中 `SPARK_API_KEY` 为 HTTP 接口的 APIPassword
- 检查 `SPARK_MODEL` 是否与应用授权的版本一致（如 `generalv3.5`）
- 在 [讯飞控制台](https://console.xfyun.cn/) 确认应用已开通对应模型

### CUDA 不可用

BGE 默认在 CPU 上运行。若有 GPU，安装对应 PyTorch CUDA 版本可显著加速：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## License

MIT
