# .dockerignore 说明

本文件定义了 Docker 构建时需要排除的文件和目录，用于减小镜像体积、加速构建、保护敏感信息。

## 排除规则说明

| 规则 | 说明 |
|------|------|
| `__pycache__/` | Python 字节码缓存，运行时重新生成 |
| `*.pyc`, `*.pyo` | 编译的 Python 文件 |
| `.env`, `.env.*` | 环境变量文件，包含密钥，禁止打入镜像 |
| `!README.md` | 允许 README.md 进入镜像（文档需求） |
| `data/` | 运行时数据目录，通过 Volume 挂载 |
| `models/` | 大模型文件，体积过大，通过 Volume 挂载 |
| `logs/` | 日志目录，运行时生成 |
| `docs/` | 项目文档，非运行时必需 |
| `*.md` | Markdown 文档，减小镜像体积 |
| `tests/` | 测试文件，生产环境不需要 |
| `playwright.config.js` | E2E 测试配置，生产不需要 |
| `node_modules/` | Node.js 依赖，前端构建产物 |
| `*.bat` | Windows 批处理脚本，仅本地使用 |
| `chat.py`, `project_doctor.py` 等 | 开发/运维辅助脚本 |
| `T2使用说明书.pdf` | 项目文档附件 |

## 保留项

- `!data/.gitkeep` — 保留 data 目录结构占位文件
- `!README.md` — 保留核心说明文档
- `.env.example` — 保留环境变量模板供参考

## 最佳实践

1. 永远不要将 `.env` 文件打入镜像，密钥应通过 `docker-compose` 的环境变量或 secrets 注入
2. 大文件（模型、数据库）使用 Volume 挂载，避免镜像膨胀
3. 定期审查 `.dockerignore`，确保排除规则与项目结构同步