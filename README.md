# Agentic RAG FastAPI Workspace

这是一个基于 `FastAPI + Ollama + 本地向量检索` 的中文工作台项目。它现在已经不是单纯的 Ollama 代理，而是一个同时包含：

- 普通聊天
- Collection-aware RAG
- Agentic RAG
- 多 Agent + 记忆
- Graph Agent 编排
- `agency-agents` 动态选角
- 知识库集合与摘要管理
- 浏览器工作台
- 本地评测

的完整后端原型。

## 当前架构

项目已经按分层拆开，真实实现优先走新路径：

- `app_factory.py`
  - 应用装配、路由注册
- `main.py`
  - Uvicorn 入口
- `core/`
  - 配置、鉴权等横切能力
- `clients/`
  - 外部客户端，目前主要是 Ollama
- `schemas/`
  - 通用 LLM schema
- `routers/`
  - API 路由层
- `templates/`
  - 前端工作台页面
- `rag/core/`
  - 运行时、会话、调试、追踪
- `rag/agents/`
  - planner / answerer / critic / router / agency selector
- `rag/retrieval/`
  - hybrid retrieval / rerank
- `rag/storage/`
  - 文档、索引、知识库集合、摘要管理
- `rag/memory/`
  - 长期记忆读写与检索
- `rag/workflows/`
  - chat / rag / agentic / multi-agent / graph / knowledge-router
- `rag/evaluation/`
  - 评测数据集与执行
- `rag/schemas/`
  - RAG、Graph、评测相关 schema
- `agency-agents/`
  - 外部角色提示词资产库

旧入口和旧实现文件还保留了一层兼容壳，例如根目录下的 `config.py`、`auth.py`、`ollama_client.py`，以及部分 `rag/*_v3.py`、`rag/*_v4.py`。新开发建议直接引用新包路径。

更详细的目录说明见 [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)。

## 当前能力

### 1. 普通聊天

直接走 Ollama 聊天接口，不访问知识库。

### 2. 普通 RAG

执行链路：

```text
用户问题
-> collection 过滤
-> 混合召回（dense + lexical）
-> rerank
-> 拼接上下文
-> 模型回答
```

### 3. Agentic RAG

执行链路：

```text
用户问题
-> 首轮检索
-> planner 改写 query
-> 二轮检索
-> answerer
-> critic
-> 必要时 revise
```

这条链路支持：

- 步骤耗时统计
- 检索质量判断
- 分层模型
- query rewrite
- critic 审核

### 4. 多 Agent + 记忆

执行链路：

```text
manager
-> 读取历史和长期记忆
-> planner
-> retrieval
-> analyst
-> answerer
-> critic
-> memory writer
```

当前长期记忆支持：

- `user_id / session_id` 隔离
- 结构化检索
- 向量检索
- 双通道融合排序
- 记忆列表与清空接口

### 5. Graph Agent

Graph Agent 是一个主 agent 驱动的自动编排工作流。它会：

- 读取历史和长期记忆
- planner 生成 plan
- router 决定下一步 specialist
- 动态选择 `agency-agents` 角色
- answerer 汇总
- critic 审核
- 必要时形成闭环重试
- 最后写回记忆

当前还支持：

- `capability_whitelist`
- `capability_blacklist`

用来约束主 agent 选角。

### 6. 动态角色库

`agency-agents/` 下的角色提示词会在运行时被扫描、注册、标签化，然后由 selector 动态匹配：

```text
planner -> required_capabilities -> selector -> specialist prompt -> execution
```

目前已经有：

- 角色注册表
- 能力标签
- 动态选角
- 角色列表接口

### 7. 知识库集合与摘要管理

知识库已经从“一个大池子”升级成 collection 模式。每个文档现在都有：

- `collection_id`
- `collection_name`
- `category`
- `source_type`

摘要机制也升级成了：

```text
文档级摘要
-> 集合级摘要
-> knowledge-route-agent 使用集合摘要做自动路由
```

目前支持：

- 查看 knowledge base collection 列表
- 查看摘要状态
- 强制重建旧摘要
- 按 `collection_id` 定向重建

### 8. 自动知识路由

`/ask` 现在不再主要靠规则路由，而是通过 knowledge-route-agent 判断：

- 这次是否需要知识库
- 应该走 `chat / rag / agentic-rag`
- 用哪个 `collection_id`

### 9. 前端工作台

`/panel` 已经接上这些能力：

- 普通聊天
- 自动路由
- RAG / Agentic RAG
- 多 Agent + 记忆
- Graph Agent
- 文档上传
- 文档列表
- 知识库集合列表
- 摘要强制重建
- 角色库查看
- 记忆列表与清空
- Graph 执行图展示

### 10. 本地评测

支持从 `data/<dataset>/<split>.jsonl` 读取评测数据集，并执行简单自动评测。当前已接入 `fermi`。

## 主要接口

### 通用与聊天

- `GET /health`
- `GET /api/llm/models`
- `POST /api/llm/generate`
- `POST /api/llm/chat`
- `POST /ask`

### RAG 与知识库

- `POST /rag/upload`
- `GET /rag/documents`
- `GET /rag/documents/{doc_id}`
- `DELETE /rag/documents/{doc_id}`
- `POST /rag/documents/deduplicate`
- `POST /rag/rebuild`
- `GET /rag/status`
- `POST /rag/ask`
- `POST /agent/rag`
- `GET /rag/collections`
- `GET /rag/summaries`
- `POST /rag/summaries/rebuild`

### Multi-Agent / Graph / Memory

- `POST /agent/multi`
- `POST /agent/graph`
- `GET /memory/list`
- `POST /memory/clear`
- `GET /agency-agents/list`

### UI 与评测

- `GET /panel`
- `GET /guide`
- `GET /eval/datasets`
- `POST /eval/run`

## 快速启动

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备模型

至少准备：

```bash
ollama pull qwen3.5:9b
ollama pull bge-m3
```

可选再准备一个更快的模型给 rewrite / critic / route 使用。

### 3. 配置环境变量

PowerShell 示例：

```powershell
$env:OLLAMA_BASE_URL="http://127.0.0.1:11434"
$env:API_BEARER_TOKEN="your-secret-token"
$env:REQUEST_TIMEOUT="300"
$env:OLLAMA_EMBED_MODEL="bge-m3"
```

可选：

```powershell
$env:OLLAMA_ROUTER_MODEL="qwen3.5:9b"
$env:OLLAMA_FAST_MODEL="qwen3.5:9b"
```

### 4. 启动服务

```powershell
uvicorn main:app --host 0.0.0.0 --port 8000 --no-use-colors
```

启动后可访问：

- 工作台：[http://127.0.0.1:8000/panel](http://127.0.0.1:8000/panel)
- 说明页：[http://127.0.0.1:8000/guide](http://127.0.0.1:8000/guide)
- Swagger：[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## 常见调用示例

### 健康检查

```bash
curl http://127.0.0.1:8000/health \
  -H "Authorization: Bearer your-secret-token"
```

### 自动路由问答

```bash
curl http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer your-secret-token" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "李火旺一步步走过来是一个什么精神状态",
    "model": "qwen3.5:9b",
    "top_k": 4,
    "max_rounds": 2,
    "collection_id": "default"
  }'
```

### 上传文档到指定 collection

```bash
curl http://127.0.0.1:8000/rag/upload \
  -H "Authorization: Bearer your-secret-token" \
  -F "file=@novel.txt" \
  -F "collection_id=default" \
  -F "collection_name=default_knowledge_base" \
  -F "category=novel" \
  -F "source_type=text"
```

### 查看摘要状态

```bash
curl "http://127.0.0.1:8000/rag/summaries?collection_id=default" \
  -H "Authorization: Bearer your-secret-token"
```

### 强制重建旧摘要

```bash
curl http://127.0.0.1:8000/rag/summaries/rebuild \
  -H "Authorization: Bearer your-secret-token" \
  -H "Content-Type: application/json" \
  -d '{
    "collection_id": "default",
    "model": "qwen3.5:9b",
    "force": true
  }'
```

### 多 Agent + 记忆

```bash
curl http://127.0.0.1:8000/agent/multi \
  -H "Authorization: Bearer your-secret-token" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "以后都用中文回答，并总结一下这个项目的多 agent 结构",
    "model": "qwen3.5:9b",
    "user_id": "u001",
    "session_id": "s001",
    "enable_memory": true,
    "memory_limit": 5,
    "collection_id": "default"
  }'
```

### Graph Agent

```bash
curl http://127.0.0.1:8000/agent/graph \
  -H "Authorization: Bearer your-secret-token" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "分析当前项目后端架构，并决定需要哪些 specialist",
    "model": "qwen3.5:9b",
    "user_id": "u001",
    "session_id": "s001",
    "enable_memory": true,
    "memory_limit": 5,
    "max_loops": 2,
    "capability_whitelist": ["backend", "architecture", "review"],
    "capability_blacklist": ["marketing"]
  }'
```

## 返回结果里常见字段

- `answer`
  - 最终答案
- `search_query`
  - 实际检索 query
- `sources`
  - 检索命中来源
- `quality`
  - 检索质量判断
- `timings`
  - 步骤耗时
- `router`
  - 自动路由结果
- `memory`
  - 记忆命中与写回统计
- `agents`
  - 多 agent 执行信息
- `graph`
  - Graph plan、transitions、loop_count

## 运行与维护建议

- 上传或修改知识库后，执行一次 `/rag/rebuild`
- 如果摘要还是旧逻辑生成的，执行一次 `/rag/summaries/rebuild`
- 小说类问题更适合后续继续补“人物摘要 / 章节摘要 / 事件摘要”
- 表格类知识库已经预留 `source_type=table`，后续可扩展独立摘要与检索策略
- 当前环境若缺 `langchain_ollama`，部分运行态流程会起不来

## 注意事项

- 所有接口都需要 `Bearer Token`
- `/panel` 是前端页面，真正请求 API 时同样需要 token
- 自动路由当前默认只分到 `chat / rag / agentic-rag`
- Graph Agent 已支持动态 specialist，但还不是完整的 graph-agent-rag 一体化工作流
- 知识库原文如果本身有编码污染，摘要和检索效果也会受影响
