# Agentic RAG 设计方案

## 1. 目标

把当前项目从：

```text
用户问题 -> FastAPI -> Ollama -> 返回答案
```

升级为：

```text
用户问题
-> Agent 决策
-> 检索知识库
-> 判断结果够不够
-> 必要时二次检索 / 改写查询
-> 汇总上下文
-> 调用大模型生成答案
-> 返回答案
```

也就是说，我们不再只是“直接问模型”，而是让系统先想一想：

- 要不要检索
- 检索什么
- 检索一次够不够
- 要不要换关键词再检索
- 最后再把信息交给模型回答

这就是一个最小可用版的 **Agentic RAG**。

---

## 2. 你当前项目现状

你现在已经有这些基础能力：

- `FastAPI` 接口层
- `Ollama` 模型调用
- `Bearer Token` 鉴权
- 可视化面板
- 远程调用能力

当前项目更像：

```text
模型代理服务 + 可视化测试面板
```

缺少的是：

- 文档上传与切分
- 向量索引
- 检索模块
- Agent 决策模块
- 检索结果质量判断

---

## 3. 推荐演进路线

建议分 3 步走，不要一次做太重：

### 第一步：普通 RAG

实现固定流程：

```text
问题 -> 检索 -> 拼接上下文 -> 调模型 -> 返回
```

### 第二步：轻量 Agentic RAG

实现带决策的流程：

```text
问题
-> 先检索一次
-> 判断结果是否足够
-> 不够则改写 query 再检索
-> 最终回答
```

### 第三步：多角色 Agentic RAG

例如拆成：

- router agent
- planner agent
- retriever agent
- answer agent
- critic agent

你现在最适合的是 **先做第二步**。

---

## 4. 推荐目录结构

建议把后续代码拆成下面这种结构：

```text
fastapi/
├─ main.py
├─ templates/
├─ data/
│  ├─ uploads/
│  ├─ chunks/
│  └─ index/
├─ rag/
│  ├─ schemas.py
│  ├─ chunker.py
│  ├─ embedder.py
│  ├─ store.py
│  ├─ retriever.py
│  ├─ planner.py
│  ├─ answerer.py
│  ├─ agentic_rag.py
│  └─ utils.py
└─ docs/
```

如果暂时不想拆太多，也可以先把这些模块合并成 2 到 3 个文件。

---

## 5. 模块设计

### 5.1 chunker

作用：

- 读取原始文档
- 按长度切分成 chunk
- 为每个 chunk 分配 `chunk_id`

为什么要切分：

- 模型上下文有限
- 向量检索通常不是针对整篇文档，而是针对小块文本

### 5.2 embedder

作用：

- 把文本转成 embedding 向量

可选方案：

- 先用最简单占位方案
- 后面接 Ollama embedding 模型
- 或接 `bge-m3` / `nomic-embed-text`

### 5.3 store

作用：

- 保存 chunk
- 保存向量
- 建立索引

初期可以用：

- 本地 JSON
- 本地 `faiss`

### 5.4 retriever

作用：

- 根据 query 检索最相关的 chunk

输出：

- chunk 文本
- 分数
- 来源文档

### 5.5 planner

作用：

- 判断这个问题是否需要检索
- 给出检索策略
- 不够时改写 query

这就是 Agent 味道的来源。

### 5.6 answerer

作用：

- 把问题 + 检索结果拼成最终 prompt
- 调用 Ollama 生成答案

### 5.7 agentic_rag

作用：

- 串起整个流程
- 负责一轮或多轮检索
- 负责最终返回结构

---

## 6. 推荐接口设计

### 6.1 上传文档

```text
POST /rag/upload
```

作用：

- 上传原始知识文档

### 6.2 重建索引

```text
POST /rag/rebuild
```

作用：

- 把文档切分
- 生成向量
- 重建本地索引

### 6.3 普通检索问答

```text
POST /rag/ask
```

作用：

- 固定流程 RAG

### 6.4 Agentic RAG 问答

```text
POST /agent/rag
```

作用：

- 带规划和多轮检索的问答

### 6.5 检索测试

```text
POST /rag/search
```

作用：

- 只看检索结果，不走模型回答

这对调试非常有用。

---

## 7. 统一数据结构建议

### 7.1 上传后的文档结构

```json
{
  "doc_id": "manual_001",
  "title": "FastAPI 使用手册",
  "source": "upload",
  "content": "完整原文内容"
}
```

### 7.2 chunk 结构

```json
{
  "chunk_id": "manual_001_chunk_0001",
  "doc_id": "manual_001",
  "text": "切分后的文本片段",
  "order": 1
}
```

### 7.3 检索结果结构

```json
{
  "chunk_id": "manual_001_chunk_0001",
  "doc_id": "manual_001",
  "score": 0.87,
  "text": "命中的文本片段"
}
```

### 7.4 Agentic RAG 返回结构

```json
{
  "question": "FastAPI 为什么是 HTTP 接口？",
  "plan": {
    "need_retrieval": true,
    "query_used": "FastAPI HTTP 接口 原理"
  },
  "retrieval_rounds": [
    {
      "round": 1,
      "query": "FastAPI HTTP 接口 原理",
      "hits": []
    }
  ],
  "answer": "最终回答内容",
  "sources": [
    {
      "doc_id": "manual_001",
      "chunk_id": "manual_001_chunk_0001"
    }
  ]
}
```

---

## 8. 最小可用执行流程

### 普通 RAG

```text
1. 收到问题
2. 检索 top_k 片段
3. 拼接上下文
4. 调用 Ollama
5. 返回答案
```

### Agentic RAG

```text
1. 收到问题
2. planner 判断是否需要检索
3. 用原始问题检索一次
4. 如果结果分数太低，则改写 query 再检索一次
5. 汇总所有有效 chunk
6. 把问题 + context 交给模型
7. 返回答案和来源
```

---

## 9. 关键判断逻辑

### 什么时候判定“检索不够好”

可以先用简单规则：

- top1 分数低于阈值
- 命中文本数量太少
- 命中文本总长度太短

例如：

```python
if not hits or hits[0]["score"] < 0.45:
    need_retry = True
```

### 改写 query 怎么做

初期先用规则：

- 原问题
- 去掉语气词
- 保留核心名词
- 增加关键词

后面可以升级成：

- 用模型生成更适合检索的 query

---

## 10. 带详细注释的代码骨架

下面这份代码不是完整可运行版本，而是你后续实现时最适合参考的骨架。

### 10.1 `rag/schemas.py`

```python
from pydantic import BaseModel, Field


class RagAskRequest(BaseModel):
    # 用户原始问题
    question: str = Field(..., description="用户提问内容")

    # 指定使用哪个模型回答
    model: str = Field(..., description="用于最终生成答案的模型名")

    # 检索多少条文本片段
    top_k: int = Field(default=4, description="检索返回的片段数量")


class AgenticRagRequest(BaseModel):
    # Agentic RAG 比普通 RAG 多了一个 max_rounds，
    # 表示最多允许做几轮检索。
    question: str
    model: str
    top_k: int = 4
    max_rounds: int = 2
```

### 10.2 `rag/chunker.py`

```python
def split_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """
    把长文本切分成多个小块。

    为什么要 overlap:
    - 防止上下文被切断得太生硬
    - 让相邻 chunk 之间保留一点重叠信息
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)

        # 下一段从“当前终点 - overlap”开始，
        # 这样可以保留一点前文上下文。
        start += chunk_size - overlap

    return chunks
```

### 10.3 `rag/retriever.py`

```python
def search_chunks(query: str, top_k: int = 4) -> list[dict]:
    """
    检索最相关的 chunk。

    这里后面可以接:
    - FAISS
    - Chroma
    - Milvus
    - 自定义向量索引

    当前函数只约定输出格式，不限制具体实现。
    """
    hits = []

    # 伪代码：
    # 1. 把 query 转 embedding
    # 2. 在向量库中做相似度搜索
    # 3. 返回 top_k 个结果

    return hits
```

### 10.4 `rag/planner.py`

```python
def build_plan(question: str) -> dict:
    """
    生成一个最简单的检索计划。

    初期先别做太复杂：
    - 默认需要检索
    - 默认先用原问题做检索
    """
    return {
        "need_retrieval": True,
        "query_used": question.strip(),
    }


def should_retry(hits: list[dict], threshold: float = 0.45) -> bool:
    """
    判断第一次检索结果是否太差。

    简单规则：
    - 没有结果
    - 或者第一条结果分数太低
    """
    if not hits:
        return True

    return hits[0].get("score", 0.0) < threshold


def rewrite_query(question: str) -> str:
    """
    改写检索词。

    初期可以非常简单，比如：
    - 去空格
    - 补充“原理”“定义”“说明”等更适合检索的词
    """
    return f"{question.strip()} 原理 说明"
```

### 10.5 `rag/answerer.py`

```python
import requests


def build_context(hits: list[dict]) -> str:
    """
    把检索到的文本片段拼成一个上下文字符串。
    """
    parts = []

    for i, hit in enumerate(hits, start=1):
        parts.append(f"[片段{i}]\\n{hit['text']}")

    return "\\n\\n".join(parts)


def ask_model(ollama_url: str, model: str, question: str, context: str) -> dict:
    """
    把问题和检索上下文一起发给模型。

    这里仍然是你当前项目熟悉的调用方式：
    FastAPI 内部 -> requests -> Ollama
    """
    prompt = f"""
你是一个基于知识库回答问题的助手。
请优先依据下面的上下文作答。
如果上下文不足，请明确说明。

上下文：
{context}

问题：
{question}
""".strip()

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(
        f"{ollama_url}/api/generate",
        json=payload,
        timeout=300
    )
    response.raise_for_status()
    return response.json()
```

### 10.6 `rag/agentic_rag.py`

```python
from rag.planner import build_plan, rewrite_query, should_retry
from rag.retriever import search_chunks
from rag.answerer import build_context, ask_model


def run_agentic_rag(question: str, model: str, ollama_url: str, top_k: int = 4, max_rounds: int = 2) -> dict:
    """
    这是 Agentic RAG 的核心入口。

    它做的事情是：
    1. 先规划
    2. 检索
    3. 不够好则改写 query 再检索
    4. 汇总上下文
    5. 交给模型回答
    """
    plan = build_plan(question)
    retrieval_rounds = []
    all_hits = []

    query = plan["query_used"]

    for round_id in range(1, max_rounds + 1):
        hits = search_chunks(query=query, top_k=top_k)

        retrieval_rounds.append({
            "round": round_id,
            "query": query,
            "hits": hits,
        })

        # 收集本轮命中的结果
        all_hits.extend(hits)

        # 如果本轮结果已经够好，就不再继续检索
        if not should_retry(hits):
            break

        # 如果还允许下一轮，就改写 query
        query = rewrite_query(question)

    # 这里可以根据 chunk_id 去重，避免同一个片段重复出现
    unique_hits = []
    seen = set()
    for hit in all_hits:
        chunk_id = hit.get("chunk_id")
        if chunk_id and chunk_id not in seen:
            unique_hits.append(hit)
            seen.add(chunk_id)

    context = build_context(unique_hits)
    model_result = ask_model(
        ollama_url=ollama_url,
        model=model,
        question=question,
        context=context,
    )

    return {
        "question": question,
        "plan": plan,
        "retrieval_rounds": retrieval_rounds,
        "answer": model_result.get("response", ""),
        "sources": [
            {
                "doc_id": hit.get("doc_id"),
                "chunk_id": hit.get("chunk_id"),
            }
            for hit in unique_hits
        ],
    }
```

---

## 11. 后续可以继续进化的方向

### 11.1 加 critic

让模型在回答后再检查一遍：

- 是否引用了检索结果
- 是否答非所问
- 是否证据不足

### 11.2 加 query 分类

例如：

- 闲聊问题不检索
- 知识问答问题才检索
- 工具类问题走工具调用

### 11.3 加多数据源

可以同时检索：

- 本地文档
- 知识图谱
- 数据库
- API 工具

---

## 12. 最推荐的下一步

如果继续落代码，最合理顺序是：

1. 先做文档上传与索引重建
2. 再做普通 RAG
3. 再做 Agentic RAG
4. 最后把面板扩展成：
   - 普通聊天
   - 普通 RAG
   - Agentic RAG

这样每一步都能验证，不会一下把复杂度拉太高。
