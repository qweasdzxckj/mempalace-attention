# mempalace-attention

**Attention-Weighted Spreading Activation for Memory Retrieval**

> 向量搜索找得到语义相似的东西，但找不到「关系上相关」的东西。这个项目用图上的注意力扩散，补上这块盲区。

---

## 问题：向量搜索的结构性盲区

假设你和 AI 助手聊了很久。三个月前你提过「我超爱吃辣的，川菜泰国菜是最爱」。今天你说「下周去 Portland 出差，推荐几家餐厅」。

任何向量搜索引擎——无论是 OpenAI embeddings、Cohere、还是本地的 BGE——都不会把这两条关联起来。原因很简单：「辣 / 川菜 / 泰国菜」和「Portland 餐厅推荐」在嵌入空间里距离很远。它们之间的关联不是语义相似性，而是**偏好→推荐**的逻辑关系。

这不是向量搜索的 bug，而是它的结构性限制：embedding 模型被训练来捕捉语义相似性，而不是用户意图图谱上的关联路径。

## 洞察：用查询驱动的图扩散补盲

解决思路来自认知科学中的 **Spreading Activation**（扩散激活）理论——人类记忆不是逐条检索的，而是沿着关联网络「蔓延」的。当你想到「餐厅」，你的大脑会自动激活「食物偏好」→「辣」→「川菜」这条路径。

我们把这个机制搬到了检索系统里：

1. **构建消息图**：对话历史中的每条消息是一个节点，通过关键词共现、说话人身份、时序相邻三种边连接
2. **从搜索结果出发扩散**：向量搜索的 top-K 结果作为种子节点，信号沿着边向外传播
3. **查询决定走哪些边**：这是关键——扩散不是盲目的。查询内容决定了哪些边被放大（attention），哪些被抑制

## 七轮实验的故事

这个算法不是一次设计出来的，而是经过七轮实验迭代。每一轮都有一个教训。

### 第一轮：朴素扩散（失败）

最初的想法很直接：跑完向量搜索，用 spreading activation 对结果重新排序。

结果：**负收益**。扩散噪声太大，把本来排对的结果搞乱了。

**教训**：不能动原始排序。

### 第二轮：混合排序（失败）

改成加权混合——60% 向量分数 + 40% 扩散分数。

结果：**还是负收益**。只要碰了原始排序，就有回退风险。向量搜索在大多数场景下已经够好了，扩散只在特定场景（偏好关联）有用。

**教训**：向量搜索的长处不能丢，扩散只应该补短。

### 第三轮：只追加，不替换（突破）

换了思路：**完全保留原始搜索结果的排序和内容**，只把扩散发现的高置信度候选**追加**到结果末尾。

结果：**首次正收益**。而且零回退——最差情况和原始搜索一模一样。

**教训**：正确的定位是「补充」，不是「替代」。

### 第四轮：加入注意力机制（大幅提升）

盲目扩散的问题是噪声太多。加入了查询驱动的 attention：

- 如果查询是推荐类（「推荐」「建议」「适合」），偏好节点获得 **3×** 增益
- 说话人边连接到偏好节点时，获得 **2×** 增益（同一个人说的偏好更可信）
- 边上的关键词与查询重叠时，attention **×1.8** 每个重叠词

这让扩散变得有方向性——不是到处蔓延，而是朝着查询需要的方向走。

### 第五轮：偏好信号词过滤

发现扩散仍然会捞到一些不相关的节点。加了一层过滤：只有包含**强偏好信号词**的节点才有资格被追加。

```
PREFERENCE_WORDS = {
    "prefer", "like", "love", "enjoy", "hate", "dislike",
    "avoid", "favorite", "always", "never", "fond",
    "passion", "allergic"
}
```

这 13 个词是从真实对话数据中提炼出来的。一个节点必须包含至少一个偏好信号词，才会被认为是「偏好证据」。

### 第六轮：最优追加数量（max_append=2）

做了 1~5 的 sweep：

| max_append | Recall | Δ vs Raw |
|------------|--------|----------|
| Raw (无扩散) | 0.632 | — |
| 1 | 0.658 | +2.6% |
| **2** | **0.737** | **+10.5%** |
| 3 | 0.737 | +10.5% |
| 4 | 0.737 | +10.5% |
| 5 | 0.737 | +10.5% |

**max_append=2 是最优值**。追加更多不会更好（因为高置信度候选本来就不多），追加更少会漏掉有效发现。

### 第七轮：合成数据验证

为了排除「过拟合真实数据」的风险，构建了 19 个合成测试场景覆盖 5 个类别：

| 类别 | 数量 | Raw | Spreading | Δ |
|------|------|-----|-----------|---|
| direct_recall（直接检索） | 3 | 0.667 | 0.667 | 0.000 |
| preference（偏好关联） | 5 | 0.000 | 0.600 | **+0.600** |
| implicit_connection（隐式关联） | 7 | 0.429 | 0.500 | +0.071 |
| cross_speaker（跨说话人） | 2 | 0.750 | 0.750 | 0.000 |
| temporal_chain（时序链） | 2 | 0.000 | 0.000 | 0.000 |
| **总体** | **19** | **0.342** | **0.526** | **+18.4%** |

关键观察：

- **偏好类**从 0% 跳到 60%——这正是扩散的核心价值
- **直接检索类**和**跨说话人类**保持不变——扩散没有损害已有能力
- **时序链类**仍然是 0%——这是当前算法的已知局限，需要更复杂的时序推理

## 算法详解

### 消息图构建

每条消息是图中的一个节点，携带以下属性：

- `speaker`：说话人标识
- `keywords`：提取的关键词集合
- `is_preference`：是否包含偏好信号词

三种边连接节点：

```
消息图（Message Graph）

   msg_0 ──keyword──> msg_5    关键词共现：共享有意义的关键词
     │                  │
   speaker            speaker   说话人身份：同一人的消息，距离越近权重越高
     │                  │
   msg_1 ──temporal──> msg_2    时序相邻：相邻消息之间的时间关系
```

### 注意力扩散

```
查询 ──> 向量搜索 ──> 种子节点（activation = 1/(1+distance)）
                        │
                        ▼ hop 1（decay=0.65）
                    遍历所有边，计算 attention weight：
                    ├─ 推荐查询 + 偏好节点 → ×3.0
                    ├─ 说话人边 + 偏好节点 → ×2.0
                    └─ 关键词重叠 → ×1.8^overlap
                        │
                        ▼ hop 2（decay=0.65²）
                    继续扩散，但信号已衰减
                        │
                        ▼
                    过滤：is_preference=True + 偏好信号词
                        │
                        ▼
                    按 activation 排序，取 top-2 追加
```

- **衰减系数**：`decay=0.65`，每跳信号衰减 35%
- **最大跳数**：`max_hops=2`，超过 2 跳关联性太弱
- **最小激活阈值**：`min_activation=0.005`，低于此值的节点被剪枝

## 快速开始

### 安装

```bash
pip install mempalace-attention
```

### 30 秒 Demo

```python
from mempalace_attention import build_message_graph, attention_spread

# 模拟对话历史
corpus = [
    "I absolutely love spicy food. Thai and Sichuan are my favorites.",
    "The weather has been nice this week.",
    "I went for a walk in the park.",
    "I'm traveling to Portland next week.",
    "I want restaurant recommendations.",
]
speakers = ["user", "user", "user", "user", "user"]

# 构建消息图
G = build_message_graph(corpus, speakers)

# 假设向量搜索只找到了 Portland 和餐厅相关的消息（第3、4条）
seed_results = [("msg_3", 0.3), ("msg_4", 0.2)]

# 注意力扩散：从种子出发，沿图传播
activations = attention_spread(
    "What restaurants would suit the user in Portland?",
    G, seed_results, max_hops=2
)

# msg_0（辣 / 川菜 / 泰国菜）会被扩散发现，即使向量搜索完全没找到它
for node, score in sorted(activations.items(), key=lambda x: -x[1]):
    idx = int(node.split("_")[1])
    print(f"  {node}: {score:.4f}  {corpus[idx][:60]}")
```

### 运行完整 Demo

```bash
python examples/quickstart.py
```

### 运行基准测试

```bash
# 合成基准（自包含，不需要额外依赖）
python benchmarks/synthetic_bench.py
```

## 与你的检索系统集成

mempalace-attention 不绑定任何特定的向量数据库或搜索引擎。核心只有两个函数调用：

```python
from mempalace_attention import (
    build_message_graph, attention_spread,
    has_preference_signal,
)

# ① 构建图（通常在语料变更时重建一次）
G = build_message_graph(corpus, speakers)

# ② 你的搜索引擎照常工作
raw_results = your_search_engine.query(query, top_k=5)

# ③ 扩散：从搜索结果出发，沿图寻找遗漏的偏好证据
seeds = [(f"msg_{r.idx}", r.distance) for r in raw_results]
activations = attention_spread(query, G, seeds)

# ④ 只追加，不替换（核心策略）
supplemented = list(raw_results)
raw_indices = {r.idx for r in raw_results}
for node, act in sorted(activations.items(), key=lambda x: -x[1]):
    idx = int(node.split("_")[1])
    if idx not in raw_indices and has_preference_signal(corpus[idx]):
        supplemented.append(corpus[idx])
        if len(supplemented) - len(raw_results) >= 2:
            break
```

适用于 ChromaDB、Pinecone、Weaviate、Qdrant、Milvus、ElasticSearch 或任何返回 `(id, distance)` 对的搜索系统。

## 已知局限

诚实比漂亮的数字更重要：

1. **时序链推理**：当前算法在时序推理场景（如「上周二之后发生了什么」）上效果为零。需要更复杂的时序图结构。
2. **偏好词表是英文的**：13 个信号词都是英文。中文/多语言场景需要扩展词表。
3. **图的规模上限未验证**：当前基准用的是百条级别的语料。万条级别的消息图是否需要更激进的剪枝，还没测过。
4. **单轮偏好**：只能捕捉显式表达的偏好（「I love X」），无法推理隐式偏好（用户总是点开某类内容但从不说出来）。

## 上游项目

本项目的核心算法从 **[MemPalace](https://github.com/luoyuchong/mempalace)** 中提取。MemPalace 是一个完整的 AI 记忆系统，包含对话挖掘、BM25+向量混合搜索、知识图谱、MCP 服务端等完整基础设施。mempalace-attention 只抽取了其中的 spreading activation 层，使其成为一个独立的、可插拔的库。

如果你需要完整的端到端记忆方案，请直接使用 MemPalace。如果你已有自己的检索系统，只想加一层偏好感知的图扩散，用 mempalace-attention。

## 依赖

- Python >= 3.9
- networkx >= 3.0
- numpy >= 1.24

没有其他依赖。不需要 GPU，不需要向量数据库，不需要 API key。

## 项目结构

```
mempalace-attention/
├── mempalace_attention/
│   ├── __init__.py          # 公开 API（5 个函数 + 2 个常量）
│   └── spreading.py         # 核心算法：图构建 + 注意力加权扩散
├── benchmarks/
│   ├── synthetic_bench.py   # 自包含 TF-IDF 基准（19 场景，5 类别）
│   └── results/             # 实验结果 JSON
│       ├── synthetic_tfidf.json
│       └── real_pipeline_sweep.json
└── examples/
    └── quickstart.py        # 20 条对话的完整 demo
```

## License

MIT

## Citation

如果这个项目对你的研究有帮助：

```bibtex
@software{mempalace_attention,
  title={mempalace-attention: Attention-Weighted Spreading Activation for Memory Retrieval},
  author={Luo, Yuchong},
  year={2026},
  url={https://github.com/elyctom/mempalace-attention}
}
```
