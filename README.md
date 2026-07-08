# mempalace-attention

**Attention-Weighted Spreading Activation for Memory Retrieval**

向量搜索能找到语义相似的内容，但会漏掉**关系上相关**的内容。比如用户说过"我超爱辣的"，后来问"Portland 有什么好餐厅推荐"——向量搜索不会把这两条关联起来，因为"辣"和"Portland 餐厅"在嵌入空间里距离很远。

mempalace-attention 通过**图上的注意力扩散**解决这个问题：从搜索结果出发，沿着消息图的边传播信号，用查询内容决定哪些边值得跟随，找到被向量搜索遗漏的关键上下文。

## 核心策略：只追加，不替换

经过 7 轮实验验证，我们发现唯一有效的策略是**补充（supplementation）**：

- 永远不替换原始搜索结果的排序
- 只把扩散发现的高置信度偏好项追加到结果末尾
- 最多追加 2 条（max_append=2 为最优值）

这保证了**零回退**——最差情况下和原始搜索一样好。

## 实验结果

### 合成基准（TF-IDF，19 个测试场景）

| 类别 | 数量 | Raw | Spreading | Δ |
|------|------|-----|-----------|---|
| direct_recall | 3 | 0.667 | 0.667 | 0.000 |
| preference | 5 | 0.000 | 0.600 | **+0.600** |
| implicit_connection | 7 | 0.429 | 0.500 | +0.071 |
| cross_speaker | 2 | 0.750 | 0.750 | 0.000 |
| temporal_chain | 2 | 0.000 | 0.000 | 0.000 |
| **总体** | **19** | **0.342** | **0.526** | **+0.184** |

### 真实管线基准（MemPalace BM25+向量混合搜索）

| max_append | Recall | Δ vs Raw |
|------------|--------|----------|
| Raw (无扩散) | 0.632 | — |
| append=1 | 0.658 | +0.026 |
| **append=2** | **0.737** | **+0.105** |
| append=3 | 0.737 | +0.105 |
| append=4 | 0.737 | +0.105 |
| append=5 | 0.737 | +0.105 |

## 工作原理

```
查询 ──> 向量搜索 ──> 种子节点
                        │
                        ▼
                    消息图（3种边）
                    ┌─ 关键词共现边
                    ├─ 说话人身份边
                    └─ 时序相邻边
                        │
                        ▼
                  注意力加权扩散（2跳）
                  ┌─ 推荐类查询 → 偏好节点 ×3.0
                  ├─ 说话人边到偏好节点 → ×2.0
                  └─ 关键词重叠边 → ×1.8
                        │
                        ▼
                  过滤：仅保留含强偏好信号的候选
                        │
                        ▼
                  追加到原始结果末尾（最多2条）
```

### 三种边类型

1. **关键词共现**：两条消息共享有意义的关键词 → 建立 `keyword` 边
2. **说话人身份**：同一说话人的消息，距离越近权重越高 → 建立 `speaker` 边
3. **时序相邻**：相邻消息之间的时间关系 → 建立 `temporal` 边

### 注意力机制

扩散不是盲目传播——查询内容决定了信号走哪些边：

- 如果查询是推荐类（"推荐"、"建议"），偏好节点获得 3× 增益
- 如果边的关键词与查询重叠，attention 乘以 1.8× 每个重叠词
- 说话人边连接到偏好节点时，获得 2× 增益

## 快速开始

### 安装

```bash
pip install mempalace-attention
```

### 基本使用

```python
from mempalace_attention import build_message_graph, attention_spread

corpus = [
    "I absolutely love spicy food. Thai and Sichuan are my favorites.",
    "The weather has been nice this week.",
    "I went for a walk in the park.",
    "I'm traveling to Portland next week.",
    "I want restaurant recommendations.",
]
speakers = ["user", "user", "user", "user", "user"]

# 1. 构建消息图
G = build_message_graph(corpus, speakers)

# 2. 假设向量搜索返回了第3、4条（与Portland/餐厅相关）
seed_results = [("msg_3", 0.3), ("msg_4", 0.2)]

# 3. 运行注意力扩散
activations = attention_spread(
    "What restaurants would suit the user in Portland?",
    G, seed_results, max_hops=2
)

# 4. 查看扩散发现的节点
for node, score in sorted(activations.items(), key=lambda x: -x[1]):
    idx = int(node.split("_")[1])
    print(f"  {node}: {score:.4f}  {corpus[idx][:60]}")
```

### 运行 demo

```bash
python examples/quickstart.py
```

### 运行基准测试

```bash
python benchmarks/synthetic_bench.py
```

## 与你的检索系统集成

mempalace-attention 不绑定任何特定的向量数据库或搜索引擎。集成步骤：

1. **用你的搜索引擎执行查询**，得到 top-K 结果
2. **构建消息图**：`G = build_message_graph(corpus, speakers)`
3. **映射种子**：把搜索结果映射为 `(node_id, distance)` 对
4. **运行扩散**：`activations = attention_spread(query, G, seeds)`
5. **过滤候选**：只保留 `is_preference=True` 且含强偏好信号的节点
6. **追加到结果**：最多追加 2 条高置信度候选，不替换原有排序

```python
# 伪代码：集成到任意检索系统
raw_results = your_search_engine.query(query, top_k=5)

seeds = [(f"msg_{r.idx}", r.distance) for r in raw_results]
activations = attention_spread(query, G, seeds)

# 只追加偏好发现，不替换
supplemented = list(raw_results)
for node, act in sorted(activations.items(), key=lambda x: -x[1]):
    idx = int(node.split("_")[1])
    if idx not in raw_set and has_preference_signal(corpus[idx]):
        supplemented.append(corpus[idx])
        if len(supplemented) - len(raw_results) >= 2:
            break
```

## 依赖

- Python >= 3.9
- networkx >= 3.0
- numpy >= 1.24

## 项目结构

```
mempalace-attention/
├── mempalace_attention/
│   ├── __init__.py          # 公开 API
│   └── spreading.py         # 核心：图构建 + 注意力扩散
├── benchmarks/
│   ├── synthetic_bench.py   # 自包含 TF-IDF 基准（19场景）
│   └── results/             # 实验结果 JSON
└── examples/
    └── quickstart.py        # 最小可运行 demo
```

## License

MIT
