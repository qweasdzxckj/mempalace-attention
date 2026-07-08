# mempalace-attention

向量搜索找语义相似的内容，但会漏掉**关系上相关**的内容。

比如用户说过「我超爱吃辣的」，后来问「Portland 有什么餐厅推荐」——向量搜索不会把这两条关联起来。mempalace-attention 用图上的注意力扩散补上这个盲区。

从 [MemPalace](https://github.com/luoyuchong/mempalace) 提取的独立模块。

## 安装

```bash
pip install mempalace-attention
```

## 用法

```python
from mempalace_attention import build_message_graph, attention_spread

corpus = ["I love spicy food.", "Nice weather.", "Portland restaurant recommendations?"]
speakers = ["user", "user", "user"]

G = build_message_graph(corpus, speakers)
seeds = [("msg_2", 0.3)]  # 向量搜索返回的结果
activations = attention_spread("restaurant recommendations?", G, seeds)
# msg_0（spicy food）会被扩散发现
```

## 核心策略

- 不替换原始搜索结果，只追加扩散发现的偏好证据（最多 2 条）
- 零回退：最差情况 = 原始搜索

## 基准

| 场景 | Raw | + Spreading | Δ |
|------|-----|-------------|---|
| 合成 TF-IDF（19 场景） | 0.342 | 0.526 | **+18.4%** |
| 真实管线（BM25+向量） | 0.632 | 0.737 | **+10.5%** |

```bash
python examples/quickstart.py       # demo
python benchmarks/synthetic_bench.py # 复现基准
```

## License

MIT
