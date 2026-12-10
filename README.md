# ragdoctor

**给 RAG 检索链路做"分环诊断"的评测台。** 它不只告诉你"召回率 93%"，还会告诉你那 7% 到底是
切片切断了、检索没召回，还是排在第 4 位被一段看着更像答案的文本埋了。

零第三方依赖，纯标准库，302 个测试，全量实验 0.9 秒跑完。

```
| 配置                  | 片段数 | 证据覆盖@k | 首位命中 | 天花板 | 链路效率 |
| heading240/bm25/k3    |  38   |   93.1%    |  75.9%  | 100%   |  93.1%   |
| fixed200/bm25/k3      |  43   |   89.7%    |  58.6%  | 96.6%  |  92.9%   |
| heading240/dense/k3   |  38   |   82.8%    |  58.6%  | 100%   |  82.8%   |
```

## 它解决什么问题

线上 RAG 答错的时候，团队通常只有两个动作：换 embedding 模型，或者把 chunk size 调小一点。
这两个动作都可能是错的，因为**你并不知道损失发生在哪一环**。ragdoctor 把链路切成可归因的几段：

| 归因 | 含义 | 该动什么 |
|---|---|---|
| `ABSENT` / `SPLIT` | 证据根本没被任何片段完整包含，或被切片边界切断 | 切分策略 / 切片尺寸 |
| `MISS` | 片段存在，但没进 top-k | 检索信号、查询改写 |
| `HIT_LATE` | 进了窗口，但不在第 1 位 | 排序、窗口扩展 |
| `HIT_FIRST` | 第 1 位就覆盖全部证据 | 可以收工 |

优先级是**上游优先**：一条查询如果既被切断又没召回，报告为"被切断"，因为此时修检索器没有意义。

## 两个天花板

- **索引天花板**：当前切分方式下，有多少查询"理论上可被正确召回"。切断了就永远救不回来。
- **链路效率**：在实际召回的那些查询里，排序把多少天花板兑现了。

两者相乘才是你看到的效果。这个拆法让"该换模型"和"该改切片"变成可测量的选择，而不是信仰。

## 安装与运行

```bash
git clone https://github.com/zhoubiao188/ragdoctor.git
cd ragdoctor
python3 demo.py            # 打印完整实验报告
python3 -m pytest -q       # 302 passed
```

单项诊断：

```bash
python3 -m ragdoctor run  --chunker heading --size 240 --retriever bm25 --k 3
python3 -m ragdoctor grid --k 3
python3 -m ragdoctor curve
python3 -m ragdoctor why  --qid Q09
```

`why` 会把某条查询的两个检索视图（BM25 位次 / 向量位次）并排列出来，这是回答
"为什么这条排第二"最快的方式。

## 在自己的语料上跑

```python
from ragdoctor import Doc, QAItem, Span, PipelineConfig, run

docs = [Doc("faq", "售后 FAQ", open("faq.md").read())]

# 证据用"原文里的那一句"标注，比手数 offset 可靠
needle = "退款提交后资金原路退回，微信与支付宝渠道通常 1 到 3 个工作日到账"
i = docs[0].text.index(needle)
items = [QAItem("q1", "钱多久退回来", (Span("faq", i, i + len(needle)),))]

cfg = PipelineConfig(chunker="heading", chunk_size=240, retriever="bm25", top_k=3)
result = run(docs, items, cfg)
print(result.coverage, result.first_at_k, result.ceiling, result.counts())
```

只需要：语料（`Doc` 列表）+ 每条查询一句"证据原文"。20~30 条就够看出结构性差异，
不必等一个完美的标注集。

## 指标定义（避免自欺）

| 指标 | 定义 |
|---|---|
| 证据覆盖@k | 30 个证据段中，有多少被 top-k 里某个片段**完整包含**。片段级，不是文档级。 |
| 全证据@k | 该查询的**全部**证据段都在窗口内。跨文档查询因此不会被 top-1 蒙混过关。 |
| 首位命中 | 排名第 1 的片段覆盖该查询的全部证据。 |
| 天花板 | 有多少查询在当前切分下"理论上可解"。 |
| 链路效率 | 证据覆盖 / 天花板。 |
| 上下文汉字 | 送进 prompt 的窗口字数，成本代理。 |

文档级召回会骗你：一条查询的答案在第 3 小节，而第 1 小节也属于同一个文档并排在第一位，
文档召回率 100%，答案却拿不到。这个仓库里 Q09 就是这种情况（见 `demo.py` 输出）。

## 统计上的诚实

`compare()` 用配对自助法给出差值的 95% 区间和"重采样胜率"，并且明确写着：**这不是 p 值**。
29 条查询里只有 2 条发生变化时，+6.9pt 的覆盖率提升仍然可能只是这两条查询的运气。
仓库里的报告会同时打印"2 胜 / 0 负 / 27 平"，让读者自己判断这个提升值不值得上线。

## 目录

```
ragdoctor/
  types.py      Doc / Chunk / Span / QAItem / Hit，全部不可变
  text.py       中文 bigram 分词、句界 offset（保留原文位置）
  chunking.py   三种切分：定长滑窗 / 句级打包 / 标题感知，全部保持 text[start:end] 不变式
  index.py      BM25（Lucene 风格 IDF）+ 特征哈希向量 + 暴力向量库
  retrieve.py   RRF 融合、标题权重、邻居扩展、覆盖率重排、MMR
  metrics.py    覆盖率 / nDCG / MRR / 自助区间 / 符号检验
  diagnose.py   五分类归因 + 特征标记（词面缺口、干扰占窗、证据被削、不可检索）
  harness.py    跑集、k 曲线、配对比较
  report.py     markdown 报表
  glossary.py   从失败查询反抄出来的改写词典
  fixtures.py   12 篇订单中心文档 + 29 条标注查询
demo.py         一键生成文章里所有数字
tests/          302 个测试
```

## 设计上的取舍

1. **分词不做词表**：中文用字符 bigram。它比不上分词器，但它可解释、零依赖，而且能暴露
   "查询与证据没有共同词"这类真正的问题（`LEXICAL_GAP`）。
2. **"向量"不是神经 embedding**：是特征哈希的 TF-IDF。这样 `dense` 变差时你能看懂为什么，
   而不是换一个黑箱继续猜。接真模型只需要实现 `Embedder.encode`。
3. **切分器不许改写文本**：所有 chunk 都满足 `text == doc.text[start:end]`。改写文本的切分器
   （加摘要、加标题前缀）会让"证据被切断"这类问题无法被诊断出来。
4. **不丢短小节**：短小节向下一节合并，绝不丢弃。丢弃是知识库静默失血，任何文档级指标都看不出来。

## 它不做什么

- 不评估生成质量（幻觉、语气、引用规范）。这里只管"证据到没到"。
- 不内置 LLM Judge。需要时可以把它当作 `HIT_FIRST` 之后的第二道门。
- 不做分布式检索压测。暴力向量库在 10 万片段以内够用，再大请换索引但保留同一套指标。

## License

MIT
