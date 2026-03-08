# 自动论文发现Agent系统

本项目实现一个可落地的 **AI Research Discovery System**，用于根据种子论文自动发现高相关候选文献，并通过用户反馈持续优化排序。

## 1. 数学模型

设种子论文集合为：

\[
S = \{s_1, s_2, ..., s_n\}
\]

候选论文为 \(c\)，目标是计算：

\[
Similarity(c, S)
\]

### 1.1 语义相似性（Semantic Similarity）

论文向量：

\[
E(p) \in \mathbb{R}^d
\]

可由 SciBERT / SPECTER / Sentence-BERT 生成。

余弦相似度：

\[
Sim_{sem}(p_i,p_j)=\frac{E(p_i)\cdot E(p_j)}{|E(p_i)||E(p_j)|}
\]

对种子集合取平均：

\[
Sim_{sem}(c,S)=\frac{1}{|S|}\sum_{s\in S}Sim_{sem}(c,s)
\]

### 1.2 引文网络相似性

构建引文图 \(G=(V,E)\)：

- \(V\): papers
- \(E\): citations

#### 文献耦合（Bibliographic Coupling）

\[
BC(p_i,p_j)=|Ref(p_i)\cap Ref(p_j)|
\]

归一化：

\[
Sim_{BC}=\frac{|Ref_i\cap Ref_j|}{\sqrt{|Ref_i||Ref_j|}}
\]

#### 共同引用（Co-citation）

\[
CC(p_i,p_j)=|Cit(p_i)\cap Cit(p_j)|
\]

归一化：

\[
Sim_{CC}=\frac{|Cit_i\cap Cit_j|}{\sqrt{|Cit_i||Cit_j|}}
\]

#### Citation Similarity

\[
Sim_{cite}=\alpha BC + (1-\alpha)CC
\]

### 1.3 关键词相似性

设 \(K(p)=keywords\)。

Jaccard：

\[
Sim_{key}=\frac{|K_i\cap K_j|}{|K_i\cup K_j|}
\]

或 TF-IDF 余弦相似度：

\[
Sim_{key}=cosine(TFIDF_i,TFIDF_j)
\]

### 1.4 作者网络相似性

作者图：\(A=(Authors,Collaborations)\)

\[
Sim_{author}=\frac{|Authors_i\cap Authors_j|}{|Authors_i\cup Authors_j|}
\]

### 1.5 期刊与学科相似性

设 \(F(p)=field\)：

\[
Sim_{field}=\begin{cases}
1 & same\ field\\
0.5 & related\ field\\
0 & otherwise
\end{cases}
\]

### 1.6 综合相似性

\[
Sim(p_i,p_j)=w_1Sim_{sem}+w_2Sim_{cite}+w_3Sim_{key}+w_4Sim_{author}+w_5Sim_{field}
\]

其中 \(\sum_i w_i =1\)。默认权重：

| component | weight |
|-----------|--------|
| semantic  | 0.45   |
| citation  | 0.25   |
| keyword   | 0.15   |
| author    | 0.10   |
| field     | 0.05   |

### 1.7 多种子聚合

- 平均：\(\frac{1}{|S|}\sum Sim(c,s_i)\)
- 最大值：\(\max Sim(c,s_i)\)
- 推荐：Softmax pooling

\[
Sim(c,S)=\sum\frac{e^{Sim(c,s_i)}}{\sum_j e^{Sim(c,s_j)}}Sim(c,s_i)
\]

---

## 2. 候选文献生成算法

1. **引文扩展**：`references(seed)` 与 `citations(seed)`，深度 `depth=2`。
2. **向量检索**：FAISS / Milvus，执行 `top_k nearest neighbors`。
3. **关键词检索**：基于种子关键词调用 OpenAlex / Crossref。

---

## 3. 主动学习（Active Learning）

用户反馈标签：`Relevant / Irrelevant / Maybe`。

### 3.1 分类模型

特征：

- semantic_score
- citation_score
- keyword_score
- author_score
- field_score

模型：Logistic Regression / XGBoost / Neural Ranking。

### 3.2 Metric Learning

Triplet Loss：

\[
L=max(0,d(a,p)-d(a,n)+margin)
\]

目标：相关论文更近，不相关论文更远。

---

## 4. 可部署技术栈

### 数据层

- 数据源：OpenAlex / Semantic Scholar / Crossref
- 关系库：PostgreSQL
- 表：`papers, authors, citations, keywords, embeddings`

### Embedding 服务

- 模型：SciBERT / SPECTER
- 框架：PyTorch + HuggingFace

### 向量数据库

- 单机：FAISS
- 分布式：Milvus

### 图数据库

- Neo4j
- 关系：`(paper)-[CITES]->(paper)`、`(author)-[WRITES]->(paper)`

### 推荐引擎

FastAPI 模块化服务：

- similarity engine
- ranking engine
- learning engine

### Agent 编排

可选：LangGraph / CrewAI / AutoGen

建议 Agent 角色：

- Coordinator Agent
- Crawler Agent
- Embedding Agent
- Citation Agent
- Ranking Agent
- Learning Agent

---

## 5. 系统工作流

```text
seed papers
   ↓
metadata extraction
   ↓
embedding generation
   ↓
vector database
   ↓
candidate retrieval
   ↓
similarity scoring
   ↓
ranking
   ↓
user feedback
   ↓
model update
```

---

## 6. 规模估计（中等规模）

- papers ≈ 50M
- embeddings ≈ 768 dim
- vector storage ≈ 150GB

---

## 7. 系统最终能力

1. 自动发现同领域论文
2. 发现潜在交叉研究
3. 识别新研究方向
4. 持续个性化学习
