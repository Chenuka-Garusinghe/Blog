---
title: RAG (Retrieval-Augmented Generation)
description: Building Blocks
pubDatetime: 2026-12-13T00:00:00+11:00
tags:
  - ai-agents
  - llms
  - RAG
---

**RAG in one line:** don't make the model answer from what it memorised in training. Have it fetch the right information, from the right place, at the right time.

- When the facts change, update the **index**, not the model weights.

![Highlevel diagram of RAG setup](@/assets/images/rag/rag-pipeline.svg)

<p class="text-center text-sm">Figure 1: High-level RAG setup. The model never saw the new rate limit during training; it reads it from the index at query time.</p>

## Retriever–Reader (Open-domain QA)

The classic setup that RAG grew out of (Chen et al., 2017). Split the work in two:

- **Retriever:** narrows a huge collection down to a few passages.
- **Reader:** combs those passages for the answer.

**Input:** documents $\mathcal{D} = D_1, D_2, \dots, D_N$ and a question $Q$. **Output:** an answer string $A$.

$$
\begin{aligned}
\text{Retriever:}\quad & f(\mathcal{D}, Q) \longrightarrow P_1, \dots, P_K \\
\text{Reader:}\quad & g\big(Q, \{P_1, \dots, P_K\}\big) \longrightarrow A
\end{aligned}
$$

- **Retriever:** originally sparse TF-IDF, a fixed (untrained) module. $K$ is fixed, e.g. 100.
- **Reader:** a neural reading-comprehension model, trained on SQuAD or distantly supervised QA data, or today a zero-shot LLM. This is where neural nets made the difference.

## RAG Architecture

![RAG architecture: query encoder and document index feed a generator, trained end to end](@/assets/images/rag/rag-arch.png)

- The **document index is frozen**. Everything else is trained end to end.
- Gradients flow from the generator back into the **query encoder**.
- **Retriever** $p(z \mid x)$: returns the top-$K$ passages $z$ for query $x$.
- **Generator** $p(y \mid x, z)$: writes the answer token by token, given $x$ and $z$.

Marginalise over the retrieved passages:

$$
p(y \mid x) \approx \sum_{z \in \text{top-}K} p(z \mid x)\, p(y \mid x, z)
$$

| Variant | How it uses passages |
| --- | --- |
| RAG-Sequence | One passage generates the whole answer |
| RAG-Token | Passages are re-weighted at every output token |

- **Training:** retriever and generator jointly, minimising the negative log-likelihood of the target: $\sum_{j} -\log p(y_j \mid x_j)$.

### Retriever: DPR (Dense Passage Retriever)

- Two BERT encoders: document $\mathbf{d}(z)$ and query $\mathbf{q}(x)$.
- Score = inner product, normalised over passages:

$$
p(z \mid x) \propto \exp\big(\mathbf{d}(z)^\top \mathbf{q}(x)\big)
$$

<div class="border-border my-6 rounded-md border px-4 py-1">

`For the math nerds:` The transpose turns one column vector into a row so the dot product works. The dot product measures similarity, $\exp$ makes every score positive, and dividing by the sum over all passages $z$ turns the scores into a probability (a softmax).

</div>

### Generator: BART

- Any seq2seq model works. BART was the original choice.
- Input = query $x$ concatenated with passage $z$; the decoder writes the answer one token at a time.

## Naive → Advanced → Modular RAG

![Naive, Advanced and Modular RAG compared](@/assets/images/rag/rag-types.png)

<p class="text-center text-sm">Figure 2: Naive, Advanced and Modular RAG. Source: <a href="https://arxiv.org/pdf/2312.10997">Gao et al., 2023, "Retrieval-Augmented Generation for Large Language Models: A Survey"</a>.</p>

- **Naive:** index → retrieve → generate.
- **Advanced:** adds pre-retrieval steps (query routing, expansion, rewriting) and post-retrieval steps (reranking, summarising).
- **Modular:** every stage becomes a swappable module.

# Indexing

**Goal:** every retrieved unit carries _enough context_ to answer the question.

![Types of embeddings and what one vector covers](@/assets/images/rag/embedding-types.png)

<p class="text-center text-sm">Figure 3: Types of embeddings, with examples and what a single vector represents.</p>

- Retrieval needs a **fixed-dimension vector per chunk** and a **similarity metric** (cosine or dot product).

## Chunking

- **Rule:** not too small (loses context), not too big (dilutes the match).

| Strategy | Idea |
| --- | --- |
| Fixed-size | Split every N tokens, optionally with overlap |
| Semantic | Split where the meaning shifts |
| Context-enriched | Attach metadata or a summary to each chunk |
| AI-driven / dynamic | An LLM picks the natural break points |

![The same passage split with fixed-size chunking, fixed-size chunking with overlap, and structure-based chunking](@/assets/images/rag/chunking-example.png)

<p class="text-center text-sm">Figure 4: One passage chunked three ways. Fixed-size splits the deadline across two chunks, overlap keeps it whole, and splitting on headings keeps the section together.</p>

## Contextual Retrieval

**Problem:** a chunk on its own can be missing the information that makes it answerable.

![A plain chunk compared with a contextualised chunk for a revenue-growth query](@/assets/images/rag/contextualized-chunk.png)

<p class="text-center text-sm">Figure 5: The plain chunk doesn't name the company, quarter or baseline revenue; the contextualised chunk does. Source: <a href="https://www.anthropic.com/engineering/contextual-retrieval">Anthropic, "Introducing Contextual Retrieval"</a>.</p>

**Fix (contextualised chunking):**

- For each chunk, prompt an LLM with the whole document plus the chunk → 50–100 tokens of context.
- Prepend that context to the chunk.
- Index the result with **both** embeddings (semantic match) and BM25 / TF-IDF (exact terms).

![Contextual retrieval preprocessing: each chunk is situated within its document by a prompt, then the contextualised chunks are indexed with both embeddings and TF-IDF](@/assets/images/rag/contextual-retrieval.png)

<p class="text-center text-sm">Figure 6: Contextual retrieval preprocessing. Source: <a href="https://www.anthropic.com/engineering/contextual-retrieval">Anthropic, "Introducing Contextual Retrieval"</a>.</p>

- Contextual embeddings + BM25 together beat either one alone.

## Late Chunking

- **Naive:** chunk first, then embed each chunk independently → each chunk loses the rest of the document.
- **Late:** embed the whole document with a long-context model, _then_ chunk by pooling the token embeddings per chunk → every chunk vector carries document context.
- Biggest gains when chunks are small.

![Naive chunking embeds each chunk independently, while late chunking embeds the whole document first and then pools token embeddings per chunk](@/assets/images/rag/late-chunking.png)

<p class="text-center text-sm">Figure 7: Naive chunking vs late chunking. Source: <a href="https://arxiv.org/abs/2409.04669">Günther et al., 2024, "Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models"</a>.</p>

## RAPTOR: Tree-structured Indexing

**Problem:** flat chunks can't answer questions whose answer is spread across the whole document. [RAPTOR](https://arxiv.org/abs/2401.18059) organises the chunks into a tree.

**Build (bottom up):**

1. Embed each chunk → leaves.
2. Cluster the embeddings.
3. Summarise each cluster with an LLM.
4. Embed the summaries and repeat until you reach a root.

![RAPTOR builds a tree by clustering chunks and summarising each cluster with an LLM, layer by layer](@/assets/images/rag/raptor-tree.png)

<p class="text-center text-sm">Figure 8: The RAPTOR tree (left) and how one layer is formed (right). Source: <a href="https://arxiv.org/abs/2401.18059">Sarthi et al., 2024, "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"</a>.</p>

**Query:** retrieve across all levels at once.

- Detailed question → matches a leaf. Thematic question → matches a summary node.
- Cinderella example: _"What is the central theme?"_ and _"How did she find a happy ending?"_ DPR only returns leaves; RAPTOR returns summary nodes that usually already contain what DPR found. The second question needs several layers of meaning (who "she" is, what the ending was).

## GraphRAG

**Problem:** global questions ("how does the public perceive X?") need synthesis across many documents. No chunk holds the answer.

**Index ([GraphRAG](https://arxiv.org/abs/2404.16130)):**

- An LLM extracts entities and relationships from each chunk → knowledge graph.
- Community detection groups related entities.
- An LLM summarises each community.

**Query:**

- Each relevant community summary gives a partial answer → merged into one global answer.
- Which communities count as relevant is a design choice (a sports question → sport and games communities).

![GraphRAG pipeline: documents are turned into a knowledge graph of entities and relationships at indexing time, and community summaries are combined into a global answer at query time](@/assets/images/rag/graphrag.png)

<p class="text-center text-sm">Figure 9: The GraphRAG pipeline (left) and its graph communities (right). Source: <a href="https://arxiv.org/abs/2404.16130">Edge et al., 2024, "From Local to Global: A Graph RAG Approach to Query-Focused Summarization"</a>.</p>

- Not limited to text: works on images, molecules, social and citation networks, and existing knowledge graphs.

**Cost trade-off (flat → contextual → tree → graph):**

- Each step targets higher-level questions, and each is more expensive to build.
- Large QA systems often stick with the simpler methods: fast, and good enough for most questions.
- The index-building LLM should be capable, not state of the art. Pick a small model by weighing retrieval quality against cost and speed.

## Vector Search

**Task:** given a query vector, return the top-$k$ of $N$ chunk vectors.

- **Exact (brute force):** compare against every vector, $O(N \cdot d)$ per query. Too slow at millions of vectors.
- **ANN (approximate nearest neighbour):** give up a little recall for a lot of speed by searching only a small region.

| Method | Idea |
| --- | --- |
| IVF (Inverted File Index) | Cluster the index; probe only the clusters whose centroids are nearest the query |
| PQ (Product Quantisation) | Compress vectors into short codes → cheaper comparisons, smaller index |
| HNSW | Multi-layer proximity graph; greedy descent from coarse to fine |

### HNSW (Hierarchical Navigable Small World)

- Layer 0 holds every vector; each layer above is a sparser sample.
- **Search:** start at the top layer and greedily hop towards the query. When you can't get closer, drop a layer. Stop at layer 0.
- About $\log N$ hops, with high recall.

![HNSW search descends through layers, hopping greedily towards the query on each layer before dropping down](@/assets/images/rag/hnsw.png)

<p class="text-center text-sm">Figure 10: An HNSW search descending to the nearest neighbour (green) in layer 0. Source: <a href="https://arxiv.org/abs/1603.09320">Malkov &amp; Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"</a>.</p>

<div class="border-border my-6 rounded-md border px-4 py-1">

`For the math nerds:` **Building the graph** is randomised. Insert vectors one at a time and give each a random top layer, with the probability decaying per layer, so most nodes live only in layer 0. On each of its layers, link the node to its $M$ nearest neighbours, plus heuristic long-range links across clusters so the greedy walk doesn't get trapped in one cluster.

</div>

# Retrieval

Three families of retriever:

- **Sparse (word overlap):** BM25
- **Dense (vectors):** DPR, sentence embeddings
- **Late interaction:** ColBERT

## BM25

- From the 1990s, and still the baseline every retrieval paper reports.
- TF-IDF plus term-frequency saturation and length normalisation.

$$
\text{score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D)\,(k_1 + 1)}{f(q_i, D) + k_1 \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}
$$

$$
\text{IDF}(q_i) = \ln\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5}\right)
$$

- $f(q_i, D)$: how often term $q_i$ appears in document $D$.
- $N$: number of documents; $n(q_i)$: how many contain $q_i$.
- $|D| / \text{avgdl}$: document length relative to the average; $b$ sets how much to normalise for it.
- $k_1$: how quickly repeated terms stop adding to the score.

![Left: BM25 IDF against document frequency, going negative past 50%. Right: term-frequency saturation curves for different k1 values](@/assets/images/rag/bm25-curves.png)

<p class="text-center text-sm">Figure 11: Left, BM25 IDF vs standard IDF. Right, term-frequency saturation for different k₁. Source: <a href="https://mbrenndoerfer.com/writing/bm25-search-algorithm-elasticsearch-implementation">Michael Brenndoerfer, "BM25 Search Algorithm"</a>.</p>

- **IDF:** a term in fewer than half the documents scores positive; in more than half, negative. Rare terms are the ones that separate documents.
- **Saturation:** the first mention counts most. A higher $k_1$ gives more credit for repeats; $k_1 = 0.5$ is close to binary (present or not).
- No training and no vectors. Very hard to beat when the query depends on exact terms.

## DPR in Practice

![DPR: passages are encoded offline into a vector index; at query time only the query is encoded and compared by dot product](@/assets/images/rag/dpr-offline-online.png)

<p class="text-center text-sm">Figure 12: DPR's offline and online stages. Diagram from the CS 329Z lecture slides; DPR from <a href="https://arxiv.org/abs/2004.04906">Karpukhin et al., 2020, "Dense Passage Retrieval for Open-Domain Question Answering"</a>.</p>

- **Offline:** the passage encoder runs once over the whole corpus → vector index.
- **Online:** encode only the query, then run maximum inner product search (MIPS) for the top $k$.
- **Which side is expensive?** Passage encoding covers the whole corpus, but runs once and off the query path. Query encoding runs on every request, but on one short input.

**Training:** contrastive loss for question $q_i$, positive $p_i^+$ and negatives $p_{i,j}^-$:

$$
\mathcal{L}_i = -\log \frac{\exp\big(s(q_i, p_i^+)\big)}{\exp\big(s(q_i, p_i^+)\big) + \sum_{j=1}^{n} \exp\big(s(q_i, p_{i,j}^-)\big)}, \qquad s(q, p) = E_Q(q)^\top E_P(p)
$$

- Pulls the positive towards the question and pushes the negatives away. Updates both encoders.
- **In-batch negatives:** the other questions' positives in the same batch. Free.
- **BM25 hard negatives:** share words with the question but don't contain the answer. Teach the model to look past word overlap.

**DPR vs BM25:** DPR wins on most open-domain QA benchmarks, even with little labelled data. The exception is SQuAD: its questions were written while looking at the passage, so word overlap favours BM25.

## Retrieval Metrics

| Metric | Measures | Order matters? |
| --- | --- | --- |
| Hit@k | Any relevant passage in the top $k$ | No |
| Failed@k | No relevant passage in the top $k$ ($= 1 - \text{Hit@}k$) | No |
| Recall@k | Fraction of the relevant passages in the top $k$ | No |
| MRR@k | Rank of the first relevant passage | Yes |
| nDCG@k | Graded relevance, discounted by position | Yes |

Notation: $Q$ = queries, $R_q$ = relevant passages for $q$, $\text{Top}_k(q)$ = what was returned.

**Hit@k / Failed@k** (Anthropic's contextual retrieval reports Failed@20):

$$
\text{Hit@}k = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{1}\big[R_q \cap \text{Top}_k(q) \neq \emptyset\big], \qquad \text{Failed@}k = 1 - \text{Hit@}k
$$

**Recall@k:**

$$
\text{Recall@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{|R_q \cap \text{Top}_k(q)|}{|R_q|}
$$

**MRR@k** (a query scores 0 if nothing relevant is in the top $k$):

$$
\text{MRR@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}
$$

**nDCG@k** (divide by the ideal ranking's DCG, so it lies between 0 and 1):

$$
\text{DCG}_q\text{@}k = \sum_{i=1}^{k} \frac{\text{rel}_{q,i}}{\log_2(i + 1)}, \qquad \text{nDCG@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{\text{DCG}_q\text{@}k}{\text{IDCG}_q\text{@}k}
$$

## Hybrid Search and RRF

- BM25 misses paraphrases and synonyms. Dense retrieval misses rare literals (error codes, IDs, numbers). → Run both and fuse the results.
- Their scores aren't on the same scale, so fuse **ranks**, not scores, with **reciprocal rank fusion (RRF)**:

$$
\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}, \qquad k = 60
$$

- **Example:** ranked 1st by BM25 only → $\frac{1}{61} \approx 0.016$. Ranked 4th by BM25 and 2nd by DPR → $\frac{1}{64} + \frac{1}{62} \approx 0.032$. Agreement beats a single top spot.
- No per-corpus tuning, and it works with any number of retrievers.

## How Query and Document Interact

![Four ways to score a query against a document: representation-based similarity, a query-document interaction matrix, all-to-all interaction, and late interaction](@/assets/images/rag/late-interaction.png)

<p class="text-center text-sm">Figure 13: Four ways for a query and a document to interact. Source: <a href="https://arxiv.org/abs/2004.12832">Khattab &amp; Zaharia, 2020, "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT"</a>.</p>

| | Type | How | Docs precomputed? | Trade-off |
| --- | --- | --- | --- | --- |
| (a) | Bi-encoder (DPR) | One vector each, inner product | Yes | Fastest; one vector must hold the whole document |
| (b) | Interaction matrix | Term-by-term similarity matrix, scored by CNNs or kernels | No | Query and document must be processed together |
| (c) | Cross-encoder | Concatenate, full attention across both | No | Most accurate, slowest |
| (d) | Late interaction (ColBERT) | One vector per token, interact only at scoring | Yes | Near cross-encoder accuracy at much lower cost |

- **Rule:** there are far more documents than queries, so do document work offline. Only (a) and (d) allow it.
- So cross-encoders (Humeau et al., 2020) are for **reranking a shortlist**, not searching a corpus.

### ColBERT

- One vector per token, scored with **MaxSim**: for each query token, take its best-matching document token, then sum over query tokens.

$$
S_{q,d} = \sum_{i \in q} \max_{j} \; \mathbf{q}_i \cdot \mathbf{d}_j
$$

- The document encoder runs offline, like DPR, but the index stores token vectors (much bigger).
- Matches a BERT cross-encoder reranker while being orders of magnitude faster, and beats BM25 as a standalone retriever.

## Fast vs Slow Retrievers

| Retriever | Precomputed offline | Query latency | Wins on | Breaks on |
| --- | --- | --- | --- | --- |
| BM25 (sparse) | Inverted index | Fast | Exact terms: IDs, names, error codes | Paraphrases, synonyms |
| DPR (bi-encoder) | One vector per passage | Fast | Semantic match at corpus scale | Rare literals; needs labelled pairs |
| ColBERT (late interaction) | One vector per token | Middle | Token-level evidence at scale | Index size: stores tokens, not documents |
| Cross-encoder (BERT-base) | Nothing | Slow | Accuracy on a shortlist | Can't scan a whole corpus |

- **Choosing:** depends on the data (a social media post vs an entity-heavy financial document), what can be precomputed, the latency budget, and where each retriever breaks.

# Agentic RAG

A fixed pipeline never decides **whether** to retrieve, **what** to ask, or **when to stop**. Agentic RAG makes retrieval an action the agent takes:

1. Retrieve, or answer directly?
2. If retrieving, what query?
3. Is the result good enough to stop?

| | Self-RAG | CRAG | Search-R1 |
| --- | --- | --- | --- |
| Who decides | The generator, via trained reflection tokens | A separate small evaluator | A search policy learned with RL |
| Changes the generator? | Yes | No (plug-and-play) | Yes |
| Main cost | Training data labelled with critique tokens | Extra evaluator + web search | RL training |

## Self-RAG

[Self-RAG](https://arxiv.org/abs/2310.11511): one model retrieves, generates and critiques, using special **reflection tokens**.

1. **Retrieve on demand:** emits a _Retrieve_ token when it needs evidence.
2. **Generate in parallel:** one candidate segment per retrieved passage.
3. **Critique and select:** is the passage relevant? Is the segment supported? Keep the best and continue.

![Self-RAG retrieves on demand, generates a segment per retrieved passage, then critiques and picks the best segment](@/assets/images/rag/self-rag.png)

<p class="text-center text-sm">Figure 14: Self-RAG answering "How did US states get their names?". Source: <a href="https://arxiv.org/abs/2310.11511">Asai et al., 2024, "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"</a>.</p>

## CRAG (Corrective RAG)

[CRAG](https://arxiv.org/abs/2401.15884): a lightweight **retrieval evaluator** sits between the retriever and the generator, grades the retrieved documents, and its confidence picks an action:

- **Correct:** keep and refine. Split into strips, drop the irrelevant ones, recombine.
- **Incorrect:** discard, rewrite the query, search the web.
- **Ambiguous:** do both.

![CRAG: a retrieval evaluator grades retrieved documents as correct, ambiguous or incorrect, triggering knowledge refinement, web search, or both](@/assets/images/rag/crag.png)

<p class="text-center text-sm">Figure 15: CRAG's retrieval evaluator choosing between refining and searching for new knowledge. Source: <a href="https://arxiv.org/abs/2401.15884">Yan et al., 2024, "Corrective Retrieval Augmented Generation"</a>.</p>

- The generator is untouched, so it plugs into any RAG stack. Essentially a decision tree run by a small model.

## Search-R1

[Search-R1](https://arxiv.org/abs/2503.09516): instead of hand-designing the loop, **learn the search policy with RL**. The model interleaves `<think>`, `<search>`, `<information>` and `<answer>` tags.

```text
Question: Who is older, Jed Hoyer or John William Henry II?

<think> I need to determine if Jed Hoyer or John William Henry II is older.
        I'll search for their ages. </think>
<search> Jed Hoyer or John William Henry II </search>
<information> Doc 1 (Title: "Jed Hoyer") ... </information>

<think> I found out that Jed Hoyer is a person. Now I need to find his age
        and compare it to John William Henry II's age. </think>
<search> John William Henry II </search>
<information> Doc 1 (Title: "John W. Henry") ... born on September 13, 1949 ... </information>

<think> I found out that John William Henry II was born on September 13, 1949.
        Now I need to find Jed Hoyer's birth year to compare. </think>
<search> Jed Hoyer birth year </search>
<information> Doc 1 (Title: "Jed Hoyer") ... </information>

<think> I found out that Jed Hoyer was born on December 7, 1973. Now I can
        compare his birth year to John William Henry II's birth year. </think>
<answer> John William Henry II </answer>
```

- Three searches, refining the query each time, with no hand-written plan. That's the difference between a workflow and an agent.
- **Training:** PPO or GRPO. During rollout, each `<search>` query goes to a search engine and the results come back as `<information>` tokens.
- **Reward:** outcome only. Is the final answer correct?
- Beats standard RAG, chain of thought and other baselines. During training, the number of searches and the reward rise together.

# Where RAG Breaks

| Retrieval side | Reader side | Loop side |
| --- | --- | --- |
| **Recall ceiling:** if the evidence was never retrieved, nothing downstream can fix it | **Lost in the middle:** evidence in the middle of a long context gets used less | **Compounding errors:** an early mistake affects every later decision |
| **Stale index:** documents and embeddings aren't kept up to date | **Distraction:** similar-looking but irrelevant passages pull the answer off course | **No stopping rule:** no clear condition for when the agent is done |
| **Permission leaks:** the retriever surfaces content the user isn't allowed to see | **Evidence conflict:** sources disagree with each other or with the model's own knowledge | **Prompt injection:** retrieved text steers the agent, e.g. instructions planted in a document |

- **Compounding errors** are the big one: bad retrieval at the start means no good answer at the end. Agentic methods target this (self-critique, a separate judge, learned re-searching), but it's still an open problem.

**Takeaway:** RAG is a design principle, not a fixed pipeline. Find the right evidence at the right time, show where it came from, and update the index, not the weights, when the facts change.
