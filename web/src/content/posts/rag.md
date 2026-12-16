---
title: RAG (Retrieval-Augmented Generation)
description: Building Blocks
pubDatetime: 2026-12-13T00:00:00+11:00
tags:
  - ai-agents
  - llms
  - RAG
---

The design principle behind rag is to not have the models answer every query from its training data that is memorized but instead we want them to think about finding the information at the right time when needed from the right place.

This is a dynamic process and when the effects change we want to update the index not the model weights.

![Highlevel diagram of RAG setup](@/assets/images/rag/rag-pipeline.svg)

<p class="text-center text-sm">Figure 1: Highlevel diagram of RAG setup. The model never saw the new rate limit during training, it reads it from the index at query time.</p>

Open domain QA is a classical setup and this is very similar to todays RAG [chen et. al 2017]. Here we have a Retriever and Reader for seperate puporpuses of the process where the division of labour of having the retriver narrowing down the articles and the reader doing the fine grain process of combing through for information. 

Formally the idea of the retirveer-reader framework is:

**Input:** a large collection of documents $\mathcal{D} = D_1, D_2, \dots, D_N$ and a question $Q$

**Output:** an answer string $A$

$$
\begin{aligned}
\text{Retriever:}\quad & f(\mathcal{D}, Q) \longrightarrow P_1, \dots, P_K \\
\text{Reader:}\quad & g\big(Q, \{P_1, \dots, P_K\}\big) \longrightarrow A
\end{aligned}
$$

- **Retriever:** In the early days a standard TF-IDF information-retrieval sparse model (a fixed module). $K$ is pre-defined (e.g. 100).
- **Reader:** a neural reading comprehension model, so this step is a reading comprehension problem. It could be trained on SQuAD and other distantly-supervised QA datasets, or be a zero-shot LLM (ChatGPT etc.). And this is where the ideas of NN (Neural Nets) proved to be very useful

## RAG architecture

![Highlevel diagram of RAG setup](@/assets/images/rag/rag-arch.png)

The improtant part here is that the frozen part is the document index and this is an end to end traning pipeline and the gradient will flow through the generator back to the Quwey encoder. 

A lot of follow up work was built up on this architechture of RAG and we will go over the what the retriever and generator does seperatley and how we train them !


### Deep Dive into RAG

- Formally the retriver is $p(z | x)$ that returns the top-k passages for a query $x$

- A generator $p(y|x,z)$ that write teh answer one toke at a time, give the query $x$ and teh retrieved passage $z$.

So the high level idea can be decompossed here for an expected answer $y$ as:

$$
p(y \mid x) \approx \sum_{z \in \text{top-}K} p(z \mid x)\, p(y \mid x, z)
$$

The actual process has 2 vairances:
1. RAG-Seqyanece: pick one passage and generate the whole answer with it in one go

2. RAG-Token: Every time we are going to re-weight the passage at every token of the answer

We jointily train the retriever and generator under the negative loss that we are trying to minimize for the target $y$. A familiar equation for the formal definition of this is: $\sum_{j} -\log (p(y_j|x_j))$


## Retriver 
So in the classic rag fashion the retrever is called DPR (Dense Passage Retriever) and we use 2 BERT style encoders here for a document and query encoder $\mathbf{d}(z)$ and $\mathbf{q}(x)$ respectivley. Afterward we look at the inner product to get the score for the document.

$$
p(z \mid x) \propto \exp\big(\mathbf{d}(z)^\top \mathbf{q}(x)\big)
$$

<div class="border-border my-6 rounded-md border px-4 py-1">

`For the math nerds:` The transposition is to allow for multiplication of the vectors (we change one of the column vectors to a row here). 

Taking the dot product of the document and query encoders results tells us how similar they are and exponential function prevents negatives slipping in and gives us a score for each $\mathbf{d}(z)^\top \mathbf{q}(x)$ which we can turn to a probability by divindin by the totoal over all passages $z$

</div>

## Generator: BART
You can use any type of sequence to sequence model here, BART is an early architeture. We let the decoder right the answer one token at a time after we given the query $x$ and a retirved passage $z$. For BART's case we concatinate $x$ and $z$ at the prompt.

### Different vairants of RAG

![Naive, Advanced and Modular RAG compared](@/assets/images/rag/rag-types.png)

<p class="text-center text-sm">Figure 2: Naive, Advanced and Modular RAG. Source: <a href="https://arxiv.org/pdf/2312.10997">Gao et al., 2023, "Retrieval-Augmented Generation for Large Language Models: A Survey"</a>.</p>

Compared to the naive approach here on the left there are other approaches where:

1. We can add components like doing some query routing, expansion and re-writing furing pre-writing

2. During post-retirval re-ranking or summarizing

3. Modularize each process of RAG.

# Indexing 
So, how do we make sure that there _enough context_ in each prompt ? The token representation through embeddings. Heres  a few, 

![Types of embeddings and what one vector covers](@/assets/images/rag/embedding-types.png)

<p class="text-center text-sm">Figure 3: Types of embeddings, with examples and what a single vector represents.</p>

Retireval need both fixed dimmenion vecotr per chunk and a good similarity emtric, like cosine or inner dot product.

## Retrival: Chuncking Process
There multiple ways to chunking, the important idea is to make sure the segmants / chunks are not too small or too big.

- Fixed size chunking
- Semantic chunking

Advanced approaches,

- Context enrich chunking: Carry additional metadata or summaries per chunk
- AI driven dynamic chunkings: Use LLMs to detec natural break points.

Chunking example,

![The same passage split with fixed-size chunking, fixed-size chunking with overlap, and structure-based chunking](@/assets/images/rag/chunking-example.png)

<p class="text-center text-sm">Figure 4: One passage chunked three ways. Fixed-size chunking splits the milestone deadline across two chunks, overlap keeps it whole, and splitting on headings keeps the whole section together.</p>

Sometimes a chunk may not contain the infomation we are askign for. 

![A plain chunk compared with a contextualised chunk for a revenue-growth query](@/assets/images/rag/contextualized-chunk.png)

<p class="text-center text-sm">Figure 5: On its own, the chunk doesn't name the company, the quarter or the baseline revenue. The contextualised chunk adds that context so it can answer the query. Source: <a href="https://www.anthropic.com/engineering/contextual-retrieval">Anthropic, "Introducing Contextual Retrieval"</a>.</p>

We need an apporach to add the information we find from another chunk back to the retirved chunk, the mechanism is called `Contextualized Chunking`

<!-- Might need to change this up!-->
Here for each segment we are going to run a prompt for each document and then prepend the chunks. In practive we use both embeddings here because embeddings give us semantic meaning match. 


![Contextual retrieval preprocessing: each chunk is situated within its document by a prompt, then the contextualised chunks are indexed with both embeddings and TF-IDF](@/assets/images/rag/contextual-retrieval.png)

<p class="text-center text-sm">Figure 6: Contextual retrieval preprocessing. An LLM writes 50–100 tokens of context for every chunk, which are prepended before the chunk is embedded and indexed with TF-IDF. Source: <a href="https://www.anthropic.com/engineering/contextual-retrieval">Anthropic, "Introducing Contextual Retrieval"</a>.</p> 

Combining embeddings help, like contextual embeddings + BM25 by increasing semantic meaning.

**Late Chunking**
Normal segment sengments to different components and for each we get there embeddings and that is the unit for retireval but, you loose the idea of the entire documents. You can instead generate emdebings for the entire document and then chunk

![Naive chunking embeds each chunk independently, while late chunking embeds the whole document first and then pools token embeddings per chunk](@/assets/images/rag/late-chunking.png)

<p class="text-center text-sm">Figure 7: Naive chunking vs late chunking. Naive chunking embeds each chunk on its own (i.i.d. embeddings). Late chunking runs the whole document through the embedding model first, then pools the token embeddings for each chunk, so every chunk embedding carries context from the rest of the document. Source: <a href="https://arxiv.org/abs/2409.04669">Günther et al., 2024, "Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models"</a>.</p>

WHen your chunk size is small the imporvement can be seen in late chunking compared to the naive / normal approach above.

## Tree-structured Indexing : RAPTOR

Everything so far has been flat. We cut the document into chunks and every chunk sits next to the others in a line. That's fine when the answer lives inside one chunk, but some questions have answers that are spread across the whole document, and no single chunk can answer them. [RAPTOR](https://arxiv.org/abs/2401.18059) (Sarthi et al., 2024) borrows from data structures and organises the chunks into a tree instead.

The tree is built bottom up:

1. Embed each chunk. These are the leaves.
2. Cluster the chunk embeddings.
3. Summarise each cluster with an LLM.
4. Embed the summaries, then repeat the clustering and summarising on them until you reach a root.

![RAPTOR builds a tree by clustering chunks and summarising each cluster with an LLM, layer by layer](@/assets/images/rag/raptor-tree.png)

<p class="text-center text-sm">Figure 8: The RAPTOR tree (left) and how one layer is formed (right): cluster the nodes below, then summarise each cluster with an LLM. Source: <a href="https://arxiv.org/abs/2401.18059">Sarthi et al., 2024, "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"</a>.</p>

At query time we retrieve across every level of the tree at once. A detailed question tends to match a leaf, and a thematic question matches a summary node higher up. The paper's example asks two questions about Cinderella: _"What is the central theme of the story?"_ and _"How did she find a happy ending?"_. DPR can only return leaf chunks. RAPTOR picks summary nodes, and the context it returns usually already contains what DPR found, either directly or folded into a summary. The second question shows why that matters: you need to work out who "she" is and what the happy ending was, which takes more than one layer of meaning.

## GraphRAG

If a tree helps, the next step up is a graph. Some questions aren't about one paragraph or even one document. Something like "how does the public perceive this topic?" needs to be synthesised across many documents, and there's no chunk anywhere that holds the answer.

[GraphRAG](https://arxiv.org/abs/2404.16130) (Edge et al., 2024) builds a knowledge graph at indexing time:

- Chunk the source documents and ask an LLM to pull out the entities and the relationships between them.
- Connect those into a knowledge graph, then run a community detection algorithm to group related entities into clusters.
- Have an LLM write a summary for each community.

At query time we don't search chunks at all. Each relevant community summary answers the question on its own, and those partial answers are merged into one global answer. Which communities count as relevant is a design choice. You can score each community's relevance to the query (a sports question should pull in the sport and games clusters) and combine partial answers from several of them.

![GraphRAG pipeline: documents are turned into a knowledge graph of entities and relationships at indexing time, and community summaries are combined into a global answer at query time](@/assets/images/rag/graphrag.png)

<p class="text-center text-sm">Figure 9: The GraphRAG pipeline (left) and the graph communities it detects (right). Source: <a href="https://arxiv.org/abs/2404.16130">Edge et al., 2024, "From Local to Global: A Graph RAG Approach to Query-Focused Summarization"</a>.</p>

What makes the graph approach powerful is that it isn't limited to text. The same idea works on images, molecules, social networks, citation networks and existing knowledge graphs, which is a big part of why RAG as a design principle generalises so well.

The catch is cost. Each step up from flat chunks to contextual retrieval, then to trees and graphs, is designed for higher-level questions rather than exact answer lookup, and each one is more expensive to build. Many large-scale QA systems still prefer the simpler techniques because they're fast and cover most questions. The LLM used to build these indexes needs to be capable, but it doesn't need to be state of the art. In practice people use a small, capable model and choose it by weighing retrieval quality against the cost and speed of the model.

## Vector Search

Once every chunk has an embedding, retrieval comes down to one task: given a query vector, return the top-$k$ of $N$ chunk vectors.

The simple way is **exact search**, a brute-force scan that compares the query with every vector. That costs $O(N \cdot d)$ per query for $N$ vectors of dimension $d$, and with $N$ in the millions it gets very expensive.

Instead we use **approximate nearest neighbour (ANN)** search, which trades a little recall for a lot of speed. Rather than searching everything, we only search a small region:

- **Inverted File Index (IVF):** cluster the index, then probe only the clusters whose centroids are nearest the query.
- **Product Quantisation (PQ):** compress each vector into a short code, so every comparison is cheaper and the index is smaller.
- **HNSW:** a multi-layer proximity graph that we search by greedily descending from a coarse layer to a fine one.

### HNSW (Hierarchical Navigable Small World)

HNSW is one of the most widely used approaches, so it's worth a closer look. All vectors live in layer 0 at the bottom, and each layer above holds a thinner sample of them. A search starts at the top layer and greedily hops towards the query. When it can't get any closer on the current layer, it drops down a layer and carries on, until it reaches layer 0. That takes roughly $\log N$ hops and still gives high recall.

![HNSW search descends through layers, hopping greedily towards the query on each layer before dropping down](@/assets/images/rag/hnsw.png)

<p class="text-center text-sm">Figure 10: An HNSW search. It starts at the sparse top layer and greedily moves towards the query, dropping a layer each time it gets stuck, until it reaches the nearest neighbour (green) in layer 0. Source: <a href="https://arxiv.org/abs/1603.09320">Malkov &amp; Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"</a>.</p>

<div class="border-border my-6 rounded-md border px-4 py-1">

`For the math nerds:` How is the graph built? It's a randomised algorithm. We insert one vector at a time and pick its top layer at random, with the probability falling off for each layer up, so most nodes stay in layer 0 and only a few reach the top. Then, on every layer the node lives in, we link it to its $M$ nearest neighbours, plus extra links chosen by a heuristic that reach across to other clusters. Those cross-cluster links are what stop the greedy walk getting trapped inside one cluster.

</div>

# Retrieval

Now for the retriever itself. We already met DPR earlier, but it's one of several options. Broadly there are three families:

- **Word overlap (sparse):** BM25
- **Vector retrieval (dense):** DPR, sentence embeddings
- **Other neural systems:** ColBERT

## BM25

BM25 comes from the 1990s, and it's still the baseline every retrieval paper reports today. It's basically TF-IDF with a couple of tweaks:

$$
\text{score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D)\,(k_1 + 1)}{f(q_i, D) + k_1 \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}
$$

$$
\text{IDF}(q_i) = \ln\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5}\right)
$$

- $f(q_i, D)$ is how often the query term $q_i$ occurs in document $D$.
- $N$ is the number of documents in the collection, and $n(q_i)$ is how many of them contain $q_i$.
- $|D| / \text{avgdl}$ compares the document's length with the average, and $b$ controls how much we normalise for length.
- $k_1$ controls how quickly repeated terms stop adding to the score.

The formula looks scary, so here's the intuition instead of walking through every term.

![Left: BM25 IDF against document frequency, going negative past 50%. Right: term-frequency saturation curves for different k1 values](@/assets/images/rag/bm25-curves.png)

<p class="text-center text-sm">Figure 11: Left, BM25's IDF compared with standard IDF. Right, how the term-frequency part saturates for different values of k₁. Source: <a href="https://mbrenndoerfer.com/writing/bm25-search-algorithm-elasticsearch-implementation">Michael Brenndoerfer, "BM25 Search Algorithm"</a>.</p>

- **IDF (left):** a term that appears in fewer than half the documents gets a positive score, and a term that appears in more than half gets a negative one. That's what we want, because the useful terms are the ones that make a document stand out.
- **Term frequency saturation (right):** a single mention scores 1. A higher $k_1$ gives more credit for repeats before the curve flattens. A small $k_1$ (0.5) flattens almost straight away, so it's close to binary: the word is either there or it isn't.

So IDF decides which words matter, and saturation stops any one word from dominating the score. There's no training and there are no vectors, and it's very hard to beat when the query depends on exact terms.

## DPR, revisited

Earlier we saw how DPR scores a passage. The part that makes it practical is the split between offline and online work.

![DPR: passages are encoded offline into a vector index; at query time only the query is encoded and compared by dot product](@/assets/images/rag/dpr-offline-online.png)

<p class="text-center text-sm">Figure 12: DPR's offline and online stages. Diagram from the CS 329Z lecture slides; DPR from <a href="https://arxiv.org/abs/2004.04906">Karpukhin et al., 2020, "Dense Passage Retrieval for Open-Domain Question Answering"</a>.</p>

The passage encoder and the query encoder are two separate BERTs. Every passage goes through the passage encoder once, offline, and the vectors are stored in an index. At query time we only encode the question and run a maximum inner product search (MIPS) to get the top $k$. A quick quiz: which side is expensive? The passage side runs over the whole corpus, but it only runs once and never sits in the query path. The query side runs on every request, but on a single short input.

### Training DPR

DPR is trained with a contrastive loss. For a question $q_i$ with a correct passage $p_i^+$ and $n$ negative passages $p_{i,j}^-$:

$$
\mathcal{L}_i = -\log \frac{\exp\big(s(q_i, p_i^+)\big)}{\exp\big(s(q_i, p_i^+)\big) + \sum_{j=1}^{n} \exp\big(s(q_i, p_{i,j}^-)\big)}, \qquad s(q, p) = E_Q(q)^\top E_P(p)
$$

It's a negative log softmax of the positive against the negatives, so the correct passage gets pulled closer to the question and the others get pushed away. The gradient updates both encoders.

The key design question is where the negatives come from:

- **In-batch negatives:** the other questions' passages in the same batch. You get these for free because training is already batched.
- **BM25 hard negatives:** passages that share words with the question but don't contain the answer. These are what teach the model to look beyond word overlap.

### How does DPR compare with BM25?

Trained with both kinds of negatives, DPR beats BM25 on most open-domain QA benchmarks, and it gets there with surprisingly little data: a few thousand labelled question–passage pairs is enough. The exception is SQuAD, where questions were written while looking at the passage, so they share lots of exact words with it and BM25 holds its own.

## Scoring a Retriever

Retrieval papers report a lot of metrics, so here they are in one place. $Q$ is the set of queries, $R_q$ is the set of relevant passages for query $q$, and $\text{Top}_k(q)$ is what the retriever returned.

**Hit@k** is 1 if any relevant passage is in the top $k$, otherwise 0. Its position inside the top $k$ doesn't matter.

$$
\text{Hit@}k = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{1}\big[R_q \cap \text{Top}_k(q) \neq \emptyset\big]
$$

**Failed@k** is the opposite: the share of queries where nothing relevant made the top $k$. This is the metric Anthropic used for contextual retrieval, where contextual embeddings plus BM25 roughly halved the failure rate.

$$
\text{Failed@}k = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{1}\big[R_q \cap \text{Top}_k(q) = \emptyset\big] = 1 - \text{Hit@}k
$$

**nDCG@k** cares about the order. DCG adds up the relevance of each passage, discounted by how far down the list it appears, and dividing by the ideal ranking's DCG (IDCG) normalises it to between 0 and 1:

$$
\text{DCG}_q\text{@}k = \sum_{i=1}^{k} \frac{\text{rel}_{q,i}}{\log_2(i + 1)}, \qquad \text{nDCG@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{\text{DCG}_q\text{@}k}{\text{IDCG}_q\text{@}k}
$$

**MRR@k** only looks at where the first relevant passage lands, averaged over all queries. It counts as 0 if nothing relevant is in the top $k$.

$$
\text{MRR@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}
$$

**Recall@k** is the fraction of all the relevant passages for a query that made it into the top $k$:

$$
\text{Recall@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{|R_q \cap \text{Top}_k(q)|}{|R_q|}
$$

## Hybrid Search and Reciprocal Rank Fusion

BM25 and DPR fail in different ways. BM25 misses paraphrases and synonyms. Dense retrieval misses rare literals like error codes, product IDs and specific numbers. So why not take the best of both? **Hybrid search** runs both retrievers and fuses the two ranked lists.

The problem is that the scores from different retrievers aren't on the same scale, so you can't just add them. **Reciprocal rank fusion (RRF)** merges positions instead of raw scores:

$$
\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}, \qquad k = 60
$$

For example, a document ranked 1st by BM25 that DPR didn't return at all scores $\frac{1}{61} \approx 0.016$. A document ranked 4th by BM25 and 2nd by DPR scores $\frac{1}{64} + \frac{1}{62} \approx 0.032$, so agreement between the retrievers beats a single top spot. RRF needs no per-corpus tuning, and it works with any number of retrievers.

## Bi-encoders, Cross-encoders and Late Interaction

The last design choice is how the query and the document meet inside the model.

![Four ways to score a query against a document: representation-based similarity, a query-document interaction matrix, all-to-all interaction, and late interaction](@/assets/images/rag/late-interaction.png)

<p class="text-center text-sm">Figure 13: Four ways for a query and a document to interact. Source: <a href="https://arxiv.org/abs/2004.12832">Khattab &amp; Zaharia, 2020, "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT"</a>.</p>

- **(a) Representation-based (bi-encoder):** encode the query and the document separately into one vector each, then take their inner product. This is DPR. It's the fastest, but a single vector has to squeeze in the whole document.
- **(b) Query–document interaction:** build a big term-by-term similarity matrix between the query and the document, then score it with CNNs or kernels.
- **(c) All-to-all interaction (cross-encoder):** concatenate the query and the document and pass them through a transformer together, with full attention across both. It's the most accurate, but also the slowest.
- **(d) Late interaction:** encode the query and the document separately, keep a vector for every token, and only let them interact at scoring time.

The thing to remember is that there are a lot of documents, so whatever document work we can do offline, we want to do offline. In (a) and (d) the document side can be precomputed, and at query time we just encode the query and compute the score. In (b) and (c) the query and document have to go through the model together, so nothing can be precomputed. That's why cross-encoders (Humeau et al., 2020) are used to **rerank** a short list, not to search a whole corpus.

### ColBERT

ColBERT is the late interaction approach. It keeps one vector per token and scores with **MaxSim**: for each query token, find the document token it matches best, then add those best matches up across all the query tokens.

$$
S_{q,d} = \sum_{i \in q} \max_{j} \; \mathbf{q}_i \cdot \mathbf{d}_j
$$

The document encoder runs offline, just like DPR. The difference is that the index stores token vectors rather than one vector per passage.

The result is cross-encoder-level accuracy at a fraction of the cost: ColBERT matches a full BERT reranker while being orders of magnitude faster, and it comfortably beats BM25 when used as a retriever on its own.

## Fast vs Slow Retrievers

Putting it all together:

| Retriever | Precomputed offline | Query latency | Wins on | Breaks on |
| --- | --- | --- | --- | --- |
| BM25 (sparse) | Inverted index | Fast | Exact terms: IDs, names, error codes | Paraphrases, synonyms |
| DPR (bi-encoder) | One vector per passage | Fast | Semantic match at corpus scale | Rare literals; needs labelled pairs |
| ColBERT (late interaction) | One vector per token | Middle | Token-level evidence at scale | Index size: stores tokens, not documents |
| Cross-encoder (BERT-base) | Nothing | Slow | Accuracy on a shortlist | Can't scan a whole corpus |

Which one to use depends on your data. A social media post looks nothing like a financial document full of specific entities, so think about what can be precomputed, how much query latency you can afford, and where each retriever breaks.

# Agentic RAG

Everything so far answers one question well, but the pipeline is fixed. Nothing in it decides **whether** to retrieve, **what** to ask, or **when to stop**. The agentic version makes retrieval an action that the agent takes, which leaves it with three decisions:

1. Retrieve, or answer directly?
2. If retrieving, what query should it issue?
3. Is the result good enough to stop?

## Self-RAG

[Self-RAG](https://arxiv.org/abs/2310.11511) (Asai et al., 2024) teaches a single model to retrieve, generate and critique, by having it emit special reflection tokens alongside its normal text.

1. **Retrieve on demand:** the model starts writing and emits a _Retrieve_ token when it decides it needs evidence.
2. **Generate segments in parallel:** it writes a candidate continuation for each retrieved passage.
3. **Critique and select:** it critiques each candidate. Is the passage relevant? Is the segment supported by it? Then it ranks the candidates, keeps the best and carries on.

![Self-RAG retrieves on demand, generates a segment per retrieved passage, then critiques and picks the best segment](@/assets/images/rag/self-rag.png)

<p class="text-center text-sm">Figure 14: Self-RAG answering "How did US states get their names?". Source: <a href="https://arxiv.org/abs/2310.11511">Asai et al., 2024, "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"</a>.</p>

The decisions about when to retrieve and how to critique are trained into the generator itself. The cost is the training pipeline, which needs data labelled with these critique tokens.

## CRAG

[Corrective RAG](https://arxiv.org/abs/2401.15884) (Yan et al., 2024) takes a different approach. It leaves the generator alone and puts a lightweight **retrieval evaluator** between the retriever and the generator. The evaluator grades the retrieved documents and produces a confidence score, which maps to an action:

- **Correct:** keep the documents and refine them. Break them into small strips, filter out the irrelevant ones, and recombine the rest.
- **Incorrect:** throw the documents away, rewrite the query and search the web instead.
- **Ambiguous:** do both.

![CRAG: a retrieval evaluator grades retrieved documents as correct, ambiguous or incorrect, triggering knowledge refinement, web search, or both](@/assets/images/rag/crag.png)

<p class="text-center text-sm">Figure 15: CRAG's retrieval evaluator choosing between refining the retrieved knowledge and searching for new knowledge. Source: <a href="https://arxiv.org/abs/2401.15884">Yan et al., 2024, "Corrective Retrieval Augmented Generation"</a>.</p>

Because the generator is never touched, CRAG is plug-and-play on any RAG stack. It's a decision tree run by a separate, small model.

## Search-R1

With models getting better at reasoning, the next question is whether R1-style thinking can improve the search process. Instead of hand-designing the loop, [Search-R1](https://arxiv.org/abs/2503.09516) (Jin et al., 2025) **learns the search policy with RL**. The model interleaves `<think>`, `<search>`, `<information>` and `<answer>` tags. Here's a real trajectory, with the retrieved passages cut short:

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

It searched three times and refined the query each time, and nobody wrote that plan for it. This is the difference between a workflow and an agent. (Because the passages in the trace are truncated, it doesn't show every detail the model actually read.)

Training is a standard PPO or GRPO setup with one change to the rollout. Whenever the policy emits a `<search>` query, it goes to a search engine, and the results come back into the context as `<information>` tokens. The reward is outcome-only: is the final answer correct?

It works well: Search-R1 beats standard RAG, chain of thought and other baselines across the QA benchmarks in the paper. As training goes on, the number of searches and the reward climb together, so the model really is learning to search more and better.

# Where RAG Breaks

RAG is powerful, but it's also hard to predict what will go wrong. The failure modes fall into three groups:

| Retrieval side | Reader side | Loop side |
| --- | --- | --- |
| **Recall ceiling:** if the evidence was never retrieved, nothing downstream can fix it | **Lost in the middle:** position bias, so evidence in the middle of a long context gets used less | **Compounding errors:** an early mistake affects every later decision |
| **Stale index:** documents and embeddings aren't kept up to date | **Distraction:** similar-looking but irrelevant passages pull the answer off course | **No stopping rule:** no clear condition for when the agent is done |
| **Permission leaks:** the retriever surfaces content the user isn't allowed to see | **Evidence conflict:** sources disagree with each other, or with the model's own knowledge | **Prompt injection:** retrieved text steers the agent, e.g. instructions an attacker planted in a document |

Compounding errors are the big one for the classic pipeline. If retrieval goes wrong at the start, there's no way to get a good answer at the end. That's exactly the gap the agentic approaches try to close with self-reflection and critique (Self-RAG), a separate judge (CRAG) or learned re-searching (Search-R1), but in practice it's still a concern.

The takeaway for me is that RAG is less a fixed pipeline and more a design principle: find the right evidence at the right time, show where it came from, and update the index, not the weights, when the facts change.
