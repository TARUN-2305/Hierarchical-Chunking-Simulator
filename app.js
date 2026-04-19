const { useEffect, useMemo, useRef, useState } = React;

const SAMPLE_DATASETS = {
  technical: {
    label: "Technical Architecture",
    query: "How does hierarchical retrieval reduce context fragmentation in the indexing pipeline?",
    text: `# System Overview
The retrieval platform ingests long operational manuals, design notes, and implementation guides. A preprocessing stage normalizes whitespace, expands abbreviations, and preserves heading boundaries so that structural cues survive indexing.

## Ingestion Pipeline
The ingestion pipeline extracts metadata, removes boilerplate footers, and maps each page into a canonical document object. When pages contain headings, numbered procedures, or bullet lists, those markers are stored because they are valuable anchors during hierarchical chunking.

## Chunking Strategy
Naive fixed chunking often slices procedures in the middle of a step. As a result, the embedding for the fragment becomes noisy and retrieval may return an isolated clause without the surrounding setup. Hierarchical chunking first identifies sections, then produces sub-chunks with overlap, and finally links sentence-level children. Those parent-child references make it easier to recover the broader section after a local match.

## Embedding and Indexing
Each chunk receives an embedding vector. The vector store keeps the chunk text, the section title, and the path from document root to the leaf node. Query-time retrieval runs cosine similarity and can optionally fuse lexical overlap. The system also computes redundancy scores so that near-duplicate chunks do not crowd out diverse evidence.

## Failure Modes
Retrieval can fail when relevant evidence is spread across neighboring chunks, when section headings contain critical terminology, or when chunk boundaries cut across cause-and-effect statements. Hierarchical retrieval mitigates these failures by preserving section context and enabling expansion from a matched leaf chunk to its parent section.

# Evaluation Notes
Coverage improves when top-k results include chunks from different sections that answer distinct parts of the query. Diversity is useful when a query contains multiple concepts such as indexing, overlap, and reranking. Debugging tools should surface missed relevant chunks, false positives, and rank shifts caused by overlap size.`,
  },
  story: {
    label: "Narrative Story",
    query: "Which scene explains why Mira leaves the observatory and what evidence supports the decision?",
    text: `# The Observatory
Mira worked alone through the winter, recording the tiny tremors that passed through the mountain observatory just before dawn. Most nights were silent, but every seventh morning the instruments scribbled a pattern that looked almost like handwriting.

## Strange Signals
At first she thought the pattern was a calibration error. Then she compared the logs with the notebooks her mentor had hidden in the archive room. The same rhythm appeared there, next to a warning about tunnels beneath the peak and a note that the mountain answered only when the lower valley was empty.

## The Visit
By evening a government survey team arrived with sealed cases and rehearsed smiles. They asked for the notebooks, dismissed her questions, and insisted that the tremors were weather artifacts. Mira noticed fresh ash on their boots and realized they had already been below the observatory.

## The Decision
She left that night not because she was afraid of the storm, but because the survey team had lied about the tunnels and because the newest signal matched the archive warning exactly. She took the notebooks, marked the tunnel entrance on a paper map, and headed toward the valley before sunrise.

## Aftermath
When the storm finally broke, the observatory lights vanished behind sheets of ice. In the valley she met a retired engineer who confirmed that emergency passages once connected the research tower to a buried listening chamber.`,
  },
  research: {
    label: "Research Abstract Pack",
    query: "What evidence suggests overlap and structure-aware chunking improve retrieval coverage?",
    text: `# Abstract
Recent retrieval-augmented generation systems depend on chunking to convert long documents into retrievable units. However, chunk quality is sensitive to document structure, overlap size, and semantic coherence.

## Background
Prior studies show that fixed-size segmentation is simple to implement but often ignores discourse boundaries. When a paragraph contains a claim, supporting evidence, and a conclusion, a hard boundary can scatter those pieces across unrelated chunks.

## Method
We compare fixed-size chunking, sliding windows, semantic grouping, and a hierarchical method that first separates sections before creating overlapping sub-chunks. Sentence-level nodes are preserved for traceability and downstream explanation.

## Results
Hierarchical chunking increases retrieval coverage for multi-part queries because parent sections preserve context while child chunks retain specificity. Sliding windows reduce boundary loss but can increase redundancy. Semantic grouping improves coherence when sentence embeddings are stable, although it can underperform on domain-specific terminology when similarity estimates are noisy.

## Discussion
Explainable retrieval interfaces help practitioners diagnose false positives, identify missed evidence, and tune chunk overlap based on observed rank shifts. We therefore recommend dashboards that expose chunk depth, parent sections, and similarity traces instead of treating retrieval as a black box.`,
  },
};

const STOPWORDS = new Set(
  "a an and are as at be by for from has have how in is it its of on or that the their there these this to was were what when which why with into while not".split(
    " "
  )
);

const EMBEDDING_MODELS = {
  simulated_openai: "OpenAI-style hashed embedding",
  sentence_transformer: "Sentence-transformer-style local semantic embedding",
};

const STRATEGIES = {
  hierarchical: "Hierarchical",
  fixed: "Fixed-size",
  sliding: "Sliding window",
  semantic: "Semantic",
};

const COMPARISON_PRESETS = {
  naive_vs_hierarchical: ["fixed", "hierarchical"],
  sliding_vs_semantic: ["sliding", "semantic"],
  fixed_vs_sliding: ["fixed", "sliding"],
};

function normalizeText(text) {
  return (text || "").replace(/\r/g, "").trim();
}

function splitParagraphs(text) {
  return normalizeText(text)
    .split(/\n\s*\n/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function sentenceSplit(text) {
  return (text.match(/[^.!?]+[.!?]+|[^.!?]+$/g) || [])
    .map((item) => item.trim())
    .filter(Boolean);
}

function wordTokenize(text) {
  return normalizeText(text)
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, " ")
    .split(/\s+/)
    .filter(Boolean);
}

function keywordTerms(text) {
  return wordTokenize(text).filter((token) => !STOPWORDS.has(token));
}

function uniqueTerms(text) {
  return [...new Set(keywordTerms(text))];
}

function chunkWords(words, size, overlap) {
  const chunks = [];
  const safeSize = Math.max(8, Number(size) || 60);
  const safeOverlap = Math.min(Math.max(0, Number(overlap) || 0), safeSize - 1);
  const step = Math.max(1, safeSize - safeOverlap);
  for (let i = 0; i < words.length; i += step) {
    const slice = words.slice(i, i + safeSize);
    if (!slice.length) {
      continue;
    }
    chunks.push({
      text: slice.join(" "),
      startWord: i,
      endWord: i + slice.length,
    });
    if (i + safeSize >= words.length) {
      break;
    }
  }
  return chunks;
}

function hashToken(token, dim) {
  let hash = 2166136261;
  for (let i = 0; i < token.length; i += 1) {
    hash ^= token.charCodeAt(i);
    hash +=
      (hash << 1) + (hash << 4) + (hash << 7) + (hash << 8) + (hash << 24);
  }
  return Math.abs(hash >>> 0) % dim;
}

function createEmbedding(text, modelName = "simulated_openai") {
  const dim = modelName === "sentence_transformer" ? 72 : 96;
  const vector = Array(dim).fill(0);
  const tokens = keywordTerms(text);
  tokens.forEach((token, index) => {
    const primary = hashToken(token, dim);
    const secondary = (primary * 7 + index * 13) % dim;
    vector[primary] += 1;
    vector[secondary] += modelName === "sentence_transformer" ? 0.65 : 0.35;
  });
  const magnitude = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0)) || 1;
  return vector.map((value) => value / magnitude);
}

function cosineSimilarity(a, b) {
  const len = Math.min(a.length, b.length);
  let total = 0;
  for (let i = 0; i < len; i += 1) {
    total += a[i] * b[i];
  }
  return total;
}

function lexicalOverlapScore(query, text) {
  const queryTerms = uniqueTerms(query);
  const chunkTerms = new Set(uniqueTerms(text));
  if (!queryTerms.length) {
    return 0;
  }
  const hits = queryTerms.filter((term) => chunkTerms.has(term));
  return hits.length / queryTerms.length;
}

function coverageTerms(query, chunks) {
  const queryTerms = uniqueTerms(query);
  const covered = new Set();
  chunks.forEach((chunk) => {
    uniqueTerms(chunk.text).forEach((term) => {
      if (queryTerms.includes(term)) {
        covered.add(term);
      }
    });
  });
  return {
    coveredTerms: [...covered],
    totalTerms: queryTerms.length,
    score: queryTerms.length ? covered.size / queryTerms.length : 0,
  };
}

function jaccard(textA, textB) {
  const a = new Set(uniqueTerms(textA));
  const b = new Set(uniqueTerms(textB));
  const intersection = [...a].filter((token) => b.has(token)).length;
  const union = new Set([...a, ...b]).size || 1;
  return intersection / union;
}

function titleFromHeading(paragraph, index) {
  const heading = paragraph.match(/^#{1,6}\s+(.+)$/m);
  if (heading) {
    return heading[1].trim();
  }
  const firstSentence = sentenceSplit(paragraph)[0] || `Section ${index + 1}`;
  return firstSentence.slice(0, 60);
}

function stripHeading(paragraph) {
  return paragraph.replace(/^#{1,6}\s+.+$/m, "").trim() || paragraph.trim();
}

function buildBaseNode(partial) {
  return {
    id: partial.id,
    parentId: partial.parentId || null,
    type: partial.type,
    label: partial.label,
    text: partial.text || "",
    depth: partial.depth || 0,
    startWord: partial.startWord || 0,
    endWord: partial.endWord || 0,
    metadata: partial.metadata || {},
    children: partial.children || [],
  };
}

function ChunkingAgent(documentText, config) {
  const normalized = normalizeText(documentText);
  const docWords = wordTokenize(normalized);
  const root = buildBaseNode({
    id: "doc-root",
    type: "document",
    label: "Document",
    text: normalized,
    depth: 0,
    startWord: 0,
    endWord: docWords.length,
  });

  if (!normalized) {
    return { root, leafChunks: [], allNodes: [root], sections: [] };
  }

  const strategy = config.strategy;
  const paragraphs = splitParagraphs(normalized);
  const sections = [];
  const allNodes = [root];
  const leafChunks = [];

  const addLeaf = (leaf) => {
    leafChunks.push(leaf);
    allNodes.push(leaf);
  };

  const createSentenceChildren = (parentNode, sectionLabel) => {
    if (!config.enableSentenceSplit || config.depth < 3) {
      return [];
    }
    return sentenceSplit(parentNode.text).map((sentence, index) =>
      buildBaseNode({
        id: `${parentNode.id}-sent-${index}`,
        parentId: parentNode.id,
        type: "sentence",
        label: `Sentence ${index + 1}`,
        text: sentence,
        depth: parentNode.depth + 1,
        metadata: { sectionLabel },
      })
    );
  };

  if (strategy === "hierarchical") {
    paragraphs.forEach((paragraph, sectionIndex) => {
      const sectionTitle = titleFromHeading(paragraph, sectionIndex);
      const sectionText = stripHeading(paragraph);
      const sectionWords = wordTokenize(sectionText);
      const sectionNode = buildBaseNode({
        id: `section-${sectionIndex}`,
        parentId: root.id,
        type: "section",
        label: sectionTitle,
        text: sectionText,
        depth: 1,
        metadata: { sectionIndex },
      });

      const subChunks =
        config.depth >= 2
          ? chunkWords(sectionWords, config.chunkSize, config.overlap).map((chunk, chunkIndex) =>
              buildBaseNode({
                id: `section-${sectionIndex}-chunk-${chunkIndex}`,
                parentId: sectionNode.id,
                type: "chunk",
                label: `${sectionTitle} · Chunk ${chunkIndex + 1}`,
                text: chunk.text,
                depth: 2,
                startWord: chunk.startWord,
                endWord: chunk.endWord,
                metadata: {
                  sectionLabel: sectionTitle,
                  strategy,
                },
              })
            )
          : [];

      sectionNode.children = subChunks.map((node) => node.id);
      sections.push(sectionNode);
      allNodes.push(sectionNode);
      if (!subChunks.length) {
        addLeaf(sectionNode);
      } else {
        subChunks.forEach((node) => {
          const sentenceNodes = createSentenceChildren(node, sectionTitle);
          node.children = sentenceNodes.map((entry) => entry.id);
          addLeaf(node);
          allNodes.push(...sentenceNodes);
        });
      }
    });

    root.children = sections.map((section) => section.id);
    return { root, leafChunks, allNodes, sections };
  }

  if (strategy === "fixed" || strategy === "sliding") {
    const words = docWords;
    const overlap = strategy === "sliding" ? Math.max(config.overlap, Math.floor(config.chunkSize / 2)) : config.overlap;
    const chunks = chunkWords(words, config.chunkSize, overlap);
    chunks.forEach((chunk, index) => {
      const node = buildBaseNode({
        id: `${strategy}-chunk-${index}`,
        parentId: root.id,
        type: "chunk",
        label: `${STRATEGIES[strategy]} ${index + 1}`,
        text: chunk.text,
        depth: 1,
        startWord: chunk.startWord,
        endWord: chunk.endWord,
        metadata: { strategy },
      });
      const sentenceNodes = config.enableSentenceSplit && config.depth > 1 ? createSentenceChildren(node, "Global document") : [];
      node.children = sentenceNodes.map((entry) => entry.id);
      addLeaf(node);
      allNodes.push(...sentenceNodes);
    });
    root.children = leafChunks.map((chunk) => chunk.id);
    return { root, leafChunks, allNodes, sections: [] };
  }

  const sentences = sentenceSplit(normalized);
  let current = [];
  let semanticGroups = [];
  sentences.forEach((sentence, index) => {
    if (!current.length) {
      current.push(sentence);
      return;
    }
    const prevText = current[current.length - 1];
    const similarity = cosineSimilarity(
      createEmbedding(prevText, config.embeddingModel),
      createEmbedding(sentence, config.embeddingModel)
    );
    if (similarity > 0.4 || current.join(" ").split(/\s+/).length < config.chunkSize * 0.75) {
      current.push(sentence);
    } else {
      semanticGroups.push(current.join(" "));
      current = [sentence];
    }
    if (index === sentences.length - 1 && current.length) {
      semanticGroups.push(current.join(" "));
    }
  });
  if (!semanticGroups.length && current.length) {
    semanticGroups = [current.join(" ")];
  }
  semanticGroups.forEach((group, index) => {
    const node = buildBaseNode({
      id: `semantic-chunk-${index}`,
      parentId: root.id,
      type: "chunk",
      label: `Semantic Cluster ${index + 1}`,
      text: group,
      depth: 1,
      metadata: { strategy },
    });
    const sentenceNodes = createSentenceChildren(node, "Semantic cluster");
    node.children = sentenceNodes.map((entry) => entry.id);
    addLeaf(node);
    allNodes.push(...sentenceNodes);
  });
  root.children = leafChunks.map((chunk) => chunk.id);
  return { root, leafChunks, allNodes, sections: [] };
}

function EmbeddingAgent(chunks, config) {
  return chunks.map((chunk) => ({
    ...chunk,
    embedding: createEmbedding(chunk.text, config.embeddingModel),
    projected: projectEmbedding(createEmbedding(chunk.text, config.embeddingModel)),
  }));
}

function projectEmbedding(vector) {
  const x = vector.filter((_, index) => index % 3 === 0).reduce((sum, value) => sum + value, 0);
  const y = vector.filter((_, index) => index % 3 === 1).reduce((sum, value) => sum + value, 0);
  return { x, y };
}

function RetrievalAgent(query, embeddedChunks, config) {
  const queryEmbedding = createEmbedding(query, config.embeddingModel);
  const queryTerms = new Set(uniqueTerms(query));
  const scored = embeddedChunks.map((chunk) => {
    const semanticScore = cosineSimilarity(queryEmbedding, chunk.embedding);
    const lexicalScore = lexicalOverlapScore(query, chunk.text);
    const hybridBoost = config.hybridRetrieval ? lexicalScore * 0.35 : 0;
    const rerankBoost = config.rerank ? (chunk.depth === 2 ? 0.05 : 0.01) : 0;
    const totalScore = semanticScore * 0.7 + lexicalScore * 0.3 + hybridBoost + rerankBoost;
    const matchedKeywords = [...queryTerms].filter((term) => uniqueTerms(chunk.text).includes(term));
    return {
      ...chunk,
      semanticScore,
      lexicalScore,
      totalScore,
      matchedKeywords,
    };
  });

  const ranked = scored.sort((a, b) => b.totalScore - a.totalScore);
  const selected = ranked.slice(0, config.topK).map((chunk, index) => ({
    ...chunk,
    rank: index + 1,
    redundancy: 0,
  }));

  selected.forEach((chunk, index) => {
    const neighbors = selected.filter((_, neighborIndex) => neighborIndex !== index);
    const redundancy =
      neighbors.reduce((sum, item) => sum + jaccard(chunk.text, item.text), 0) / (neighbors.length || 1);
    chunk.redundancy = redundancy;
  });

  return {
    queryEmbedding,
    ranked,
    selected,
  };
}

function ExplanationAgent(query, retrieval, allNodes) {
  const nodeMap = Object.fromEntries(allNodes.map((node) => [node.id, node]));
  const selectedIds = new Set(retrieval.selected.map((item) => item.id));
  const coverage = coverageTerms(query, retrieval.selected);
  const missedRelevant = retrieval.ranked
    .filter((item) => item.lexicalScore >= 0.34 && !selectedIds.has(item.id))
    .slice(0, 3)
    .map((item) => item.id);

  const falsePositives = retrieval.selected
    .filter((item) => item.lexicalScore < 0.15 && item.semanticScore < 0.4)
    .map((item) => item.id);

  const annotated = retrieval.selected.map((item) => {
    const parent = item.parentId ? nodeMap[item.parentId] : null;
    const competitors = retrieval.ranked.filter((candidate) => candidate.id !== item.id);
    const nextBest = competitors[0];
    return {
      ...item,
      parentLabel: parent ? parent.label : "Document root",
      whySelected:
        item.totalScore >= (nextBest?.totalScore || 0)
          ? `Outscored nearby candidates by ${(item.totalScore - (nextBest?.totalScore || 0)).toFixed(3)} with ${item.matchedKeywords.length} keyword hits.`
          : `Selected for local relevance and section context despite a small margin.`,
    };
  });

  return {
    results: annotated,
    coverage,
    missedRelevant,
    falsePositives,
  };
}

function buildPipeline(documentText, config, query) {
  const chunked = ChunkingAgent(documentText, config);
  const embedded = EmbeddingAgent(chunked.leafChunks, config);
  const retrieval = RetrievalAgent(query, embedded, config);
  const explanation = ExplanationAgent(query, retrieval, chunked.allNodes);
  return {
    ...chunked,
    embeddedChunks: embedded,
    retrieval,
    explanation,
  };
}

function buildComparison(documentText, config, query, comparisonStrategies) {
  return comparisonStrategies.map((strategy) => {
    const pipeline = buildPipeline(documentText, { ...config, strategy }, query);
    return {
      strategy,
      pipeline,
    };
  });
}

function useLocalStorageState(key, initialState) {
  const [value, setValue] = useState(() => {
    const stored = window.localStorage.getItem(key);
    if (!stored) {
      return initialState;
    }
    try {
      return JSON.parse(stored);
    } catch (error) {
      return initialState;
    }
  });

  useEffect(() => {
    window.localStorage.setItem(key, JSON.stringify(value));
  }, [key, value]);

  return [value, setValue];
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function metricCard(label, value, sublabel, tone = "sky") {
  const tones = {
    sky: "from-sky-400/20 to-cyan-300/10 border-sky-300/20",
    green: "from-emerald-400/20 to-lime-300/10 border-emerald-300/20",
    rose: "from-rose-400/20 to-orange-300/10 border-rose-300/20",
    amber: "from-amber-300/20 to-yellow-200/10 border-amber-200/20",
  };
  return (
    <div className={`rounded-2xl border bg-gradient-to-br p-4 ${tones[tone]}`}>
      <div className="text-xs uppercase tracking-[0.24em] text-slate-300">{label}</div>
      <div className="mt-3 text-3xl font-semibold text-white">{value}</div>
      <div className="mt-2 text-sm text-slate-300">{sublabel}</div>
    </div>
  );
}

function Slider({ label, value, min, max, step, onChange }) {
  return (
    <label className="block space-y-2">
      <div className="flex items-center justify-between text-sm text-slate-200">
        <span>{label}</span>
        <span className="rounded-full bg-slate-800 px-2 py-1 text-xs text-sky-200">{value}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="w-full accent-sky-400"
      />
    </label>
  );
}

function Panel({ title, subtitle, children, actions }) {
  return (
    <section className="glass-panel rounded-3xl border border-white/10 p-5 shadow-panel">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-white">{title}</h2>
          {subtitle ? <p className="mt-1 text-sm text-slate-300">{subtitle}</p> : null}
        </div>
        {actions}
      </div>
      {children}
    </section>
  );
}

function DocumentViewer({ documentText, pipeline, selectedChunkId, onSelectChunk }) {
  const selected = pipeline.explanation.results.find((item) => item.id === selectedChunkId) || pipeline.explanation.results[0];
  return (
    <Panel
      title="Document + Chunk Overlays"
      subtitle="Inspect boundaries, parent sections, and the currently highlighted retrieval path."
    >
      <div className="grid gap-4 xl:grid-cols-[1.55fr_1fr]">
        <div className="soft-grid max-h-[36rem] overflow-auto rounded-2xl border border-white/10 bg-slate-900/40 p-4">
          <div className="mb-4 rounded-2xl border border-sky-300/20 bg-sky-400/10 p-3 text-sm text-sky-100">
            <div className="font-semibold">Active highlight</div>
            <div className="mt-1">{selected ? selected.label : "No chunk selected"}</div>
          </div>
          {pipeline.sections.length ? (
            <div className="space-y-4">
              {pipeline.sections.map((section) => {
                const children = pipeline.embeddedChunks.filter((chunk) => chunk.parentId === section.id);
                return (
                  <div key={section.id} className="rounded-2xl border border-white/10 bg-slate-950/50 p-4">
                    <div className="mb-3 text-sm uppercase tracking-[0.22em] text-amber-200">{section.label}</div>
                    <div className="space-y-3">
                      {children.map((chunk) => {
                        const result = pipeline.explanation.results.find((item) => item.id === chunk.id);
                        const active = selectedChunkId === chunk.id;
                        return (
                          <button
                            key={chunk.id}
                            onClick={() => onSelectChunk(chunk.id)}
                            className={`w-full rounded-2xl border p-3 text-left transition ${
                              active
                                ? "border-sky-300 bg-sky-300/10"
                                : "border-white/10 bg-slate-900/80 hover:border-sky-300/40"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-3 text-xs uppercase tracking-[0.18em] text-slate-400">
                              <span>{chunk.label}</span>
                              <span>{result ? `Rank #${result.rank}` : "Not retrieved"}</span>
                            </div>
                            <p className="mt-2 max-h-24 overflow-hidden text-sm text-slate-200">{chunk.text}</p>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="space-y-3">
              {pipeline.embeddedChunks.map((chunk) => {
                const result = pipeline.explanation.results.find((item) => item.id === chunk.id);
                const active = selectedChunkId === chunk.id;
                return (
                  <button
                    key={chunk.id}
                    onClick={() => onSelectChunk(chunk.id)}
                    className={`w-full rounded-2xl border p-4 text-left transition ${
                      active ? "border-sky-300 bg-sky-300/10" : "border-white/10 bg-slate-900/50 hover:border-sky-300/40"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-3 text-xs uppercase tracking-[0.18em] text-slate-400">
                      <span>{chunk.label}</span>
                      <span>{result ? `Rank #${result.rank}` : "Candidate only"}</span>
                    </div>
                    <p className="mt-2 max-h-24 overflow-hidden text-sm text-slate-200">{chunk.text}</p>
                  </button>
                );
              })}
            </div>
          )}
        </div>
        <div className="space-y-4">
          <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-4">
            <div className="text-xs uppercase tracking-[0.22em] text-slate-400">Full source text</div>
            <pre className="mt-3 max-h-[17rem] overflow-auto whitespace-pre-wrap text-sm leading-6 text-slate-200">
              {documentText}
            </pre>
          </div>
          <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-4">
            <div className="text-xs uppercase tracking-[0.22em] text-slate-400">Chunk stats</div>
            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              {metricCard("Leaf chunks", pipeline.embeddedChunks.length, "Searchable units", "sky")}
              {metricCard(
                "Hierarchy depth",
                Math.max(...pipeline.allNodes.map((node) => node.depth)),
                "Document to sentence path",
                "amber"
              )}
            </div>
          </div>
        </div>
      </div>
    </Panel>
  );
}

function TraceView({ query, pipeline }) {
  const result = pipeline.explanation.results[0];
  return (
    <Panel
      title="Query → Retrieval Trace"
      subtitle="A step-by-step explanation of how the selected evidence surfaced."
    >
      <div className="grid gap-4 lg:grid-cols-5">
        {[
          { title: "1. Query", content: query },
          {
            title: "2. Query embedding",
            content: pipeline.retrieval.queryEmbedding.slice(0, 8).map((value) => value.toFixed(2)).join(" · "),
          },
          {
            title: "3. Similarity search",
            content: `${pipeline.embeddedChunks.length} chunks scored with cosine similarity${pipeline.retrieval.selected.some((item) => item.lexicalScore) ? " + lexical overlap" : ""}.`,
          },
          {
            title: "4. Top-k selection",
            content: pipeline.explanation.results.map((item) => `#${item.rank} ${item.label}`).join("\n"),
          },
          {
            title: "5. Context expansion",
            content: result ? `Top chunk belongs to ${result.parentLabel}.` : "No chunk available.",
          },
        ].map((step, index) => (
          <div
            key={step.title}
            className={`rounded-2xl border p-4 ${index === 4 ? "border-emerald-300/30 bg-emerald-400/10" : "border-white/10 bg-slate-900/60"}`}
          >
            <div className="text-xs uppercase tracking-[0.2em] text-slate-400">{step.title}</div>
            <pre className="mt-3 whitespace-pre-wrap text-sm leading-6 text-slate-100">{step.content}</pre>
          </div>
        ))}
      </div>
    </Panel>
  );
}

function RetrievalResults({ pipeline, selectedChunkId, onSelectChunk }) {
  return (
    <Panel
      title="Retrieval Results"
      subtitle="Each chunk includes score evidence, hierarchy context, and failure-analysis signals."
    >
      <div className="space-y-4">
        {pipeline.explanation.results.map((result) => {
          const active = selectedChunkId === result.id;
          return (
            <button
              key={result.id}
              onClick={() => onSelectChunk(result.id)}
              className={`w-full rounded-2xl border p-4 text-left transition ${
                active ? "border-sky-300 bg-sky-300/10" : "border-white/10 bg-slate-900/50 hover:border-sky-300/40"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-sm font-semibold text-white">
                    #{result.rank} {result.label}
                  </div>
                  <div className="mt-1 text-xs uppercase tracking-[0.2em] text-slate-400">
                    {result.parentLabel} · Depth {result.depth}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xl font-semibold text-emerald-200">{result.totalScore.toFixed(3)}</div>
                  <div className="text-xs uppercase tracking-[0.2em] text-slate-400">Overall score</div>
                </div>
              </div>
              <p className="mt-3 text-sm leading-6 text-slate-200">{result.text}</p>
              <div className="mt-4 grid gap-3 md:grid-cols-3">
                <div className="rounded-xl bg-slate-950/60 p-3">
                  <div className="text-xs uppercase tracking-[0.2em] text-slate-500">Semantic</div>
                  <div className="mt-2 text-lg text-sky-200">{result.semanticScore.toFixed(3)}</div>
                </div>
                <div className="rounded-xl bg-slate-950/60 p-3">
                  <div className="text-xs uppercase tracking-[0.2em] text-slate-500">Keyword overlap</div>
                  <div className="mt-2 text-lg text-amber-200">{result.lexicalScore.toFixed(3)}</div>
                </div>
                <div className="rounded-xl bg-slate-950/60 p-3">
                  <div className="text-xs uppercase tracking-[0.2em] text-slate-500">Redundancy</div>
                  <div className="mt-2 text-lg text-rose-200">{result.redundancy.toFixed(3)}</div>
                </div>
              </div>
              <div className="mt-4 text-sm text-slate-300">
                <span className="font-medium text-white">Why selected:</span> {result.whySelected}
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                {result.matchedKeywords.length ? (
                  result.matchedKeywords.map((term) => (
                    <span key={term} className="rounded-full bg-sky-400/10 px-3 py-1 text-xs text-sky-100">
                      {term}
                    </span>
                  ))
                ) : (
                  <span className="rounded-full bg-slate-800 px-3 py-1 text-xs text-slate-300">No direct keyword matches</span>
                )}
              </div>
            </button>
          );
        })}
      </div>
    </Panel>
  );
}

function TreeView({ pipeline, selectedChunkId, onSelectChunk }) {
  const resultIds = new Set(pipeline.explanation.results.map((item) => item.id));
  return (
    <Panel title="Hierarchy Tree" subtitle="Document → sections → chunks → sentences with retrieved nodes highlighted.">
      <div className="space-y-3">
        <div className="rounded-2xl border border-slate-400/20 bg-slate-900/60 p-4">
          <div className="text-sm font-semibold text-white">{pipeline.root.label}</div>
          <div className="mt-1 text-xs uppercase tracking-[0.22em] text-slate-400">Depth 0</div>
        </div>
        {pipeline.sections.length ? (
          pipeline.sections.map((section) => {
            const children = pipeline.embeddedChunks.filter((chunk) => chunk.parentId === section.id);
            return (
              <div key={section.id} className="ml-4 rounded-2xl border border-amber-200/20 bg-amber-200/5 p-4">
                <div className="text-sm font-semibold text-amber-100">{section.label}</div>
                <div className="mt-3 space-y-3">
                  {children.map((chunk) => (
                    <button
                      key={chunk.id}
                      onClick={() => onSelectChunk(chunk.id)}
                      className={`ml-4 block w-full rounded-xl border p-3 text-left ${
                        selectedChunkId === chunk.id
                          ? "border-sky-300 bg-sky-300/10"
                          : resultIds.has(chunk.id)
                          ? "border-emerald-300/30 bg-emerald-400/10"
                          : "border-white/10 bg-slate-950/50"
                      }`}
                    >
                      <div className="text-sm text-white">{chunk.label}</div>
                      <div className="mt-1 text-xs text-slate-400">{chunk.text.slice(0, 160)}...</div>
                    </button>
                  ))}
                </div>
              </div>
            );
          })
        ) : (
          pipeline.embeddedChunks.map((chunk) => (
            <button
              key={chunk.id}
              onClick={() => onSelectChunk(chunk.id)}
              className={`ml-4 block w-full rounded-xl border p-3 text-left ${
                selectedChunkId === chunk.id
                  ? "border-sky-300 bg-sky-300/10"
                  : resultIds.has(chunk.id)
                  ? "border-emerald-300/30 bg-emerald-400/10"
                  : "border-white/10 bg-slate-950/50"
              }`}
            >
              <div className="text-sm text-white">{chunk.label}</div>
              <div className="mt-1 text-xs text-slate-400">{chunk.text.slice(0, 160)}...</div>
            </button>
          ))
        )}
      </div>
    </Panel>
  );
}

function GraphView({ pipeline, selectedChunkId, onSelectChunk }) {
  const width = 820;
  const height = 420;
  const center = { x: width / 2, y: height / 2 };
  const results = pipeline.explanation.results;
  const nodes = [
    { id: "query", label: "Query", x: center.x, y: 50, color: "#38bdf8", score: 1 },
    ...results.map((result, index) => {
      const angle = (Math.PI * 2 * index) / Math.max(results.length, 1);
      const radius = 120 + index * 18;
      return {
        id: result.id,
        label: result.label,
        x: center.x + Math.cos(angle) * radius,
        y: center.y + Math.sin(angle) * (radius * 0.68) + 40,
        color: result.id === selectedChunkId ? "#7dd3fc" : "#34d399",
        score: result.totalScore,
      };
    }),
  ];

  return (
    <Panel title="Graph View" subtitle="Similarity edges connect the query to retrieved chunks, while labels retain hierarchy context.">
      <div className="overflow-auto rounded-2xl border border-white/10 bg-slate-950/60 p-4">
        <svg viewBox={`0 0 ${width} ${height}`} className="h-[26rem] w-full">
          <defs>
            <linearGradient id="edgeStroke" x1="0%" x2="100%">
              <stop offset="0%" stopColor="#38bdf8" />
              <stop offset="100%" stopColor="#34d399" />
            </linearGradient>
          </defs>
          {nodes
            .filter((node) => node.id !== "query")
            .map((node) => {
              const result = results.find((item) => item.id === node.id);
              return (
                <g key={`edge-${node.id}`}>
                  <line
                    x1={center.x}
                    y1={50}
                    x2={node.x}
                    y2={node.y}
                    stroke="url(#edgeStroke)"
                    strokeWidth={2 + result.totalScore * 5}
                    opacity={0.7}
                  />
                  <text x={(center.x + node.x) / 2} y={(50 + node.y) / 2 - 6} fill="#cbd5e1" fontSize="11">
                    {result.totalScore.toFixed(2)}
                  </text>
                </g>
              );
            })}
          {nodes.map((node) => (
            <g key={node.id} onClick={() => node.id !== "query" && onSelectChunk(node.id)} className="cursor-pointer">
              <circle
                cx={node.x}
                cy={node.y}
                r={node.id === "query" ? 24 : 16 + clamp(node.score * 14, 0, 12)}
                fill={node.color}
                opacity={0.9}
              />
              <text x={node.x} y={node.y + 4} textAnchor="middle" fill="#020617" fontSize="11" fontWeight="700">
                {node.id === "query" ? "Q" : node.label.split(" ").slice(-1)[0]}
              </text>
              <foreignObject x={node.x - 80} y={node.y + 26} width="160" height="70">
                <div className="rounded-xl bg-slate-950/80 px-3 py-2 text-center text-xs text-slate-200">
                  {node.label}
                </div>
              </foreignObject>
            </g>
          ))}
        </svg>
      </div>
    </Panel>
  );
}

function EmbeddingSpace({ pipeline, selectedChunkId, onSelectChunk }) {
  const width = 820;
  const height = 320;
  const points = pipeline.embeddedChunks.map((chunk) => ({
    ...chunk,
    x: 80 + (chunk.projected.x + 1) * 320,
    y: 40 + (chunk.projected.y + 1) * 110,
    retrieved: pipeline.explanation.results.some((item) => item.id === chunk.id),
  }));
  return (
    <Panel title="Embedding Space Projection" subtitle="A lightweight 2D projection that shows clusters and highlighted retrieval hits.">
      <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-4">
        <svg viewBox={`0 0 ${width} ${height}`} className="h-80 w-full">
          <rect x="0" y="0" width={width} height={height} fill="rgba(15,23,42,0.2)" rx="24" />
          {points.map((point) => (
            <g key={point.id} onClick={() => onSelectChunk(point.id)} className="cursor-pointer">
              <circle
                cx={point.x}
                cy={point.y}
                r={selectedChunkId === point.id ? 12 : point.retrieved ? 9 : 6}
                fill={selectedChunkId === point.id ? "#7dd3fc" : point.retrieved ? "#34d399" : "#64748b"}
              />
              <text x={point.x + 10} y={point.y - 10} fill="#e2e8f0" fontSize="11">
                {point.label}
              </text>
            </g>
          ))}
        </svg>
      </div>
    </Panel>
  );
}

function ContextReconstruction({ pipeline }) {
  const ordered = [...pipeline.explanation.results].sort((a, b) => (a.startWord || 0) - (b.startWord || 0));
  const merged = ordered
    .map((item) => item.text)
    .filter((text, index, arr) => !arr.slice(0, index).some((prev) => jaccard(prev, text) > 0.72));
  return (
    <Panel title="Context Reconstruction" subtitle="How the selected evidence is merged into the final context window.">
      <div className="grid gap-4 lg:grid-cols-[1fr_1.2fr]">
        <div className="space-y-3">
          {ordered.map((item) => (
            <div key={item.id} className="rounded-2xl border border-white/10 bg-slate-900/60 p-4">
              <div className="flex items-center justify-between gap-3">
                <div className="text-sm font-semibold text-white">{item.label}</div>
                <div className="rounded-full bg-slate-800 px-3 py-1 text-xs text-slate-300">rank {item.rank}</div>
              </div>
              <div className="mt-2 text-xs uppercase tracking-[0.18em] text-slate-400">{item.parentLabel}</div>
              <div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-800">
                <div className="score-bar h-full rounded-full" style={{ width: `${clamp(item.totalScore * 100, 12, 100)}%` }} />
              </div>
              <div className="mt-2 text-xs text-slate-400">Redundancy {item.redundancy.toFixed(3)}</div>
            </div>
          ))}
        </div>
        <div className="rounded-2xl border border-emerald-300/20 bg-emerald-400/10 p-4">
          <div className="text-xs uppercase tracking-[0.22em] text-emerald-100">Reconstructed context</div>
          <pre className="mt-4 whitespace-pre-wrap text-sm leading-6 text-emerald-50">{merged.join("\n\n---\n\n")}</pre>
        </div>
      </div>
    </Panel>
  );
}

function MetricsDashboard({ pipeline, query }) {
  const avgSimilarity =
    pipeline.explanation.results.reduce((sum, item) => sum + item.semanticScore, 0) /
    (pipeline.explanation.results.length || 1);
  const redundancy =
    pipeline.explanation.results.reduce((sum, item) => sum + item.redundancy, 0) /
    (pipeline.explanation.results.length || 1);
  const diversityParents = new Set(pipeline.explanation.results.map((item) => item.parentLabel)).size;
  const chunkDepths = pipeline.embeddedChunks.reduce((acc, chunk) => {
    acc[chunk.depth] = (acc[chunk.depth] || 0) + 1;
    return acc;
  }, {});

  return (
    <Panel title="Metrics Dashboard" subtitle="Quick analytics for retrieval quality, redundancy, and hierarchy coverage.">
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-5">
        {metricCard("Average similarity", avgSimilarity.toFixed(3), "Mean semantic score", "sky")}
        {metricCard("Coverage score", pipeline.explanation.coverage.score.toFixed(3), `${pipeline.explanation.coverage.coveredTerms.length} query terms covered`, "green")}
        {metricCard("Redundancy", redundancy.toFixed(3), "Lower is better", "rose")}
        {metricCard("Parent diversity", diversityParents, "Distinct parent sections", "amber")}
        {metricCard("False positives", pipeline.explanation.falsePositives.length, "Weakly justified selections", "rose")}
      </div>
      <div className="mt-5 grid gap-4 lg:grid-cols-2">
        <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-4">
          <div className="text-xs uppercase tracking-[0.2em] text-slate-400">Chunk depth distribution</div>
          <div className="mt-4 space-y-3">
            {Object.entries(chunkDepths).map(([depth, count]) => (
              <div key={depth}>
                <div className="mb-1 flex items-center justify-between text-sm text-slate-200">
                  <span>Depth {depth}</span>
                  <span>{count}</span>
                </div>
                <div className="h-2 rounded-full bg-slate-800">
                  <div className="score-bar h-full rounded-full" style={{ width: `${(count / pipeline.embeddedChunks.length) * 100}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>
        <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-4">
          <div className="text-xs uppercase tracking-[0.2em] text-slate-400">Failure analysis</div>
          <div className="mt-4 space-y-4 text-sm text-slate-200">
            <div>
              <div className="font-semibold text-white">Missed relevant chunks</div>
              <div className="mt-1">
                {pipeline.explanation.missedRelevant.length
                  ? pipeline.explanation.missedRelevant.join(", ")
                  : "No strong missed chunks detected by lexical heuristic."}
              </div>
            </div>
            <div>
              <div className="font-semibold text-white">Potential false positives</div>
              <div className="mt-1">
                {pipeline.explanation.falsePositives.length
                  ? pipeline.explanation.falsePositives.join(", ")
                  : "Top-k results are reasonably aligned with the query."}
              </div>
            </div>
            <div>
              <div className="font-semibold text-white">Coverage details</div>
              <div className="mt-1">{pipeline.explanation.coverage.coveredTerms.join(", ") || "No query terms covered directly."}</div>
            </div>
            <div>
              <div className="font-semibold text-white">Query length</div>
              <div className="mt-1">{uniqueTerms(query).length} unique content terms.</div>
            </div>
          </div>
        </div>
      </div>
    </Panel>
  );
}

function ComparativeMode({ comparisonData }) {
  return (
    <Panel title="Comparative Mode" subtitle="Run the same query across competing strategies and compare quality side by side.">
      <div className="grid gap-4 lg:grid-cols-2">
        {comparisonData.map(({ strategy, pipeline }) => (
          <div key={strategy} className="rounded-2xl border border-white/10 bg-slate-900/60 p-4">
            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-sm font-semibold text-white">{STRATEGIES[strategy]}</div>
                <div className="mt-1 text-xs uppercase tracking-[0.2em] text-slate-400">
                  {pipeline.embeddedChunks.length} chunks · top {pipeline.explanation.results.length}
                </div>
              </div>
              <div className="rounded-full bg-slate-800 px-3 py-1 text-xs text-slate-300">
                Coverage {pipeline.explanation.coverage.score.toFixed(2)}
              </div>
            </div>
            <div className="mt-4 space-y-3">
              {pipeline.explanation.results.map((item) => (
                <div key={item.id} className="rounded-xl border border-white/10 bg-slate-950/50 p-3">
                  <div className="flex items-center justify-between gap-3 text-sm">
                    <span className="font-medium text-white">#{item.rank} {item.label}</span>
                    <span className="text-emerald-200">{item.totalScore.toFixed(3)}</span>
                  </div>
                  <div className="mt-2 text-xs uppercase tracking-[0.18em] text-slate-400">{item.parentLabel}</div>
                  <p className="mt-2 max-h-20 overflow-hidden text-sm text-slate-200">{item.text}</p>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </Panel>
  );
}

function Header({ onExport, onSave, onLoad }) {
  return (
    <header className="mb-8 rounded-[2rem] border border-white/10 bg-white/5 p-6 shadow-panel">
      <div className="flex flex-col gap-6 xl:flex-row xl:items-end xl:justify-between">
        <div className="max-w-3xl">
          <div className="inline-flex items-center rounded-full border border-sky-300/20 bg-sky-400/10 px-4 py-2 text-xs uppercase tracking-[0.3em] text-sky-100">
            Explainable RAG Debugging System
          </div>
          <h1 className="mt-4 text-4xl font-semibold leading-tight text-white sm:text-5xl">
            Explainable Hierarchical Chunking Simulator for Retrieval-Augmented Generation
          </h1>
          <p className="mt-4 max-w-2xl text-base leading-7 text-slate-300">
            Make retrieval transparent, interpretable, and tunable. Compare naive chunking with hierarchy-aware strategies, inspect why chunks were selected, and debug failure modes end to end.
          </p>
        </div>
        <div className="grid gap-3 sm:grid-cols-3">
          <button onClick={onSave} className="rounded-2xl bg-slate-100 px-4 py-3 text-sm font-medium text-slate-900 transition hover:bg-white">
            Save session
          </button>
          <button onClick={onLoad} className="rounded-2xl border border-white/10 bg-slate-900/60 px-4 py-3 text-sm font-medium text-slate-100 transition hover:border-sky-300/30">
            Load session
          </button>
          <button onClick={onExport} className="rounded-2xl border border-emerald-300/30 bg-emerald-400/10 px-4 py-3 text-sm font-medium text-emerald-50 transition hover:bg-emerald-400/20">
            Export JSON
          </button>
        </div>
      </div>
    </header>
  );
}

function App() {
  const initialDataset = SAMPLE_DATASETS.technical;
  const [documentText, setDocumentText] = useLocalStorageState("rag-sim-document", initialDataset.text);
  const [query, setQuery] = useLocalStorageState("rag-sim-query", initialDataset.query);
  const [selectedDataset, setSelectedDataset] = useState("technical");
  const [selectedChunkId, setSelectedChunkId] = useState(null);
  const [activeView, setActiveView] = useState("tree");
  const [comparisonPreset, setComparisonPreset] = useState("naive_vs_hierarchical");
  const fileInputRef = useRef(null);

  const [config, setConfig] = useLocalStorageState("rag-sim-config", {
    strategy: "hierarchical",
    chunkSize: 58,
    overlap: 14,
    topK: 4,
    depth: 3,
    enableSentenceSplit: true,
    embeddingModel: "simulated_openai",
    hybridRetrieval: true,
    rerank: true,
  });

  const pipeline = useMemo(() => buildPipeline(documentText, config, query), [documentText, config, query]);
  const comparisonData = useMemo(
    () => buildComparison(documentText, config, query, COMPARISON_PRESETS[comparisonPreset]),
    [documentText, config, query, comparisonPreset]
  );

  useEffect(() => {
    if (!selectedChunkId && pipeline.explanation.results[0]) {
      setSelectedChunkId(pipeline.explanation.results[0].id);
    }
    if (selectedChunkId && !pipeline.embeddedChunks.some((chunk) => chunk.id === selectedChunkId)) {
      setSelectedChunkId(pipeline.explanation.results[0]?.id || null);
    }
  }, [pipeline, selectedChunkId]);

  const loadDataset = (key) => {
    const dataset = SAMPLE_DATASETS[key];
    setSelectedDataset(key);
    setDocumentText(dataset.text);
    setQuery(dataset.query);
  };

  const onUploadFile = (event) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      setDocumentText(String(reader.result || ""));
    };
    reader.readAsText(file);
  };

  const exportJson = () => {
    const payload = {
      documentText,
      query,
      config,
      pipeline,
      comparisonPreset,
      exportedAt: new Date().toISOString(),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "explainable-rag-session.json";
    link.click();
    URL.revokeObjectURL(url);
  };

  const saveSession = () => {
    const snapshot = { documentText, query, config, comparisonPreset };
    window.localStorage.setItem("rag-sim-snapshot", JSON.stringify(snapshot));
    window.alert("Session saved locally.");
  };

  const loadSession = () => {
    const stored = window.localStorage.getItem("rag-sim-snapshot");
    if (!stored) {
      window.alert("No saved session found.");
      return;
    }
    const snapshot = JSON.parse(stored);
    setDocumentText(snapshot.documentText || "");
    setQuery(snapshot.query || "");
    setConfig(snapshot.config || config);
    setComparisonPreset(snapshot.comparisonPreset || "naive_vs_hierarchical");
  };

  return (
    <div className="min-h-screen px-4 py-8 sm:px-6 xl:px-10">
      <div className="mx-auto max-w-[1600px]">
        <Header onExport={exportJson} onSave={saveSession} onLoad={loadSession} />

        <div className="grid gap-6 xl:grid-cols-[0.95fr_1.35fr]">
          <div className="space-y-6">
            <Panel title="Input Layer" subtitle="Paste long documents, upload a text file, or load a curated sample.">
              <div className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-3">
                  {Object.entries(SAMPLE_DATASETS).map(([key, sample]) => (
                    <button
                      key={key}
                      onClick={() => loadDataset(key)}
                      className={`rounded-2xl border p-4 text-left transition ${
                        selectedDataset === key ? "border-sky-300 bg-sky-400/10" : "border-white/10 bg-slate-900/60 hover:border-sky-300/30"
                      }`}
                    >
                      <div className="text-sm font-semibold text-white">{sample.label}</div>
                      <div className="mt-2 text-xs text-slate-300">{sample.query}</div>
                    </button>
                  ))}
                </div>
                <div className="flex flex-wrap gap-3">
                  <button
                    onClick={() => fileInputRef.current?.click()}
                    className="rounded-2xl border border-white/10 bg-slate-900/60 px-4 py-3 text-sm text-white hover:border-sky-300/30"
                  >
                    Upload .txt
                  </button>
                  <input ref={fileInputRef} type="file" accept=".txt,text/plain" className="hidden" onChange={onUploadFile} />
                  <div className="rounded-2xl border border-amber-200/20 bg-amber-200/10 px-4 py-3 text-sm text-amber-50">
                    MVP file support: plain text only
                  </div>
                </div>
                <label className="block">
                  <div className="mb-2 text-sm font-medium text-slate-200">Document</div>
                  <textarea
                    value={documentText}
                    onChange={(event) => setDocumentText(event.target.value)}
                    className="min-h-[22rem] w-full rounded-3xl border border-white/10 bg-slate-950/70 p-4 text-sm leading-6 text-slate-100 outline-none transition focus:border-sky-300/50"
                  />
                </label>
                <label className="block">
                  <div className="mb-2 text-sm font-medium text-slate-200">Query</div>
                  <textarea
                    value={query}
                    onChange={(event) => setQuery(event.target.value)}
                    className="min-h-[7rem] w-full rounded-3xl border border-white/10 bg-slate-950/70 p-4 text-sm leading-6 text-slate-100 outline-none transition focus:border-sky-300/50"
                  />
                </label>
              </div>
            </Panel>

            <Panel title="Parameter Tuning Panel" subtitle="Adjust chunking and retrieval parameters in real time.">
              <div className="space-y-5">
                <div className="grid gap-4 md:grid-cols-2">
                  <label className="block space-y-2">
                    <div className="text-sm text-slate-200">Chunking strategy</div>
                    <select
                      value={config.strategy}
                      onChange={(event) => setConfig({ ...config, strategy: event.target.value })}
                      className="w-full rounded-2xl border border-white/10 bg-slate-950/70 px-4 py-3 text-sm text-white outline-none"
                    >
                      {Object.entries(STRATEGIES).map(([value, label]) => (
                        <option key={value} value={value}>
                          {label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="block space-y-2">
                    <div className="text-sm text-slate-200">Embedding model</div>
                    <select
                      value={config.embeddingModel}
                      onChange={(event) => setConfig({ ...config, embeddingModel: event.target.value })}
                      className="w-full rounded-2xl border border-white/10 bg-slate-950/70 px-4 py-3 text-sm text-white outline-none"
                    >
                      {Object.entries(EMBEDDING_MODELS).map(([value, label]) => (
                        <option key={value} value={value}>
                          {label}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <div className="grid gap-4 md:grid-cols-2">
                  <Slider label="Chunk size" value={config.chunkSize} min={24} max={120} step={2} onChange={(value) => setConfig({ ...config, chunkSize: value })} />
                  <Slider label="Overlap" value={config.overlap} min={0} max={40} step={1} onChange={(value) => setConfig({ ...config, overlap: value })} />
                  <Slider label="Top-k" value={config.topK} min={1} max={8} step={1} onChange={(value) => setConfig({ ...config, topK: value })} />
                  <Slider label="Hierarchy depth" value={config.depth} min={1} max={3} step={1} onChange={(value) => setConfig({ ...config, depth: value })} />
                </div>
                <div className="grid gap-3 sm:grid-cols-3">
                  <label className="flex items-center gap-3 rounded-2xl border border-white/10 bg-slate-900/60 p-3 text-sm text-slate-200">
                    <input
                      type="checkbox"
                      checked={config.enableSentenceSplit}
                      onChange={(event) => setConfig({ ...config, enableSentenceSplit: event.target.checked })}
                    />
                    Sentence splitting
                  </label>
                  <label className="flex items-center gap-3 rounded-2xl border border-white/10 bg-slate-900/60 p-3 text-sm text-slate-200">
                    <input
                      type="checkbox"
                      checked={config.hybridRetrieval}
                      onChange={(event) => setConfig({ ...config, hybridRetrieval: event.target.checked })}
                    />
                    Hybrid retrieval
                  </label>
                  <label className="flex items-center gap-3 rounded-2xl border border-white/10 bg-slate-900/60 p-3 text-sm text-slate-200">
                    <input
                      type="checkbox"
                      checked={config.rerank}
                      onChange={(event) => setConfig({ ...config, rerank: event.target.checked })}
                    />
                    Re-ranking simulation
                  </label>
                </div>
                <div className="rounded-2xl border border-emerald-300/20 bg-emerald-400/10 p-4 text-sm text-emerald-50">
                  Logical agents: Chunking Agent -> Embedding Agent -> Retrieval Agent -> Explanation Agent
                </div>
              </div>
            </Panel>
          </div>

          <div className="space-y-6">
            <MetricsDashboard pipeline={pipeline} query={query} />
            <TraceView query={query} pipeline={pipeline} />
            <DocumentViewer
              documentText={documentText}
              pipeline={pipeline}
              selectedChunkId={selectedChunkId}
              onSelectChunk={setSelectedChunkId}
            />
            <RetrievalResults pipeline={pipeline} selectedChunkId={selectedChunkId} onSelectChunk={setSelectedChunkId} />

            <Panel
              title="Visualization Layer"
              subtitle="Switch between hierarchy, graph, and embedding-space views."
              actions={
                <div className="flex gap-2">
                  {[
                    ["tree", "Tree"],
                    ["graph", "Graph"],
                    ["embedding", "Embedding"],
                  ].map(([value, label]) => (
                    <button
                      key={value}
                      onClick={() => setActiveView(value)}
                      className={`rounded-full px-4 py-2 text-sm ${
                        activeView === value ? "bg-sky-300 text-slate-950" : "bg-slate-900/70 text-slate-200"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              }
            >
              {activeView === "tree" ? (
                <TreeView pipeline={pipeline} selectedChunkId={selectedChunkId} onSelectChunk={setSelectedChunkId} />
              ) : activeView === "graph" ? (
                <GraphView pipeline={pipeline} selectedChunkId={selectedChunkId} onSelectChunk={setSelectedChunkId} />
              ) : (
                <EmbeddingSpace pipeline={pipeline} selectedChunkId={selectedChunkId} onSelectChunk={setSelectedChunkId} />
              )}
            </Panel>

            <ContextReconstruction pipeline={pipeline} />

            <Panel title="Comparative Mode Controls" subtitle="Compare how two strategies behave on the same document and query.">
              <div className="grid gap-4 md:grid-cols-[0.55fr_1fr]">
                <label className="block space-y-2">
                  <div className="text-sm text-slate-200">Comparison preset</div>
                  <select
                    value={comparisonPreset}
                    onChange={(event) => setComparisonPreset(event.target.value)}
                    className="w-full rounded-2xl border border-white/10 bg-slate-950/70 px-4 py-3 text-sm text-white outline-none"
                  >
                    <option value="naive_vs_hierarchical">Naive vs Hierarchical</option>
                    <option value="sliding_vs_semantic">Sliding vs Semantic</option>
                    <option value="fixed_vs_sliding">Fixed vs Sliding</option>
                  </select>
                </label>
                <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-4 text-sm text-slate-200">
                  Run the same query through both strategies to compare retrieval ranks, coverage, and evidence diversity. This is the key demo mode for showing why hierarchical chunking improves over naive segmentation.
                </div>
              </div>
            </Panel>
            <ComparativeMode comparisonData={comparisonData} />
          </div>
        </div>
      </div>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
