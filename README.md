# Explainable Hierarchical Chunking Simulator

An interactive, browser-based **Explainable RAG Debugging System** that makes chunking, embedding, retrieval, and ranking behavior transparent.

## What it includes

- Multiple chunking strategies:
  - Hierarchical
  - Fixed-size
  - Sliding window
  - Semantic grouping
- Agent-style pipeline:
  - Chunking Agent
  - Embedding Agent
  - Retrieval Agent
  - Explanation Agent
- Interactive views:
  - Document + chunk overlays
  - Retrieval trace
  - Hierarchy tree
  - Similarity graph
  - Embedding-space projection
  - Context reconstruction
  - Comparative mode
  - Metrics dashboard
- Input options:
  - Paste text
  - Upload `.txt`
  - Load prebuilt demo datasets
- Session tools:
  - Save/load local session state
  - Export pipeline state as JSON

## Notes

- This implementation is self-contained and runs fully in the browser.
- Embeddings are simulated with deterministic hashed vectors so the retrieval pipeline stays inspectable and does not require external APIs.
- Because package installation was not available in this workspace, the app is delivered as a no-build frontend using browser-loaded React/Tailwind assets.

## 🚀 Usage

### 🌐 Directly Use
To use the app directly, click:
👉 https://tarun-2305.github.io/Hierarchical-Chunking-Simulator/

### 💻 Clone & Run Locally

1. Clone the repository:
```bash
git clone https://github.com/tarun-2305/Hierarchical-Chunking-Simulator.git
cd Hierarchical-Chunking-Simulator
python -m http.server 8000
http://localhost:8000
```



