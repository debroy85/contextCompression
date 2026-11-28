# Adaptive Hybrid Context Compression (AHCC) for Long-Context LLMs

A training-free, inference-time context compression framework for Large Language Models (LLMs) that dynamically allocates per-query compression budgets using **Relevance Entropy** and **Query Complexity**—eliminating the accuracy collapse caused by static compression ratios.

---

## Key Highlights

Evaluated on **LongBench** (`qasper`, `hotpotqa`, `gov_report`) using `Qwen2.5-7B-Instruct` (4-bit NF4) on an NVIDIA Tesla T4 (15 GB VRAM):

* **98.9% Accuracy Retention:** Preserves `15.85` vs. `16.02` uncompressed average score while outperforming Static LLMLingua-2 (3×) by `+1.16` and Static LLMLingua-2 (5×) by `+4.83`.
* **49.9% Lower TTFT (2.0× Speedup):** Reduces end-to-end Time-to-First-Token from `9,516.71 ms` to `4,764.21 ms` (including compression overhead).
* **29.2% Peak VRAM Reduction:** Cuts peak GPU memory from `11.63 GB` to `8.23 GB`.
* **Zero Target LLM Retraining:** Operates strictly at inference time as a modular pre-prefill stage.

---

## Architecture

```text
[Instruction (I) + Long Context (C) + Query (Q)]
                      │
                      ▼
1. Chunking & Relevance Entropy Scorer (BAAI/bge-small-en-v1.5)
   └─ Computes chunk-query cosine similarity and Normalized Relevance Entropy (H_norm)
                      │
                      ▼
2. Adaptive Compression Ratio Router
   └─ Dynamically maps (H_norm, Query Complexity q_c) -> retention ratio tau in [0.20, 0.65]
                      │
                      ▼
3. Two-Level Compressor
   ├─ 3a. Coarse Chunk Selection & U-Shape Reordering (mitigates "Lost in the Middle")
   └─ 3b. Fine-Grained Token Pruning (LLMLingua-2 bidirectional token classifier)
                      │
                      ▼
4. Target LLM Inference (Qwen2.5-7B-Instruct)
```

---

## Experimental Results

### Main Benchmark Comparison (LongBench Subset)

| Configuration | SingleDoc (F1) | MultiDoc (F1) | Summ. (ROUGE-L) | Avg. Score | Avg. Ratio | Overhead (ms) | Total TTFT (ms) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncompressed Baseline** | 32.21 | 4.86 | 11.00 | 16.02 | 1.00× | 0.00 | 9516.71 | 11.63 |
| **Static LLMLingua-2 (3×)** | 26.27 | 7.59 | 10.20 | 14.69 | 3.07× | 340.76 | 2652.03 | 7.02 |
| **Static LLMLingua-2 (5×)** | 17.22 | 5.64 | 10.19 | 11.02 | 5.16× | 330.38 | 1724.16 | 6.51 |
| **AHCC (Proposed)** | **31.37** | **5.03** | **11.17** | **15.85** | **1.80×** | **424.70** | **4764.21** | **8.23** |

### Adaptive Router Verification (Mean $\tau$ Selected per Task)

| Task | Mean Retention Ratio ($\bar{\tau}$) | Effective Compression Ratio |
| :--- | :---: | :---: |
| **SingleDoc (`qasper`)** | 0.529 | 1.85× |
| **MultiDoc (`hotpotqa`)** | 0.545 | 1.82× |
| **Summarization (`gov_report`)** | 0.593 | 1.71× |

### Ablation Study

| Variant | Avg. Score | Avg. Ratio | Total TTFT (ms) |
| :--- | :---: | :---: | :---: |
| **AHCC Full** | **15.85** | 1.80× | 4764.21 |
| w/o Dynamic Router (Fixed $\tau = 0.33$) | 15.82 | 3.02× | 2641.51 |
| w/o U-Shape Reordering | 14.89 | 1.80× | 4761.14 |
| w/o Fine Pruning (Coarse Only) | 16.07 | 1.70× | 4781.33 |

### Trade-Off & Latency Plots

| Accuracy vs. Compression Ratio | End-to-End TTFT Latency |
| :---: | :---: |
| ![Accuracy vs Ratio](results/figures/ahcc_accuracy_vs_ratio.png) | ![TTFT Latency](results/figures/ahcc_ttft_latency.png) |

---

## Repository Structure

```text
contextCompression/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── AHCC_MTech_Thesis.ipynb          # End-to-end runnable Google Colab notebook
└── results/
    ├── logs/
    │   ├── table_5_3_raw_logs.csv       # Raw per-sample logs for main benchmarks
    │   └── table_5_4_ablation_logs.csv  # Raw per-sample logs for ablation study
    └── figures/
        ├── ahcc_accuracy_vs_ratio.png   # Accuracy vs. compression ratio plot
        └── ahcc_ttft_latency.png        # End-to-end TTFT latency comparison plot
```

---

## Quickstart

### Google Colab (Recommended)

1. Open `notebooks/AHCC_MTech_Thesis.ipynb` in **Google Colab**.
2. Set runtime to **T4 GPU** (`Runtime → Change runtime type → T4 GPU`).
3. Run Cells 1–4 sequentially.

### Local Environment Setup (CUDA GPU Required)

```bash
git clone [https://github.com/](https://github.com/)debroy85/contextCompression.git
cd contextCompression
pip install -r requirements.txt
```

### Models & Datasets Used

* **Target LLM:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 via `bitsandbytes`)
* **Relevance Scorer:** `BAAI/bge-small-en-v1.5`
* **Fine Token Pruner:** `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`
* **Benchmark Suite:** `THUDM/LongBench` (`qasper`, `hotpotqa`, `gov_report`)

---

## References

* Bai et al. (2024). *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding.* ACL 2024.
* Pan et al. (2024). *LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression.* Findings of ACL 2024.
* Jiang et al. (2024). *LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression.* ACL 2024.
* Liu et al. (2024). *Lost in the Middle: How Language Models Use Long Contexts.* TACL 2024.