# A hybrid retrieval and triple-verification system for legal document claim verification\*

---

## 🎯 System Overview

This system is a robust claim verification pipeline that combines:

1. **Hybrid Retrieval**: BM25 (keyword) + Semantic Search → Reciprocal Rank Fusion (RRF)
2. **Triple Verification**: Rule-based + NLU + LLM → Intelligent Fusion Logic
3. **Pinpoint Evidence**: Document ID + line-level citations with snippets

The system prioritizes **correctness over coverage**, using `INSUFFICIENT` labels when evidence doesn't directly support claims.

---

## 🔧 Architecture

### 1️⃣ Hybrid Retrieval (Per Claim)

```
Question + Claim
    ↓
┌─────────────────┬─────────────────┐
│   BM25 Search   │ Semantic Search │
│  (keywords)     │  (embeddings)   │
└─────────────────┴─────────────────┘
          ↓
    Reciprocal Rank Fusion (RRF)
          ↓
    Top-K Candidates (10)
```

### 2️⃣ Triple Verification

Each claim is verified using **three independent methods**:

| Method         | Approach                                 | Threshold                   |
| -------------- | ---------------------------------------- | --------------------------- |
| **Rule-Based** | Keyword overlap + entity/number matching | 70% overlap = SUPPORTED     |
| **NLU**        | Sentence-BERT semantic similarity        | 0.75+ = SUPPORTED           |
| **LLM**        | OpenAI GPT-4o-mini contextual analysis   | Direct evidence = SUPPORTED |

### 3️⃣ Fusion Logic

Final verdict determined by hierarchical voting:

```python
# 1. LLM contradiction is a hard veto
if llm_verdict == "NOT_SUPPORTED":
    final_label = "NOT_SUPPORTED"

# 2. Strong support requires LLM + another signal
elif llm_verdict == "SUPPORTED" and (
    nlu_verdict == "SUPPORTED" or rule_verdict == "SUPPORTED"
):
    final_label = "SUPPORTED"

# 3. Consensus contradiction
elif not_support_count >= 2:
    final_label = "NOT_SUPPORTED"

# 4. Weak consensus support (no LLM)
elif support_count >= 2 and llm_verdict != "NOT_SUPPORTED":
    final_label = "SUPPORTED"

# 5. Otherwise
else:
    final_label = "INSUFFICIENT"
```

**Key principle**: LLM has veto power for contradictions, but support requires multi-method consensus.

---

## Getting Started

### Prerequisites

- Python 3.8+
- OpenAI API key

### Installation

1. **Clone the repository**

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

3. **Set up environment**:

Create a `.env` file in the root directory:

```
OPENAI_API_KEY=sk-your-key-here
```

> **Note**: The `.env` file and API key were provided via email from toantr.work@gmail.com

---

## ▶️ Execution

Run the verification pipeline:

```bash
python run.py --docs ./docs --questions questions.jsonl --claims claims.jsonl --out ./outputs
```

### Input Files

- `./docs/` — Directory containing `doc01.txt` to `doc10.txt` (legal documents)
- `questions.jsonl` — Questions in format: `{"qid": "Q01", "question": "..."}`
- `claims.jsonl` — Claims per question: `{"qid": "Q01", "claims": ["...", "..."]}`

### Output

- `./outputs/packs.jsonl` — Verification results (one JSON object per question)

---

## 📊 Expected Results (Reproducible)

After execution, the evaluation metrics should show:

```
[EVAL] Verification Pack Checks
[EVAL] Total claims: 64
[EVAL] SUPPORTED w/ evidence: 100% (42/42)
[EVAL] Invalid citations: 0
[EVAL] Avg retrieval score (used evidence): 0.02
```

### Evaluation Metrics

| Metric                    | Description                                                                 | Target       |
| ------------------------- | --------------------------------------------------------------------------- | ------------ |
| **Total claims**          | Number of claims processed across all questions                             | 64           |
| **SUPPORTED w/ evidence** | Percentage of SUPPORTED claims that have evidence citations                 | 100% (42/42) |
| **Invalid citations**     | Count of evidence items missing required fields (doc_id, location, snippet) | 0            |
| **Avg retrieval score**   | Mean relevance score of evidence used in final output                       | ~0.02        |

These metrics validate:

- All supported claims have concrete evidence
- All citations are properly formatted with pinpoint references
- Retrieval quality is consistent

---

## Contact

For questions or API key access, contact: **toantr.work@gmail.com**
