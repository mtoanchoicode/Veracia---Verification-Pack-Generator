## TripleVerifier Evaluation: Failure Analysis & Fix

### **Failure Observed**

The baseline pipeline incorrectly classified a claim as **SUPPORTED** due to aggregation logic that over-prioritized rule-based matching.

- **Claim:** "Pinpoint citations must include the author's name."
- **Baseline Output:** `SUPPORTED` (Incorrect)
- **Problem:** The evidence omits the author's name, but the system mistook lexical overlap for factual support.

---

### **Diagnosis**

1. **Rule-based:** Relied on lexical overlap (matched "pinpoint citations must include") but ignored missing constraints.
2. **NLU (all-MiniLM-L6-v2):** High semantic similarity but "polarity-blind"; failed to reason about the absence of the author field.
3. **Aggregation:** Prioritized speed/lexical matches, allowing rule-based results to override LLM contradictions.

---

### **Fix Applied**

Revised the aggregation strategy to prioritize **reasoning-aware** logic:

- **LLM Hard Veto:** An LLM `NOT_SUPPORTED` verdict now overrides other verifiers.
- **Strict Support:** `SUPPORTED` status now requires LLM agreement + at least one other verifier.
- **Logic Shift:** Moved from "lexical-first" to "reasoning-first" hierarchy.

---

### **Outcome**

The updated pipeline now correctly labels the claim as **NOT_SUPPORTED**.

```json
{
  "claim": "Pinpoint citations must include the author's name.",
  "label": "NOT_SUPPORTED",
  "evidence": [],
  "verification_details": {
    "rule_based": {
      "result": "SUPPORTED",
      "score": 0.75,
      "best_match": "Pinpoint citations must include document ID and a stable location reference.",
      "best_match_location": "doc05:L002"
    },
    "nlu": {
      "result": "INSUFFICIENT",
      "score": 0.7482613325119019,
      "best_match": "Pinpoint citations must include document ID and a stable location reference.",
      "best_match_location": "doc05:L002"
    },
    "llm": {
      "result": "NOT_SUPPORTED",
      "reasoning": "The excerpts specify that pinpoint citations must include document ID and a stable location reference, but do not mention the author's name as a mandatory field.",
      "best_evidence": "Pinpoint citations must include document ID and a stable location reference.",
      "raw_response": "{\n  \"verdict\": \"NOT_SUPPORTED\",\n  \"reasoning\": \"The excerpts specify that pinpoint citations must include document ID and a stable location reference, but do not mention the author's name as a mandatory field.\",\n  \"best_evidence\": \"Pinpoint citations must include document ID and a stable location reference.\"\n}"
    },
    "final_decision": "Rule-based: SUPPORTED | NLU: INSUFFICIENT | LLM: NOT_SUPPORTED"
  }
}
```
