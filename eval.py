import json
import os
from collections import defaultdict

def load_packs(out_dir):
    packs_path = os.path.join(out_dir, "packs.jsonl")
    packs = []

    with open(packs_path, "r", encoding="utf-8") as f:
        for line in f:
            packs.append(json.loads(line))

    return packs

def count_total_claims(packs):
    total = 0
    for pack in packs:
        total += len(pack["claims"])
    return total

def supported_with_evidence(packs):
    supported = 0
    supported_with_ev = 0

    for pack in packs:
        for claim in pack["claims"]:
            if claim["label"] == "SUPPORTED":
                supported += 1
                if claim.get("evidence"):
                    supported_with_ev += 1

    pct = 100.0 if supported == 0 else (supported_with_ev / supported) * 100
    return supported, supported_with_ev, pct

def count_invalid_citations(packs):
    invalid = 0

    for pack in packs:
        for claim in pack["claims"]:
            for ev in claim.get("evidence", []):
                if (
                    not ev.get("doc_id")
                    or not ev.get("location")
                    or not ev.get("snippet")
                ):
                    invalid += 1

    return invalid

def avg_retrieval_score_for_evidence(packs):
    scores = []

    for pack in packs:
        candidates = {
            c["doc_id"]: c["score"]
            for c in pack.get("retrieval_log", {}).get("candidates", [])
        }

        for claim in pack["claims"]:
            for ev in claim.get("evidence", []):
                doc_id = ev.get("doc_id")
                if doc_id in candidates:
                    scores.append(candidates[doc_id])

    if not scores:
        return 0.0

    return sum(scores) / len(scores)

def run_eval(out_dir):
    packs = load_packs(out_dir)

    total_claims = count_total_claims(packs)
    sup, sup_ev, pct = supported_with_evidence(packs)
    invalid_citations = count_invalid_citations(packs)
    avg_score = avg_retrieval_score_for_evidence(packs)

    print("\n[EVAL] Verification Pack Checks")
    print(f"[EVAL] Total claims: {total_claims}")
    print(f"[EVAL] SUPPORTED w/ evidence: {pct:.0f}% ({sup_ev}/{sup})")
    print(f"[EVAL] Invalid citations: {invalid_citations}")
    print(f"[EVAL] Avg retrieval score (used evidence): {avg_score:.2f}")