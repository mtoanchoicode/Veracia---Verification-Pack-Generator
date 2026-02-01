import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
import openai
from sentence_transformers import SentenceTransformer, util
import numpy as np
from rank_bm25 import BM25Okapi
from collections import defaultdict
from dotenv import load_dotenv



@dataclass
class ClaimVerification:
    claim: str
    label: str  # SUPPORTED, NOT_SUPPORTED, INSUFFICIENT
    evidence: List[Dict[str, Any]]
    verification_details: Dict[str, Any]


@dataclass
class RetrievalCandidate:
    doc_id: str
    score: float
    location: str
    text: str


class DocumentStore:
    def __init__(self, docs_dir):
        self.docs_dir = Path(docs_dir)
        self.documents = {}
        self.line_index = {}  # doc_id -> list of (line_num, line_text)
        self._load_documents()
    
    def _load_documents(self):
        for doc_path in sorted(self.docs_dir.glob("*.txt")):
            doc_id = doc_path.stem
            with open(doc_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            self.documents[doc_id] = content
            
            # Index by line with line numbers
            lines = content.split('\n')
            self.line_index[doc_id] = []
            for i, line in enumerate(lines, 1):
                if line.strip():  # Only index non-empty lines
                    self.line_index[doc_id].append((i, line.strip()))
    
    def get_all_segments(self):
        segments = []
        for doc_id, lines in self.line_index.items():
            for line_num, text in lines:
                segments.append((doc_id, line_num, text))
        return segments
    
    def get_line_range(self, doc_id, start_line, end_line):
        if doc_id not in self.line_index:
            return ""
        
        lines = self.line_index[doc_id]
        matching_lines = [text for num, text in lines if start_line <= num <= end_line]
        return " ".join(matching_lines)
    
    def find_line_number(self, doc_id, text_snippet):
        if doc_id not in self.line_index:
            return (0, 0)
        
        lines = self.line_index[doc_id]
        for i, (line_num, line_text) in enumerate(lines):
            if text_snippet in line_text or line_text in text_snippet:
                # Return single line or small range
                end_num = lines[min(i + 1, len(lines) - 1)][0]
                return (line_num, end_num)
        
        return (0, 0)


class HybridRetriever:
    # Retrieves relevant document segments using hybrid search
    
    def __init__(self, doc_store: DocumentStore, use_semantic: bool = True):
        self.doc_store = doc_store
        self.use_semantic = use_semantic

        # Load segments
        self.segments = self.doc_store.get_all_segments()
        self.segment_texts = [text for _, _, text in self.segments]

        # ---------- BM25 index building ----------
        self.tokenized_corpus = [
            re.findall(r"\w+", text.lower())
            for text in self.segment_texts
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        # ---------- Semantic index building ----------
        if self.use_semantic:
            print("Loading sentence-transformers model...")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            self._build_embeddings()
        else:
            self.model = None
    
    def _build_embeddings(self):
        segments = self.doc_store.get_all_segments()
        self.segments = segments
        self.segment_texts = [text for _, _, text in segments]
        
        print(f"Computing embeddings for {len(self.segment_texts)} segments...")
        self.embeddings = self.model.encode(self.segment_texts, convert_to_tensor=True)
    
    def retrieve(self, query: str, claim: str, top_k: int = 10):
        combined_query = f"{query} {claim}"

        bm25_results = self._bm25_search(combined_query, top_k)
        semantic_results = (
            self._semantic_search(combined_query, top_k)
            if self.use_semantic else []
        )

        fused, metadata = self._rrf_fusion(
            bm25_results, semantic_results
        )

        candidates = []
        for (doc_id, line_num), score in fused[:top_k]:
            location = f"L{line_num:03d}"
            candidates.append(
                RetrievalCandidate(
                    doc_id=doc_id,
                    score=score,
                    location=location,
                    text=metadata[(doc_id, line_num)]
                )
            )
        return candidates
    
    def _bm25_search(self, query: str, top_k: int):
        query_tokens = re.findall(r"\w+", query.lower())
        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = []
        for rank, idx in enumerate(ranked_indices, start=1):
            doc_id, line_num, text = self.segments[idx]
            results.append({
                "doc_id": doc_id,
                "line_num": line_num,
                "text": text,
                "rank": rank
            })
        return results
    
    def _rrf_fusion(self, bm25_results, semantic_results, k=60):
        scores = defaultdict(float)
        metadata = {}

        def add(results):
            for r in results:
                key = (r["doc_id"], r["line_num"])
                scores[key] += 1.0 / (k + r["rank"])
                metadata[key] = r["text"]

        add(bm25_results)
        add(semantic_results)

        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return fused, metadata
    
    def _semantic_search(self, query: str, top_k: int):
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        cos_scores = util.pytorch_cos_sim(query_embedding, self.embeddings)[0]

        top_results = cos_scores.topk(k=min(top_k, len(cos_scores)))

        results = []
        for rank, idx in enumerate(top_results.indices.tolist(), start=1):
            doc_id, line_num, text = self.segments[idx]
            results.append({
                "doc_id": doc_id,
                "line_num": line_num,
                "text": text,
                "rank": rank
            })
        return results


class TripleVerifier:
    # Verifies claims using three methods: rule-based, NLU, and LLM.
    
    def __init__(self, doc_store, openai_api_key = None):
        self.doc_store = doc_store
        
        # Initialize OpenAI
        if openai_api_key:
            openai.api_key = openai_api_key
        elif os.getenv('OPENAI_API_KEY'):
            openai.api_key = os.getenv('OPENAI_API_KEY')
        
        # Initialize NLU model
        self.nlu_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def verify_claim(
        self,
        claim,
        candidates,
        question
    ):        
        if not candidates:
            return ClaimVerification(
                claim=claim,
                label="INSUFFICIENT",
                evidence=[],
                verification_details={
                    "rule_based": {"result": "no_candidates"},
                    "nlu": {"result": "no_candidates"},
                    "llm": {"result": "no_candidates"},
                    "final_decision": "INSUFFICIENT - No candidates retrieved"
                }
            )
        
        # Method 1: Rule-based verification
        rule_result = self._verify_rule_based(claim, candidates)
        
        # Method 2: NLU verification
        nlu_result = self._verify_nlu(claim, candidates)
        
        # Method 3: LLM verification
        llm_result = self._verify_llm(claim, candidates, question)
        
        # Aggregate results
        final_label, evidence_items = self._aggregate_results(
            claim, rule_result, nlu_result, llm_result, candidates
        )
        
        verification_details = {
            "rule_based": rule_result,
            "nlu": nlu_result,
            "llm": llm_result,
            "final_decision": self._explain_decision(rule_result, nlu_result, llm_result)
        }
        
        return ClaimVerification(
            claim=claim,
            label=final_label,
            evidence=evidence_items,
            verification_details=verification_details
        )
    
    def _verify_rule_based(self, claim, candidates):
        claim_lower = claim.lower()
        claim_terms = set(re.findall(r'\w+', claim_lower))
        
        # Extract key entities and numbers from claim
        numbers = re.findall(r'\d+', claim)
        
        best_match = None
        best_score = 0.0
        
        for cand in candidates[:5]:  # Check top 5
            text_lower = cand.text.lower()
            text_terms = set(re.findall(r'\w+', text_lower))
            
            # Calculate overlap
            overlap = len(claim_terms & text_terms)
            overlap_ratio = overlap / len(claim_terms) if claim_terms else 0
            
            # Check if numbers match
            text_numbers = re.findall(r'\d+', cand.text)
            number_match = all(num in text_numbers for num in numbers) if numbers else True
            
            # Boost score if numbers match
            score = overlap_ratio * (1.5 if number_match else 1.0)
            
            if score > best_score:
                best_score = score
                best_match = cand
        
        # Decision thresholds
        if best_score >= 0.7 and best_match:
            result = "SUPPORTED"
        elif best_score >= 0.4:
            result = "INSUFFICIENT"
        else:
            result = "NOT_SUPPORTED"
        
        return {
            "result": result,
            "score": best_score,
            "best_match": best_match.text if best_match else None,
            "best_match_location": f"{best_match.doc_id}:{best_match.location}" if best_match else None
        }
    
    def _verify_nlu(self, claim, candidates):
        if not self.nlu_model:
            return {"result": "SKIPPED", "reason": "NLU model not available"}
        
        claim_embedding = self.nlu_model.encode(claim, convert_to_tensor=True)
        
        best_match = None
        best_score = 0.0
        
        for cand in candidates[:5]:
            text_embedding = self.nlu_model.encode(cand.text, convert_to_tensor=True)
            similarity = float(util.pytorch_cos_sim(claim_embedding, text_embedding)[0][0])
            
            if similarity > best_score:
                best_score = similarity
                best_match = cand
        
        # Decision thresholds
        if best_score >= 0.75:
            result = "SUPPORTED"
        elif best_score >= 0.55:
            result = "INSUFFICIENT"
        else:
            result = "NOT_SUPPORTED"
        
        return {
            "result": result,
            "score": best_score,
            "best_match": best_match.text if best_match else None,
            "best_match_location": f"{best_match.doc_id}:{best_match.location}" if best_match else None
        }
    
    def _verify_llm(self, claim, candidates, question):
        """LLM-based verification using OpenAI."""
        if not openai.api_key:
            return {"result": "SKIPPED", "reason": "OpenAI API key not available"}
        
        # Prepare context from top candidates
        context_parts = []
        for i, cand in enumerate(candidates[:5], 1):
            context_parts.append(f"[{cand.doc_id}:{cand.location}] {cand.text}")
        
        context = "\n".join(context_parts)
        
        prompt = f"""You are a legal document verification assistant. Given a claim and relevant document excerpts, determine if the claim is SUPPORTED, NOT_SUPPORTED, or INSUFFICIENT.

Question: {question}

Claim: {claim}

Document Excerpts:
{context}

Instructions:
- Return SUPPORTED only if the excerpts DIRECTLY support the claim with specific evidence
- Return NOT_SUPPORTED if the excerpts contradict the claim
- Return INSUFFICIENT if the excerpts don't provide enough information to verify the claim

Respond in JSON format:
{{"verdict": "SUPPORTED|NOT_SUPPORTED|INSUFFICIENT", "reasoning": "brief explanation", "best_evidence": "quote from excerpt or null"}}"""

        try:
            response = openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a precise legal document verification assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=300
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # Parse JSON response
            if result_text.startswith("```json"):
                result_text = result_text.split("```json")[1].split("```")[0].strip()
            elif result_text.startswith("```"):
                result_text = result_text.split("```")[1].split("```")[0].strip()
            
            result_json = json.loads(result_text)
            
            return {
                "result": result_json.get("verdict", "INSUFFICIENT"),
                "reasoning": result_json.get("reasoning", ""),
                "best_evidence": result_json.get("best_evidence"),
                "raw_response": result_text
            }
            
        except Exception as e:
            return {
                "result": "ERROR",
                "error": str(e)
            }
    
    def _aggregate_results(
        self,
        claim,
        rule_result,
        nlu_result,
        llm_result,
        candidates
    ):        
        # Collect verdicts
        verdicts = []
        if rule_result["result"] in ["SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT"]:
            verdicts.append(rule_result["result"])
        if nlu_result.get("result") in ["SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT"]:
            verdicts.append(nlu_result["result"])
        if llm_result.get("result") in ["SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT"]:
            verdicts.append(llm_result["result"])
        
        # Priority: if LLM says SUPPORTED and at least one other agrees, it's SUPPORTED
        # If LLM says NOT_SUPPORTED and one other agrees, it's NOT_SUPPORTED
        # Otherwise INSUFFICIENT
        
        rule_verdict = rule_result.get("result", "INSUFFICIENT")
        
        # Count supporting evidence
        support_count = verdicts.count("SUPPORTED")
        not_support_count = verdicts.count("NOT_SUPPORTED")
        
        # Final decision logic
        if rule_verdict == "SUPPORTED" and support_count >= 2:
            final_label = "SUPPORTED"
        elif rule_verdict == "SUPPORTED" and support_count >= 1:
            final_label = "SUPPORTED"
        elif rule_verdict == "NOT_SUPPORTED" and not_support_count >= 1:
            final_label = "NOT_SUPPORTED"
        elif support_count >= 2:
            final_label = "SUPPORTED"
        elif not_support_count >= 2:
            final_label = "NOT_SUPPORTED"
        else:
            final_label = "INSUFFICIENT"
        
        evidence_items = []
        
        if final_label == "SUPPORTED":
            # Collect evidence from best matches
            best_candidates = []
            
            # Add from rule-based
            if rule_result.get("best_match_location") and rule_result.get("score", 0) >= 0.5:
                for cand in candidates:
                    if f"{cand.doc_id}:{cand.location}" == rule_result["best_match_location"]:
                        best_candidates.append(cand)
                        break
            
            # Add from NLU
            if nlu_result.get("best_match_location") and nlu_result.get("score", 0) >= 0.6:
                for cand in candidates:
                    loc_str = f"{cand.doc_id}:{cand.location}"
                    if loc_str == nlu_result["best_match_location"]:
                        if cand not in best_candidates:
                            best_candidates.append(cand)
                        break
            
            # Add from LLM
            if llm_result.get("best_evidence"):
                # Try to find matching candidate
                for cand in candidates[:3]:
                    if llm_result["best_evidence"] in cand.text or cand.text in llm_result.get("best_evidence", ""):
                        if cand not in best_candidates:
                            best_candidates.append(cand)
                        break
            
            # If no specific evidence found, use top candidate
            if not best_candidates and candidates:
                best_candidates = [candidates[0]]
            
            # Convert to evidence items
            for cand in best_candidates[:3]:  # Max 3 evidence items
                # Find line range
                start_line, end_line = self.doc_store.find_line_number(cand.doc_id, cand.text)
                if start_line == 0:
                    # Fallback to location from candidate
                    line_num = int(re.search(r'L(\d+)', cand.location).group(1))
                    location = f"L{line_num:03d}-L{line_num:03d}"
                else:
                    location = f"L{start_line:03d}-L{end_line:03d}"
                
                evidence_items.append({
                    "doc_id": cand.doc_id,
                    "location": location,
                    "snippet": cand.text,
                    "score": round(cand.score, 3)
                })
        
        return final_label, evidence_items
    
    def _explain_decision(self, rule_result, nlu_result, llm_result):
        parts = []
        parts.append(f"Rule-based: {rule_result['result']}")
        if nlu_result.get("result") != "SKIPPED":
            parts.append(f"NLU: {nlu_result['result']}")
        if llm_result.get("result") not in ["SKIPPED", "ERROR"]:
            parts.append(f"LLM: {llm_result['result']}")
        
        return " | ".join(parts)


class VerificationPipeline:
    """Main pipeline for claim verification."""
    
    def __init__(self, docs_dir, openai_api_key = None):
        self.doc_store = DocumentStore(docs_dir)
        self.retriever = HybridRetriever(self.doc_store)
        self.verifier = TripleVerifier(self.doc_store, openai_api_key)
    
    def process_question(
        self,
        qid,
        question,
        claims
    ):
        
        print(f"\nProcessing {qid}: {question}")
        
        claim_results = []
        all_candidates = {}
        
        for claim in claims:
            print(f"  Verifying claim: {claim[:80]}...")
            
            # Retrieve evidence
            candidates = self.retriever.retrieve(question, claim, top_k=10)
            
            # Store for log
            all_candidates[claim] = [
                {
                    "doc_id": c.doc_id,
                    "score": round(c.score, 3),
                    "location": c.location
                }
                for c in candidates
            ]
            
            # Verify claim
            verification = self.verifier.verify_claim(claim, candidates, question)
            
            claim_results.append({
                "claim": verification.claim,
                "label": verification.label,
                "evidence": verification.evidence,
                "verification_details": verification.verification_details
            })
            
            print(f"    → {verification.label}")
        
        # Generate answer by combining supported claims
        supported_claims = [c["claim"] for c in claim_results if c["label"] == "SUPPORTED"]
        if supported_claims:
            answer = " ".join(supported_claims)
        else:
            answer = "Insufficient evidence to provide a complete answer."
        
        # Create retrieval log
        retrieval_log = {
            "top_k": 10,
            "candidates": all_candidates.get(claims[0], []) if claims else []
        }
        
        return {
            "qid": qid,
            "question": question,
            "answer": answer,
            "claims": claim_results,
            "retrieval_log": retrieval_log
        }


def main():
    parser = argparse.ArgumentParser(description="Claim verification with triple verification")
    parser.add_argument("--docs", required=True, help="Directory containing document files")
    parser.add_argument("--questions", required=True, help="Path to questions.jsonl")
    parser.add_argument("--claims", required=True, help="Path to claims.jsonl")
    parser.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args()

    load_dotenv()  
    openai_key = os.getenv("OPENAI_API_KEY")

    if not openai_key:
        raise ValueError(
            "OpenAI API key not found. "
            "Set OPENAI_API_KEY in .env"
        )   
    
    # Create output directory
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize pipeline
    print("Initializing verification pipeline...")
    pipeline = VerificationPipeline(args.docs, openai_key)
    
    # Load questions
    questions = {}
    with open(args.questions, 'r') as f:
        for line in f:
            q = json.loads(line)
            questions[q["qid"]] = q["question"]
    
    # Load claims
    claims_map = {}
    with open(args.claims, 'r') as f:
        for line in f:
            c = json.loads(line)
            claims_map[c["qid"]] = c["claims"]
    
    # Process each question
    results = []
    for qid in sorted(questions.keys()):
        question = questions[qid]
        claims = claims_map.get(qid, [])
        
        result = pipeline.process_question(qid, question, claims)
        results.append(result)
    
    # Write output
    output_file = out_dir / "packs.jsonl"
    with open(output_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    print(f"\n✓ Wrote {len(results)} verification packs to {output_file}")
    print(f"\nSummary:")
    for result in results:
        supported = sum(1 for c in result["claims"] if c["label"] == "SUPPORTED")
        insufficient = sum(1 for c in result["claims"] if c["label"] == "INSUFFICIENT")
        not_supported = sum(1 for c in result["claims"] if c["label"] == "NOT_SUPPORTED")
        total = len(result["claims"])
        print(f"  {result['qid']}: {supported}/{total} SUPPORTED, {insufficient} INSUFFICIENT, {not_supported} NOT_SUPPORTED")


if __name__ == "__main__":
    main()