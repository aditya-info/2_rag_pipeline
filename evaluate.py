"""
RAG Pipeline Evaluation
Measures retrieval quality and answer relevance.
"""

from rag_pipeline import load_vectorstore, build_llm, build_rag_chain, query_rag
from sentence_transformers import SentenceTransformer, util
import json
import os

EVAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Ground truth QA pairs for evaluation
EVAL_SET = [
    {
        "question": "What blood pressure reading indicates Stage 1 hypertension?",
        "expected": "130-139/80-89 mmHg"
    },
    {
        "question": "What is a healthy debt-to-income ratio?",
        "expected": "below 36%"
    },
    {
        "question": "How is Type 2 diabetes diagnosed?",
        "expected": "fasting blood glucose above 126 mg/dL on two separate tests"
    },
    {
        "question": "What FICO score is considered exceptional?",
        "expected": "800 and above"
    },
    {
        "question": "What does VaR measure in risk management?",
        "expected": "potential loss in portfolio value over a defined period for a given confidence interval"
    },
]


def semantic_similarity(text1: str, text2: str, model) -> float:
    """Compute cosine similarity between two texts."""
    emb1 = model.encode(text1, convert_to_tensor=True)
    emb2 = model.encode(text2, convert_to_tensor=True)
    return float(util.cos_sim(emb1, emb2))


def evaluate_pipeline(chain, eval_set: list) -> dict:
    """Run evaluation across QA pairs."""
    eval_model = SentenceTransformer(EVAL_MODEL)
    results = []
    total_similarity = 0.0

    print("\nEvaluating RAG pipeline...")
    print("="*60)

    for item in eval_set:
        result = query_rag(chain, item["question"])
        sim = semantic_similarity(result["answer"], item["expected"], eval_model)
        total_similarity += sim

        results.append({
            "question": item["question"],
            "expected": item["expected"],
            "generated": result["answer"],
            "similarity_score": round(sim, 4),
            "pass": sim > 0.5
        })

        status = "✅ PASS" if sim > 0.5 else "❌ FAIL"
        print(f"\n{status} | Similarity: {sim:.4f}")
        print(f"  Q: {item['question']}")
        print(f"  Expected: {item['expected']}")
        print(f"  Generated: {result['answer'][:120]}")

    avg_similarity = total_similarity / len(eval_set)
    pass_rate = sum(1 for r in results if r["pass"]) / len(results)

    summary = {
        "total_questions": len(eval_set),
        "pass_rate": round(pass_rate, 4),
        "avg_semantic_similarity": round(avg_similarity, 4),
        "results": results
    }

    os.makedirs("reports", exist_ok=True)
    with open("reports/evaluation_report.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"EVALUATION SUMMARY")
    print(f"  Pass Rate          : {pass_rate:.1%}")
    print(f"  Avg Similarity     : {avg_similarity:.4f}")
    print(f"  Report saved to    : reports/evaluation_report.json")

    return summary


def main():
    vectorstore = load_vectorstore()
    llm = build_llm()
    chain = build_rag_chain(vectorstore, llm)
    evaluate_pipeline(chain, EVAL_SET)


if __name__ == "__main__":
    main()
