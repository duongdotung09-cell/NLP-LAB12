"""Mini RAG system: Question -> Retriever -> Top-K Context -> Prompt -> LLM -> Answer + Sources.

    python rag.py "What is TF-IDF?"
    python rag.py "Who proposed the BM25 ranking function?" --k 3 --method hybrid --show-prompt
    python rag.py "What is TF-IDF?" --no-retrieval

Cấu hình mặc định (Full RAG): chunk 256 token, overlap 32, Dense (bge-small-en-v1.5 + FAISS),
Top-K = 5, prompt B_cite, Qwen2.5-1.5B-Instruct greedy.
"""

import argparse
import re
import time

from chunking import chunk_documents
from generation import generate
from ingestion import load_documents
from prompt import build_prompt
from retrieval import build_index, retrieve

DEFAULT_CONFIG = {"chunk_size": 256, "overlap": 32, "method": "dense", "k": 5, "template": "B_cite"}


def parse_citations(answer, n_contexts):
    """Các số [n] mà answer trích dẫn, theo thứ tự xuất hiện, tách hợp lệ (1..K) và không hợp lệ."""
    nums = []
    for n in re.findall(r"\[(\d+)\]", answer):
        if int(n) not in nums:
            nums.append(int(n))
    return [n for n in nums if 1 <= n <= n_contexts], [n for n in nums if not 1 <= n <= n_contexts]


class RAGPipeline:
    def __init__(self, chunk_size=256, overlap=32, method="dense", docs=None):
        self.config = {"chunk_size": chunk_size, "overlap": overlap, "method": method}
        self.docs = docs if docs is not None else load_documents()
        self.chunks = chunk_documents(self.docs, chunk_size, overlap)
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        t0 = time.perf_counter()
        self.index = build_index(self.chunks, method)
        self.build_seconds = time.perf_counter() - t0

    def run(self, query, k=5, template="B_cite", contexts=None):
        """k = 0 hoặc template = 'no_rag' -> Baseline 1 (không retrieval).

        `contexts` cho phép đưa context dựng sẵn (thí nghiệm distractor) thay cho retriever.
        """
        t0 = time.perf_counter()
        if contexts is None:
            contexts = [] if (k == 0 or template == "no_rag") else retrieve(query, self.index, k)
        t1 = time.perf_counter()
        prompt = build_prompt(query, contexts if contexts else None, template if contexts else "no_rag")
        t2 = time.perf_counter()
        gen = generate(prompt)
        valid, invalid = parse_citations(gen["answer"], len(contexts))
        t_ret, t_prompt = (t1 - t0) * 1000, (t2 - t1) * 1000
        return {
            "question": query, "contexts": contexts, "prompt": prompt, "answer": gen["answer"],
            "sources": [contexts[n - 1] for n in valid], "cited": valid, "invalid_citations": invalid,
            "retrieve_ms": t_ret, "prompt_ms": t_prompt, "generate_ms": gen["latency_ms"],
            "total_ms": t_ret + t_prompt + gen["latency_ms"],
            "prompt_tokens": gen["prompt_tokens"], "output_tokens": gen["output_tokens"],
        }


# ---- giao diện hàm theo đúng khung của đề: retrieve -> build_prompt -> generate_answer
index = None


def setup(chunk_size=256, overlap=32, method="dense"):
    global index, _pipeline
    _pipeline = RAGPipeline(chunk_size, overlap, method)
    index = _pipeline.index
    return _pipeline


_pipeline = None


def rag(query, k=5, template="B_cite"):
    if index is None:
        setup()
    contexts = retrieve(query, index, k=k)
    prompt = build_prompt(query, contexts, template)
    answer = generate(prompt)["answer"]
    return {"question": query, "contexts": contexts, "answer": answer}


def print_result(res, show_prompt=False):
    print(f"Question:\n{res['question']}\n")
    if res["contexts"]:
        print("Retrieved chunks:")
        for c in res["contexts"]:
            snippet = " ".join(c["text"].split())
            print(f"  [{c['rank']}] score={c['score']:.4f}  {c['chunk_id']} ({c['title']})")
            print(f"      {snippet[:220]}{'...' if len(snippet) > 220 else ''}")
        print()
    if show_prompt:
        print("Prompt:\n" + res["prompt"] + "\n")
    print(f"Answer:\n{res['answer']}\n")
    if res["contexts"]:
        print("Sources:")
        if res["sources"]:
            for i, (n, c) in enumerate(zip(res["cited"], res["sources"]), 1):
                print(f"  {i}. [{n}] {c['doc_id']}, {c['chunk_id']} - {c['title']}")
        else:
            print("  (answer does not cite any retrieved passage)")
        if res["invalid_citations"]:
            print(f"  invalid citation numbers: {res['invalid_citations']}")
        print()
    print(f"Latency: retrieve {res['retrieve_ms']:.1f} ms + prompt {res['prompt_ms']:.2f} ms + "
          f"generate {res['generate_ms']:.0f} ms = {res['total_ms']:.0f} ms "
          f"({res['prompt_tokens']} prompt tokens, {res['output_tokens']} output tokens)")


def main():
    ap = argparse.ArgumentParser(description="Mini RAG system over the NLP-Wiki corpus")
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=DEFAULT_CONFIG["k"])
    ap.add_argument("--method", choices=["tfidf", "bm25", "dense", "hybrid"], default=DEFAULT_CONFIG["method"])
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CONFIG["chunk_size"])
    ap.add_argument("--template", choices=["A", "B", "B_cite"], default=DEFAULT_CONFIG["template"])
    ap.add_argument("--no-retrieval", action="store_true", help="Baseline 1: LLM without retrieval")
    ap.add_argument("--show-prompt", action="store_true")
    args = ap.parse_args()

    pipe = RAGPipeline(args.chunk_size, DEFAULT_CONFIG["overlap"], args.method)
    res = pipe.run(args.question, k=0 if args.no_retrieval else args.k,
                   template="no_rag" if args.no_retrieval else args.template)
    print_result(res, args.show_prompt)


if __name__ == "__main__":
    main()
