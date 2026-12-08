"""Retrieval: embedding, vector index và Top-K retrieval (tái sử dụng thiết kế của LAB 11).

Phương pháp:
- tfidf : TF-IDF + cosine (scikit-learn)
- bm25  : Okapi BM25 (rank_bm25, k1 = 1.5, b = 0.75)
- dense : bi-encoder BAAI/bge-small-en-v1.5 (384 chiều, max 512 token) + FAISS IndexFlatIP (exact, cosine)
- hybrid: Reciprocal Rank Fusion của BM25 và Dense, score = sum 1 / (60 + rank)

Mỗi chunk được index dưới dạng "title. text" để chunk giữa bài vẫn mang tên chủ đề.
"""

import hashlib
import os
import re
import time

import faiss
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
EMB_CACHE = os.path.join(ROOT, "cache", "emb")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "  # khuyến nghị của BGE cho query
RRF_K = 60
_MODELS = {}


def index_text(chunk):
    return f"{chunk['title']}. {chunk['text']}"


# ---------------------------------------------------------------- embedding

def load_embedder(model_name=EMBED_MODEL):
    if model_name not in _MODELS:
        from sentence_transformers import SentenceTransformer
        import torch
        m = SentenceTransformer(model_name, device="cuda" if torch.cuda.is_available() else "cpu")
        m.max_seq_length = 512
        _MODELS[model_name] = m
    return _MODELS[model_name]


def embed_texts(texts, model_name=EMBED_MODEL, batch_size=32):
    return load_embedder(model_name).encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                            convert_to_numpy=True, show_progress_bar=False).astype("float32")


def embed_documents(chunks, model_name=EMBED_MODEL, use_cache=True):
    """Vector chuẩn hóa L2 cho mọi chunk. Cache .npy theo hash nội dung để không encode lại."""
    texts = [index_text(c) for c in chunks]
    key = hashlib.sha1((model_name + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    path = os.path.join(EMB_CACHE, f"{key}.npy")
    if use_cache and os.path.exists(path):
        return np.load(path)
    emb = embed_texts(texts, model_name)
    os.makedirs(EMB_CACHE, exist_ok=True)
    np.save(path, emb)
    return emb


def embed_query(query, model_name=EMBED_MODEL):
    return embed_texts([QUERY_INSTRUCTION + query], model_name)


# ---------------------------------------------------------------- lexical

_STOP = None


def tokenize(text):
    global _STOP
    if _STOP is None:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        _STOP = ENGLISH_STOP_WORDS
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class TfidfIndex:
    method = "tfidf"

    def __init__(self, chunks):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.chunks = chunks
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
        self.matrix = self.vec.fit_transform([index_text(c) for c in chunks])  # hàng đã chuẩn hóa L2

    def scores(self, query):
        return (self.matrix @ self.vec.transform([query]).T).toarray().ravel()


class BM25Index:
    method = "bm25"

    def __init__(self, chunks, k1=1.5, b=0.75):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(index_text(c)) for c in chunks], k1=k1, b=b)

    def scores(self, query):
        return np.asarray(self.bm25.get_scores(tokenize(query)))


class DenseIndex:
    method = "dense"

    def __init__(self, chunks, embeddings=None, model_name=EMBED_MODEL):
        self.chunks, self.model_name = chunks, model_name
        emb = embed_documents(chunks, model_name) if embeddings is None else embeddings
        self.index = faiss.IndexFlatIP(emb.shape[1])  # inner product của vector chuẩn hóa = cosine
        self.index.add(np.ascontiguousarray(emb, dtype="float32"))

    def search(self, query, k):
        s, i = self.index.search(embed_query(query, self.model_name), k)
        return [(int(ii), float(ss)) for ss, ii in zip(s[0], i[0]) if ii >= 0]


class HybridIndex:
    method = "hybrid"

    def __init__(self, chunks, embeddings=None, depth=100):
        self.chunks, self.depth = chunks, depth
        self.bm25 = BM25Index(chunks)
        self.dense = DenseIndex(chunks, embeddings)

    def search(self, query, k):
        fused = {}
        for ranked in (_top(self.bm25.scores(query), self.depth), self.dense.search(query, self.depth)):
            for r, (i, _) in enumerate(ranked, 1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]


def _top(scores, k):
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx]


def build_index(chunks, method="dense", embeddings=None):
    if method == "tfidf":
        return TfidfIndex(chunks)
    if method == "bm25":
        return BM25Index(chunks)
    if method == "dense":
        return DenseIndex(chunks, embeddings)
    if method == "hybrid":
        return HybridIndex(chunks, embeddings)
    raise ValueError(method)


def retrieve(query, index, k=5):
    """Top-K chunks: list[dict(rank, chunk_id, doc_id, title, text, score)]."""
    ranked = index.search(query, k) if hasattr(index, "search") else _top(index.scores(query), k)
    out = []
    for r, (i, s) in enumerate(ranked, 1):
        c = index.chunks[i]
        out.append({"rank": r, "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"],
                    "text": c["text"], "score": round(s, 4)})
    return out


def timed_retrieve(query, index, k=5):
    t0 = time.perf_counter()
    res = retrieve(query, index, k)
    return res, (time.perf_counter() - t0) * 1000


if __name__ == "__main__":
    import sys

    from chunking import chunk_documents
    from ingestion import load_documents

    q = sys.argv[1] if len(sys.argv) > 1 else "What values are usually chosen for k1 and b in BM25?"
    chunks = chunk_documents(load_documents(), 256, 32)
    for m in ("tfidf", "bm25", "dense", "hybrid"):
        idx = build_index(chunks, m)
        print(f"\n== {m}")
        for c in retrieve(q, idx, 3):
            print(f"[{c['rank']}] {c['score']:.4f} {c['chunk_id']} ({c['title']}): {c['text'][:120]!r}")
