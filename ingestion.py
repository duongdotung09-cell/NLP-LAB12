"""Document ingestion: xây dựng và nạp domain corpus.

Corpus: các bài Wikipedia tiếng Anh thuộc domain NLP / Information Retrieval / Machine Learning
(Option A + C: technical documents). Mỗi bài là một document có doc_id, title, text, metadata.

    python ingestion.py            # tải lại corpus từ Wikipedia API (chỉ cần chạy 1 lần)

Kết quả đã tải được lưu cố định trong corpus/documents.jsonl và corpus/metadata.json,
mọi thí nghiệm đọc từ file này (không phụ thuộc Wikipedia thay đổi về sau).
"""

import json
import os
import re
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(ROOT, "corpus")
DOCS_PATH = os.path.join(CORPUS_DIR, "documents.jsonl")
META_PATH = os.path.join(CORPUS_DIR, "metadata.json")
RAW_CACHE = os.path.join(ROOT, "cache", "wiki_raw")

TITLES = [
    # Information retrieval
    "Tf–idf", "Okapi BM25", "Information retrieval", "Vector space model", "Inverted index",
    "Cosine similarity", "Precision and recall", "Mean reciprocal rank", "Discounted cumulative gain",
    "Nearest neighbor search", "Hierarchical navigable small world", "Vector database",
    "Retrieval-augmented generation", "Question answering", "Latent semantic analysis",
    # Text representation
    "Bag-of-words model", "N-gram", "Word embedding", "Word2vec", "GloVe", "FastText",
    "Byte-pair encoding", "Stemming", "Lemmatization", "Stop word", "Latent Dirichlet allocation",
    # Language models / neural networks
    "Language model", "Large language model", "Recurrent neural network", "Long short-term memory",
    "Gated recurrent unit", "Attention (machine learning)", "Transformer (deep learning architecture)",
    "Seq2seq", "BERT (language model)", "GPT-2", "GPT-3", "GPT-4", "T5 (language model)",
    "Llama (language model)", "Mixture of experts", "Foundation model", "Perplexity",
    "Hallucination (artificial intelligence)", "Prompt engineering", "Fine-tuning (deep learning)",
    "Transfer learning", "Reinforcement learning from human feedback", "Knowledge distillation",
    "ChatGPT", "ELIZA",
    # Classic NLP tasks
    "Natural language processing", "Named-entity recognition", "Part-of-speech tagging",
    "Sentiment analysis", "Machine translation", "Neural machine translation", "BLEU",
    "ROUGE (metric)", "Hidden Markov model", "Viterbi algorithm", "Conditional random field",
    "Naive Bayes classifier",
    # Optimisation / training
    "Gradient descent", "Stochastic gradient descent", "Backpropagation", "Softmax function",
    "Cross-entropy", "Overfitting", "Dropout (neural networks)", "Vanishing gradient problem",
    "Residual neural network",
]

DROP_SECTIONS = {"see also", "references", "external links", "further reading", "notes",
                 "bibliography", "citations", "sources", "footnotes", "notes and references"}

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "nlp-course-lab12-rag/1.0 (educational script)"}


def _strip_math(text):
    """Bỏ các khối LaTeX {\\displaystyle ...} (plaintext extract của Wikipedia giữ cả bản unicode lẫn LaTeX)."""
    out, i = [], 0
    while True:
        j = text.find("{\\displaystyle", i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        depth, k = 0, j
        while k < len(text):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        i = k + 1
    return "".join(out)


def clean_text(raw):
    """Plaintext extract -> text sạch: bỏ LaTeX, bỏ section References/See also..., heading thành dòng riêng."""
    text = _strip_math(raw)
    lines, skip_level = [], None
    for line in text.split("\n"):
        m = re.match(r"^(=+)\s*(.*?)\s*=+$", line.strip())
        if m:
            level, name = len(m.group(1)), m.group(2)
            if skip_level is not None and level > skip_level:
                continue
            skip_level = level if name.lower() in DROP_SECTIONS else None
            if skip_level is None:
                lines.append("")
                lines.append(name)
            continue
        if skip_level is not None:
            continue
        line = re.sub(r"[ \t ]+", " ", line).strip()
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r" +([,.;:])", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_article(title):
    params = {"action": "query", "prop": "extracts|revisions|info", "explaintext": 1, "exsectionformat": "wiki",
              "rvprop": "ids|timestamp", "inprop": "url", "redirects": 1, "titles": title,
              "format": "json", "formatversion": 2}
    cache = os.path.join(RAW_CACHE, re.sub(r"[^\w]+", "_", title) + ".json")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers=HEADERS)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                page = json.load(resp)["query"]["pages"][0]
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == 7:
                raise
            time.sleep(10 * (attempt + 1))  # bị giới hạn tốc độ / mất kết nối -> chờ rồi thử lại
    art = {"title": page["title"], "raw": page["extract"], "url": page["fullurl"],
           "revision_id": page["revisions"][0]["revid"], "timestamp": page["revisions"][0]["timestamp"]}
    os.makedirs(RAW_CACHE, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(art, f, ensure_ascii=False)
    time.sleep(2)
    return art


def build_corpus(titles=TITLES):
    os.makedirs(CORPUS_DIR, exist_ok=True)
    docs = []
    for i, title in enumerate(titles, 1):
        art = fetch_article(title)
        text = clean_text(art["raw"])
        docs.append({"doc_id": f"doc{i:02d}", "title": art["title"], "text": text,
                     "metadata": {"source": "Wikipedia", "url": art["url"], "revision_id": art["revision_id"],
                                  "revision_timestamp": art["timestamp"], "n_words": len(text.split())}})
        print(f"{docs[-1]['doc_id']}  {art['title']:<45} {len(text.split()):>6} words", flush=True)
    with open(DOCS_PATH, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    n_words = [d["metadata"]["n_words"] for d in docs]
    meta = {
        "name": "NLP-Wiki: Wikipedia articles on NLP, information retrieval and machine learning",
        "source": "English Wikipedia (MediaWiki API, plaintext extracts)",
        "license": "CC BY-SA 4.0",
        "retrieved_at": time.strftime("%Y-%m-%d"),
        "n_documents": len(docs),
        "n_words_total": sum(n_words),
        "n_words_min": min(n_words), "n_words_max": max(n_words),
        "n_words_mean": round(sum(n_words) / len(n_words), 1),
        "cleaning": ["removed {\\displaystyle ...} LaTeX blocks",
                     "removed sections: " + ", ".join(sorted(DROP_SECTIONS)),
                     "section headings kept as standalone lines"],
        "fields": {"doc_id": "docNN", "title": "article title", "text": "cleaned plain text",
                   "metadata": "url, revision_id, revision_timestamp, n_words"},
        "documents": [{"doc_id": d["doc_id"], "title": d["title"], **d["metadata"]} for d in docs],
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return docs


def load_documents(path=DOCS_PATH):
    """Đọc corpus: list[dict(doc_id, title, text, metadata)]."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    docs = build_corpus()
    print(f"{len(docs)} documents, {sum(len(d['text'].split()) for d in docs)} words")
