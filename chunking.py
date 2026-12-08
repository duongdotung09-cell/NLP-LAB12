"""Chunking theo token (tokenizer của embedding model), cửa sổ trượt có overlap.

chunk_size, overlap tính bằng token WordPiece của BAAI/bge-small-en-v1.5, nên chunk 512 token
vẫn nằm trong giới hạn 512 token của encoder. Ranh giới chunk được dời về đầu từ gần nhất
để không cắt đôi một từ. Chunk giữ offset ký tự trong document gốc (start_char, end_char)
để ánh xạ evidence của gold question sang chunk ở mọi chunk size.
"""

from functools import lru_cache

DEFAULT_TOKENIZER = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=2)
def get_tokenizer(name=DEFAULT_TOKENIZER):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.model_max_length = 10**9  # chỉ dùng để đếm/cắt token, tắt cảnh báo độ dài
    return tok


def _word_starts(text, offsets):
    """True nếu token i bắt đầu một từ mới (không phải mảnh ##subword dính liền token trước)."""
    starts = []
    for i, (s, _) in enumerate(offsets):
        starts.append(i == 0 or s > offsets[i - 1][1] or not text[s].isalnum() or not text[s - 1].isalnum())
    return starts


def chunk_document(doc, chunk_size=256, overlap=32, tokenizer=None):
    tok = tokenizer or get_tokenizer()
    text = doc["text"]
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    starts = _word_starts(text, offsets)
    n, chunks, i = len(offsets), [], 0
    while i < n:
        j = min(i + chunk_size, n)
        if j < n:  # lùi điểm cắt về đầu từ để không cắt giữa từ
            jj = j
            while jj > i + chunk_size // 2 and not starts[jj]:
                jj -= 1
            j = jj
        start_char, end_char = offsets[i][0], offsets[j - 1][1]
        chunks.append({
            "chunk_id": f"{doc['doc_id']}_chunk{len(chunks):02d}",
            "doc_id": doc["doc_id"], "title": doc["title"],
            "text": text[start_char:end_char].strip(),
            "start_char": start_char, "end_char": end_char, "n_tokens": j - i,
        })
        if j >= n:
            break
        nxt = max(j - overlap, i + 1)
        while nxt < j and not starts[nxt]:  # chunk tiếp theo cũng bắt đầu ở đầu từ
            nxt += 1
        i = nxt
    return chunks


def chunk_documents(docs, chunk_size=256, overlap=32, tokenizer=None):
    tok = tokenizer or get_tokenizer()
    out = []
    for d in docs:
        out.extend(chunk_document(d, chunk_size, overlap, tok))
    return out


def evidence_chunks(chunks, doc_text_by_id, doc_id, evidence, min_cover=0.5):
    """Chunk của doc_id chứa evidence: phủ ít nhất `min_cover` số ký tự của evidence span.

    Nếu không chunk nào đạt ngưỡng (evidence bị cắt ngang hai chunk), lấy chunk phủ nhiều nhất.
    """
    text = doc_text_by_id[doc_id]
    s = text.find(evidence)
    if s < 0:
        raise ValueError(f"evidence not found in {doc_id}: {evidence[:60]}")
    e = s + len(evidence)
    cover = [(min(e, c["end_char"]) - max(s, c["start_char"]), c["chunk_id"]) for c in chunks if c["doc_id"] == doc_id]
    hits = [cid for ov, cid in cover if ov >= min_cover * len(evidence)]
    return hits or [max(cover)[1]]


if __name__ == "__main__":
    from ingestion import load_documents

    docs = load_documents()
    for size in (128, 256, 512):
        ch = chunk_documents(docs, size, 32)
        print(f"chunk_size={size}: {len(ch)} chunks, mean tokens={sum(c['n_tokens'] for c in ch) / len(ch):.1f}")
    print(ch[0]["chunk_id"], ch[0]["text"][:300])
