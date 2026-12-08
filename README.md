# LAB 12 - Retrieval-Augmented Generation (RAG)

Pipeline RAG tách module (documents -> chunking -> embedding -> vector index -> retriever -> Top-K chunks -> prompt + context -> LLM -> answer + sources) trên corpus 72 bài Wikipedia về NLP, IR và ML, đánh giá trên gold set 40 câu.

## Cấu trúc

| File                   | Nội dung                                                                                                                                      |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| calculations.md        | Phần A: A1 (retrieval score, K = 2), A2 (context ordering)                                                                                    |
| prediction.md          | Phần B (Prompt A và B) và Phần C (5 prediction), ghi trước thực nghiệm, cuối file có mục kiểm chứng                               |
| corpus/documents.jsonl | 72 document: doc_id, title, text, metadata (url, revision_id, n_words)                                                                         |
| corpus/metadata.json   | Mô tả corpus, nguồn, license, quy tắc làm sạch                                                                                           |
| ingestion.py           | Tải bài từ Wikipedia API, làm sạch (bỏ LaTeX, bỏ References / See also...), load_documents                                              |
| chunking.py            | chunk_documents theo token của tokenizer bge (128 / 256 / 512, overlap 32), không cắt giữa từ; evidence_chunks ánh xạ evidence -> chunk |
| retrieval.py           | embed_documents, build_index, retrieve: TF-IDF, BM25, Dense (bge-small-en-v1.5 + FAISS IndexFlatIP), Hybrid (RRF)                              |
| prompt.py              | Template no_rag, A, B (giữ đúng nội dung đề), B_cite (B + yêu cầu trích nguồn [n]); build_prompt                                     |
| generation.py          | generate_answer bằng Qwen2.5-1.5B-Instruct, greedy, cache kết quả kèm latency và số token                                                |
| rag.py                 | RAGPipeline, hàm rag(query) theo khung đề, CLI hiển thị chunks, scores, prompt, answer, sources, latency                                  |
| rag_pipeline.ipynb     | Chạy từng bước của pipeline và mini RAG application (Phần D, E, P)                                                                      |
| evaluation.ipynb       | Toàn bộ thí nghiệm: retrieval, chunk size, Top-K, retrieval method, distractor, no-RAG vs RAG, ablation, grounding, citation, latency      |
| questions.csv          | Gold set 40 câu (cột bắt buộc của đề + evidence, answer_keywords, relevant_chunk_id cho chunk 128 và 512)                              |
| results.csv            | 573 dòng, mỗi dòng là một (câu hỏi, hệ thống), cột bắt buộc của đề + các cột phụ                                             |
| retrieval_results.csv  | Recall@1/3/5/10, RR, nDCG@10 theo từng câu cho 6 cấu hình retrieval                                                                        |
| answer_results.csv     | Tổng hợp theo hệ thống: EM, F1, accuracy, evidence support, unsupported claim rate, citation, latency                                      |
| 4 file .png            | chunk_size_analysis, topk_analysis, retrieval_comparison, latency_analysis                                                                     |
| error_analysis.md      | 5 case thành công, 8 case thất bại theo template mục 32                                                                                   |
| reflection.md          | Trả lời Q1-Q7 của mục 33                                                                                                                   |

Thư mục cache/ được sinh ra khi chạy: cache/wiki_raw (bài Wikipedia thô, khi chạy ingestion.py), cache/emb (embedding), cache/generations.jsonl (câu trả lời của LLM kèm latency, chạy lại notebook sẽ dùng lại thay vì sinh lại).

## Cách chạy

```
pip install sentence-transformers faiss-cpu rank-bm25 scikit-learn transformers torch pandas matplotlib jupyter
python ingestion.py          # chỉ cần nếu muốn tải lại corpus
python retrieval.py "What values are usually chosen for k1 and b in BM25?"
python rag.py "What is TF-IDF?"
python rag.py "Who proposed the BM25 ranking function?" --k 3 --method hybrid --show-prompt
python rag.py "What is TF-IDF?" --no-retrieval
```

generation.py có hai backend cho cùng model: hf (mặc định, transformers, float16 trên GPU nếu có, float32 trên CPU) và llamacpp (đặt LAB12_BACKEND=llamacpp, chạy llama-server với GGUF Q8_0). Toàn bộ kết quả trong bài được sinh bằng backend hf trên GPU T4 của Google Colab: chạy evaluation.ipynb rồi rag_pipeline.ipynb, tổng thời gian sinh 573 câu khoảng 16 phút. Trên CPU một câu mất khoảng 30 s nên nên dùng GPU.

## Reproducibility

```
Corpus: 72 bài Wikipedia tiếng Anh (NLP, IR, ML), 163,333 từ, revision_id lưu trong corpus/metadata.json
Chunking: theo token WordPiece của bge-small-en-v1.5, overlap 32
  chunk 128 -> 2480 chunks, chunk 256 -> 1084 chunks (mặc định), chunk 512 -> 528 chunks
Embedding: BAAI/bge-small-en-v1.5 (384 chiều, max 512 token), query có instruction của BGE
Index: FAISS IndexFlatIP (cosine), BM25 k1 = 1.5, b = 0.75, Hybrid = RRF (k = 60) của BM25 và Dense
LLM: Qwen/Qwen2.5-1.5B-Instruct, float16, greedy, max_new_tokens = 160
Full RAG: Dense + chunk 256 + Top-K = 5 + prompt B_cite
Gold set: 40 câu (15 fact, 7 numerical, 5 definition, 2 comparison, 2 procedural, 4 multi-hop, 5 unanswerable)
Hardware: Google Colab, GPU NVIDIA T4, Python 3.13
```

## Cách chấm

- Answer accuracy: câu answerable đúng khi answer chứa đủ các nhóm keyword trong answer_keywords (dấu ; là "và", dấu | là "hoặc"); câu unanswerable đúng khi model từ chối. Exact Match bằng 0 ở mọi hệ thống vì answer là câu hoàn chỉnh, nên không dùng EM để so sánh.
- evidence_supported: answer đúng và mọi evidence cần thiết có trong context. unsupported_claim: answer không từ chối nhưng không được evidence hỗ trợ.
- Bộ chấm keyword có sai số: error_analysis.md ghi lại các câu bị chấm sai (Q35 sai nhưng được chấm đúng, Q22 và Q34 bị gán nhầm retrieval failure vì một chunk khác gold cũng chứa đáp án).

## Kết quả chính

| Hệ thống                   | Recall@5     | MRR   | Accuracy | Evidence support | Unsupported claim rate |
| ---------------------------- | ------------ | ----- | -------- | ---------------- | ---------------------- |
| No retrieval                 | -            | -     | 0.425    | 0.000            | 1.000                  |
| Full RAG (Dense, 256, K = 5) | 0.871        | 0.773 | 0.850    | 0.775            | 0.243                  |
| Chunk 128                    | 0.771        | 0.606 | 0.775    | 0.650            | 0.378                  |
| Chunk 512                    | 0.986        | 0.895 | 0.875    | 0.850            | 0.158                  |
| Top-K = 1                    | 0.600 (R@1)  | -     | 0.675    | 0.525            | 0.457                  |
| Top-K = 10                   | 0.943 (R@10) | -     | 0.850    | 0.825            | 0.184                  |
| BM25                         | 0.900        | 0.667 | 0.875    | 0.800            | 0.194                  |
| Hybrid                       | 0.929        | 0.766 | 0.825    | 0.775            | 0.237                  |

No-RAG và RAG: 15 câu cả hai đúng, 2 câu chỉ no-RAG đúng, 19 câu chỉ RAG đúng, 4 câu cả hai sai. Phân tích chi tiết trong evaluation.ipynb, error_analysis.md và reflection.md.

## AI Usage

- AI-assisted code: dùng Claude Code trong phạm vi mục 31 của W12.pdf: debugging, tra cứu API (sentence-transformers, FAISS, rank_bm25, scikit-learn, transformers, Wikipedia API), giải thích lỗi runtime, boilerplate, vẽ hình, refactor. Không dùng AI cho calculation, prediction, interpretation, error analysis, kết luận thực nghiệm và individual learning check.
- What was generated:
  - ingestion.py: phần gọi Wikipedia API, lưu bài thô vào cache/wiki_raw, đọc/ghi documents.jsonl và metadata.json.
  - retrieval.py: cache embedding, khung các class TfidfIndex, BM25Index, DenseIndex (FAISS IndexFlatIP), đo thời gian retrieve, CLI.
  - generation.py: load Qwen2.5-1.5B-Instruct bằng transformers, backend llamacpp (gọi llama-server qua HTTP), cache generations.jsonl (kèm latency, số token).
  - rag.py: CLI và phần in kết quả (chunks, scores, prompt, answer, sources, latency).
  - Vòng lặp chạy các hệ thống và ghi 3 file csv, code vẽ 4 hình, định dạng bảng trong các file .md (nội dung không do AI viết).
  - Tách code từ notebook ra các module theo khung đề.
- What was modified:
  - Viết clean_text (bỏ LaTeX, References, See also...), chunk_document (chia theo token, không cắt giữa từ), evidence_chunks (ánh xạ evidence sang gold chunk, min_cover = 0.5). Phần này AI chỉ giải thích lỗi.
  - Viết các metric Recall@K (multi-hop tính theo từng evidence), MRR, nDCG@10, F1, EM, bộ chấm keyword (; là "và", | là "hoặc"), evidence_supported, unsupported_claim, kiểm tra citation và auto_error.
  - Viết Hybrid RRF (k = 60) và cách chọn hard distractor (chunk dense score cao nhưng khác document) cho Experiment 4.
  - Chọn domain, chọn 72 bài Wikipedia, soạn gold set 40 câu (evidence, answer_keywords, relevant_chunk_id), chọn cấu hình (bge-small vì nhẹ, Qwen2.5-1.5B vì chạy được trên T4, greedy, chunk 256, K = 5). Thêm prompt B_cite vì Prompt B không trích nguồn.
  - Sửa nhãn tự động của Q22, Q34, Q35 sau khi đọc lại answer và chunk.
  - Viết calculations.md, prediction.md, error_analysis.md, reflection.md, số liệu lấy theo notebook. Prediction viết trước khi chạy, phần kiểm chứng viết sau.
- What was verified:
  - A1, A2 tính tay rồi kiểm tra lại bằng Python; thử metric và bộ chấm keyword trên vài ví dụ tính tay.
  - Chunk không vượt chunk size, không bắt đầu giữa từ; câu answerable nào cũng có gold chunk ở cả 3 chunk size.
  - Các hệ thống chạy trên cùng 40 câu, cùng LLM, cùng tham số sinh; cache khớp prompt khi chạy lại.
  - Đọc lại question, context, answer của từng case trong error_analysis.md và so với nhãn code gán.
  - Chạy lại rag.py và hai notebook từ đầu đến cuối, so số liệu trong các file .md với notebook và csv.
- Giải thích pipeline: query -> retriever (embed bằng bge, lấy Top-K từ FAISS) -> chunks (K đoạn 256 token kèm doc_id, score) -> prompt (B_cite, đánh số context [1]..[K] rồi ghép câu hỏi) -> generator (Qwen2.5-1.5B, greedy) -> answer + sources (đổi [n] thành chunk_id). Trường hợp thất bại: Q20 (F1 trong error_analysis.md). Câu "15% of tokens" nằm ở doc35_chunk05 nhưng không vào Top-5, chunk top-1 là đoạn ngay sau có tỉ lệ 80/10/10 nên model trả lời nhầm 80%. Lỗi ở retriever, tăng K = 10 thì trả lời đúng.
