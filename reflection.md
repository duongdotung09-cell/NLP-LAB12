# Reflection

Số liệu trích từ answer_results.csv và retrieval_results.csv (40 câu, 35 answerable, 5 unanswerable). Với 40 câu, chênh lệch 1 câu là 0.025, nên các khác biệt nhỏ hơn khoảng 0.05 không đủ để kết luận phương pháp nào tốt hơn.

## Q1. Điều gì trong LAB 11 trở thành thành phần của LAB 12?

Toàn bộ phần retrieval của LAB 11 trở thành bước đầu của pipeline RAG: chia document, TF-IDF, BM25, dense bi-encoder (bge-small-en-v1.5 + FAISS), hybrid RRF và các metric Recall@K, MRR, nDCG. Khác biệt là ở LAB 12 output của retriever không còn là sản phẩm cuối mà là input của prompt, nên đơn vị retrieve là chunk (vừa context window) thay vì cả document, và chất lượng retrieval được đo lại bằng chất lượng answer. Ví dụ ở LAB 11 chỉ cần doc35 (BERT) lên Top-5 là coi như đúng, còn ở LAB 12 câu Q20 vẫn sai dù 3/5 chunk thuộc doc35, vì chunk chứa "15%" không nằm trong Top-5.

## Q2. Retrieval tốt có đảm bảo RAG tốt không?

Không. Kết quả cho thấy hai loại metric không đi cùng nhau:
- Hybrid có Recall@5 cao nhất (0.929) nhưng accuracy 0.825, thấp hơn BM25 (Recall@5 0.900, accuracy 0.875) và Dense (0.871, 0.850). TF-IDF và Dense cùng Recall@5 = 0.871 nhưng accuracy 0.825 và 0.850.
- Với Full RAG, có câu gold evidence nằm trong context mà answer vẫn sai (Q06, Q22, Q33, Q35), và có câu gold chunk không được retrieve mà answer vẫn đúng (Q10, Q34, vì chunk khác cũng chứa đáp án hoặc model đã biết sẵn).
- Thí nghiệm distractor giữ Recall = 1 cho mọi câu nhưng accuracy chỉ 0.839 - 0.903.

Retrieval tốt là điều kiện cần (khi evidence không có trong context, Prompt B chỉ có thể từ chối hoặc đoán), nhưng không đủ: answer còn phụ thuộc vào việc generator đọc đúng câu, chọn đúng con số và kết hợp đúng nhiều mảnh thông tin.

## Q3. Điều gì xảy ra khi đưa quá nhiều context vào LLM?

Trong thí nghiệm này, đưa nhiều context hơn không làm accuracy giảm rõ rệt (K = 5 và K = 10 cùng accuracy 0.850, distractor 1+3 là 0.903 và 1+9 là 0.871), vì Qwen2.5 có context window 32K và 2.700 token vẫn còn ngắn. Tuy vậy có các tác động khác:
- Tỉ lệ trích dẫn giảm mạnh: citation rate 0.40 (K = 1), 0.30 (K = 5), 0.125 (K = 10); citation accuracy ở distractor giảm từ 0.529 (1+1) xuống 0.250 (1+9). Context càng dài thì model càng ít chỉ ra được nguồn đúng.
- Câu unanswerable bị trả lời bừa nhiều hơn: accuracy unanswerable 0.6 ở K = 5 giảm còn 0.4 ở K = 10 và chunk 512. Context dài, cùng chủ đề làm model tin rằng câu trả lời có ở đâu đó.
- Có câu đúng ở context ngắn nhưng sai ở context dài: Q02 trả lời đúng Karen Spärck Jones 1972 với 1 relevant + 1 distractor, nhưng với 9 distractor lại trả lời Salton, Wong và Yang (từ một chunk về vector space model).
- Chi phí tăng tuyến tính: prompt trung bình 363 token (K = 1) lên 2.752 token (K = 10). Trên GPU T4 latency chỉ tăng từ 1.7 s lên 1.86 s vì prefill rất nhanh, nhưng với API tính tiền theo token thì chi phí tăng khoảng 7.5 lần.

## Q4. RAG giải quyết được vấn đề nào của LLM?

- Thiếu kiến thức cụ thể: no-RAG đúng 17/40 (0.425), RAG đúng 34/40 (0.850). 19 câu no-RAG sai mà RAG đúng, phần lớn là fact và numerical mà model 1.5B không nhớ (năm idf ra đời, Philip Gage 1994, context window 2.048 token của GPT-3, ngày phát hành GPT-4).
- Hallucination khi không biết: no-RAG trả lời bịa cả 5 câu unanswerable (ví dụ "GPT-3 has 124 transformer layers", "learning rate 5e-06"), RAG với prompt grounding từ chối đúng 3/5.
- Khả năng kiểm chứng: mỗi answer đi kèm chunk đã dùng và citation, người dùng đọc lại được evidence. Unsupported claim rate giảm từ 1.0 (no-RAG, không có evidence nào) xuống 0.243.
- Cập nhật kiến thức: muốn thêm thông tin mới chỉ cần thêm document vào index, không cần train lại model.

## Q5. RAG không giải quyết được vấn đề nào?

- Lỗi của generator: khi evidence đã nằm trong context model vẫn có thể chọn sai thông tin (Q06 chọn phạm vi [-1, 1] thay vì [0, 1], Q22 chọn 774 million thay vì 1.5 billion) hoặc suy luận sai (Q33 tính 1994 - 1968 = 10, Q35 so sánh ngược 2013 và 2014).
- Retrieval failure: nếu evidence không vào Top-K thì prompt không cứu được. RAG còn có thể làm hỏng câu model vốn biết: có 2 câu no-RAG đúng nhưng RAG sai (Q20, Q22), vì chunk cùng chủ đề có con số khác kéo model đi sai.
- Hallucination không biến mất: 2/5 câu unanswerable vẫn bị trả lời bừa, và có câu đúng nhưng chứa chi tiết không có evidence (Q32 "October 2017").
- Citation không đảm bảo đúng: chỉ 12/35 answer có trích dẫn, và trong 24 passage được trích chỉ 10 passage chứa gold evidence.
- Câu hỏi cần kết hợp nhiều nguồn (multi-hop) vẫn khó vì một lần retrieval với một query thường chỉ lấy được một nửa evidence.

## Q6. Nếu hệ thống trả lời sai, làm thế nào xác định lỗi nằm ở retriever hay generator?

Tách hai bước và kiểm tra theo thứ tự:
1. Xem Top-K chunk có chứa evidence không (gold_in_context trong results.csv). Nếu không, lỗi nằm ở retriever (retrieval failure). Cần kiểm tra cả chunk khác ngoài gold, vì đáp án có thể xuất hiện ở nhiều chỗ (Q22: gold là doc36_chunk07 nhưng doc36_chunk06 cũng chứa 1.5 billion).
2. Nếu evidence có trong context, đưa trực tiếp gold chunk vào prompt (như thí nghiệm distractor, Recall = 1). Nếu answer vẫn sai thì lỗi ở generator; nếu đúng khi chỉ có gold chunk nhưng sai khi có nhiều chunk thì lỗi do noise hoặc thứ tự context.
3. Nếu evidence chỉ có một phần (multi-hop, chunk cắt giữa câu như Q33) thì là context failure hoặc multi-hop failure.
4. Đối chiếu với no-RAG: nếu no-RAG đúng mà RAG sai thì retrieval đã đưa vào thông tin gây nhiễu (Q20, Q22).
5. Kiểm tra từng claim của answer với chunk được trích dẫn để phát hiện hallucination ngay cả khi đáp án cuối cùng đúng (Q32).

Cũng cần kiểm tra chính bộ chấm: Q35 sai nhưng được keyword matching chấm là đúng.

## Q7. Nếu triển khai RAG thật cho một tổ chức, ưu tiên accuracy, latency, cost, explainability, freshness như thế nào?

Thứ tự phụ thuộc vào domain, với tài liệu nội bộ (quy định, tài liệu kỹ thuật) tôi ưu tiên: accuracy và explainability trước, freshness tiếp theo, rồi đến cost và latency.
- Accuracy và explainability đi cùng nhau: câu trả lời sai về quy định gây hại hơn câu trả lời chậm. Hệ thống phải hiển thị nguồn để người dùng tự kiểm tra, và nên từ chối khi không đủ evidence (Prompt B: accuracy unanswerable 0.6 so với 0.2 của Prompt A). Trade-off: từ chối nhiều hơn thì đôi khi bỏ lỡ câu model trả lời được (abstain rate của Prompt B là 0.10 so với 0.025 của Prompt A).
- Freshness: tài liệu nội bộ thay đổi thường xuyên. RAG có lợi thế là chỉ cần re-index, nhưng cần pipeline cập nhật index tự động và ghi version (như revision_id trong metadata.json) để biết answer dựa trên bản nào.
- Cost và latency: K = 5 thay vì K = 10 giữ nguyên accuracy (0.850) nhưng giảm một nửa số token, và BM25 (1.4 ms) nhanh hơn dense (11 ms) mà accuracy không kém. Chi phí chủ yếu nằm ở generation (khoảng 1.7 s, so với 1-15 ms của retrieval), nên tối ưu số token context hiệu quả hơn tối ưu retriever.
- Với chatbot hỗ trợ khách hàng thì latency quan trọng hơn (người dùng chờ trực tiếp), có thể chọn K nhỏ và model nhỏ, chấp nhận accuracy thấp hơn nhưng phải có cơ chế chuyển cho người thật khi model từ chối.

Không có một cấu hình tối ưu cho cả năm tiêu chí: tăng K và dùng model lớn tăng accuracy nhưng tăng cost và latency, bắt citation tăng explainability nhưng model nhỏ chỉ trích dẫn được 30% câu. Cần đo trên gold set của chính tổ chức trước khi chọn.
