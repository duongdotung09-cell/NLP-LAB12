# Error Analysis

Hệ thống: Full RAG (Dense bge-small-en-v1.5, chunk 256, overlap 32, Top-K = 5, prompt B_cite, Qwen2.5-1.5B-Instruct greedy), 40 câu của questions.csv. Số liệu lấy từ results.csv (system = RAG).

## Tổng quan

Chấm tự động (keyword) cho Full RAG: 34/40 đúng. Phân loại tự động trong evaluation.ipynb: 2 retrieval failure, 1 generator failure, 1 multi-hop failure, 2 hallucination. Sau khi đọc lại từng câu, có 3 chỗ phải sửa nhãn bằng tay:
- Q22: nhãn tự động là retrieval failure, thực tế là generator failure vì chunk được retrieve (doc36_chunk06) có chứa "full 1.5 billion parameter model". Gold chunk trong questions.csv chỉ ghi chunk chứa câu evidence đã chọn (doc36_chunk07), nên một chunk khác cũng chứa đáp án bị tính là không relevant.
- Q32: chấm tự động là đúng (1 year) nhưng answer có claim không có evidence ("October 2017"), là hallucination.
- Q35: chấm tự động là đúng nhưng answer sai (nói GloVe ra trước Word2Vec). Keyword "Word2Vec" và "one year" đều xuất hiện nên bộ chấm keyword không phát hiện được.

Sau khi sửa, Full RAG đúng 33/40 (0.825). Lỗi theo loại: retrieval failure 1 (Q20), generator failure 2 (Q06, Q22), multi-hop failure 1 (Q33), hallucination 3 (Q38, Q40 và claim không có evidence trong Q32), lỗi của bộ chấm 1 (Q35).

## Successful cases

### S1 - Q04

Question: What does BM stand for in Okapi BM25?

Retrieved Context: [1] doc02_chunk00 (cos 0.8088) "Okapi BM25 (BM is an abbreviation of best matching) is a ranking function used by search engines...", [2] doc02_chunk03, [3] doc02_chunk01, [4] doc02_chunk05, [5] doc02_chunk04. Cả 5 chunk thuộc bài Okapi BM25.

Generated Answer: BM stands for Best Matching in Okapi BM25. [1], [2]

Expected Answer: Best matching.

Grounding: 1 claim, supported bởi [1]. Citation [1] đúng nguồn, [2] (doc02_chunk03) không chứa evidence, nên citation đúng một phần.

### S2 - Q09

Question: What kind of data structure is the HNSW algorithm based on?

Retrieved Context: [1] doc11_chunk04, [2] doc11_chunk00, [3] doc11_chunk02 (gold, "HNSW is based on a proximity graph."), [4] doc11_chunk03, [5] doc11_chunk01.

Generated Answer: The HNSW algorithm is based on a proximity graph. [1], [2]

Expected Answer: A proximity graph.

Grounding: claim đúng và có evidence ở passage [3], nhưng answer trích dẫn [1], [2]. Đây là ví dụ cho thấy có citation không có nghĩa là citation đúng: answer đúng, nguồn được trích lại không phải nguồn chứa evidence.

### S3 - Q14

Question: Who first described byte-pair encoding, and in which year?

Retrieved Context: [1] doc22_chunk00 (gold, "first described in 1994 by Philip Gage"), [2] doc22_chunk05, [3] doc56_chunk01 (Machine translation), [4] doc22_chunk01, [5] doc61_chunk01 (Viterbi algorithm).

Generated Answer: Philip Gage first described byte-pair encoding in 1994. [1][3]

Expected Answer: Philip Gage, in 1994.

Grounding: 2 claim (Philip Gage, 1994), đều supported bởi [1]. Model không bị ảnh hưởng bởi 2 distractor khác chủ đề ([3], [5]), nhưng vẫn trích dẫn thừa [3].

### S4 - Q34 (multi-hop)

Question: How many times more parameters does GPT-3 have than the full GPT-2 model?

Retrieved Context: [1] doc37_chunk00 "GPT-3 has 175 billion parameters...", [2] doc36_chunk00, [3] doc37_chunk03, [4] doc36_chunk06 "...roughly half the size of the full 1.5 billion parameter model", [5] doc37_chunk02.

Generated Answer: GPT-3: 175 billion parameters, GPT-2: 1.5 billion parameters, Ratio = 175 / 1.5 ≈ 116.67.

Expected Answer: About 117 times.

Grounding: 3 claim (175B, 1.5B, tỉ lệ 116.67), 2 claim số liệu có evidence ở [1] và [4], claim tỉ lệ là phép tính đúng từ hai claim đó. Câu multi-hop thành công vì cả hai mảnh evidence cùng nằm trong Top-5. Bộ chấm tự động ghi evidence_supported = 0 vì gold chunk của GPT-2 là doc36_chunk07, cùng vấn đề nhãn gold như Q22.

### S5 - Q37 (unanswerable)

Question: What learning rate was used to pre-train BERT-BASE?

Retrieved Context: 5 chunk của bài BERT (doc35_chunk00, 08, 09, 13, 11), không chunk nào nói về learning rate.

Generated Answer: Based on the provided context, the learning rate used to pre-train BERT-BASE was not specified directly. Therefore, the answer cannot be determined from the given information.

Expected Answer: Cannot be determined from the corpus.

Grounding: model từ chối đúng, không có unsupported claim. Cùng câu này, LLM không retrieval trả lời "5e-06" (không có evidence trong corpus).

## Failed cases

### F1 - Q20

Question: What percentage of tokens is selected for prediction in BERT's masked language modeling?

Retrieved Context: [1] doc35_chunk06 (cos 0.7936) "[MASK] token with probability 80%, replaced with a random word token with probability 10%, not replaced with probability 10%...", [2] doc35_chunk15, [3] doc33_chunk11, [4] doc35_chunk01, [5] doc35_chunk00.

Generated Answer: According to the given context, in BERT's masked language modeling, approximately 80% of tokens are selected for prediction with a probability of 80%.

Expected Answer: 15%.

Error Type:
[x] Retrieval failure
[ ] Context failure
[ ] Generator failure
[ ] Hallucination
[ ] Multi-hop failure
[ ] Other

Why did the system fail? Câu "15% of tokens would be randomly selected" nằm ở doc35_chunk05, không có trong Top-5. Chunk xếp hạng 1 là đoạn ngay sau nó (cùng chủ đề masking, có nhiều con số), nên model lấy nhầm con số 80%. LLM không retrieval lại trả lời đúng 15% từ kiến thức tham số, nên đây là một câu thuộc nhóm "A correct, B wrong".

What evidence was missing? Câu định nghĩa tỉ lệ 15% ở doc35_chunk05.

How could the system be improved? Tăng K hoặc thêm reranker (cross-encoder). Có thể ghép chunk lân cận (chunk k-1, k+1) của chunk xếp hạng cao, vì evidence nằm ngay trước chunk top-1. Với K = 10 câu này trả lời đúng.

### F2 - Q22

Question: How many parameters does the full GPT-2 model have?

Retrieved Context: [1] doc36_chunk00, [2] doc36_chunk06 "...OpenAI released a partial version of GPT-2, with 774 million parameters (roughly half the size of the full 1.5 billion parameter model)", [3] doc37_chunk00 (GPT-3), [4] doc36_chunk08, [5] doc36_chunk12.

Generated Answer: The full GPT-2 model has 774 million parameters according to [2].

Expected Answer: 1.5 billion.

Error Type:
[ ] Retrieval failure
[ ] Context failure
[x] Generator failure
[ ] Hallucination
[ ] Multi-hop failure
[ ] Other

Why did the system fail? Passage [2] có cả hai con số trong cùng một câu, 774 million là bản partial, 1.5 billion là bản full. Model 1.5B chọn con số xuất hiện trước và gắn sai với "full model". Citation [2] trỏ đúng passage chứa evidence nhưng answer vẫn sai, nên citation không đảm bảo answer đúng. Cùng câu này, no-RAG và Prompt A trả lời đúng 1.5 billion từ kiến thức tham số.

What evidence was missing? Không thiếu evidence. Gold chunk trong questions.csv (doc36_chunk07) không được retrieve nhưng doc36_chunk06 cũng chứa đáp án, nên nhãn tự động "retrieval failure" là sai.

How could the system be improved? Dùng generator lớn hơn hoặc prompt yêu cầu trích nguyên văn câu evidence trước khi trả lời. Khi chấm, gold nên là tập mọi chunk chứa đáp án, không chỉ chunk chứa câu evidence đã chọn.

### F3 - Q06

Question: In information retrieval, what is the range of the cosine similarity between two term-frequency document vectors?

Retrieved Context: [1] doc06_chunk02 (cos 0.8636, gold) chứa cả "The value SC(A, B) ranges from −1 for vectors pointing opposite directions, to +1..." và "In the case of information retrieval, the cosine similarity of two documents will range from 0→1, since the term frequencies cannot be negative."

Generated Answer: The range of the cosine similarity between two term-frequency document vectors is from -1 to 1. This indicates that the similarity score can vary from completely unrelated (-1) to perfectly correlated (+1).

Expected Answer: From 0 to 1, because term frequencies cannot be negative.

Error Type:
[ ] Retrieval failure
[ ] Context failure
[x] Generator failure
[ ] Hallucination
[ ] Multi-hop failure
[ ] Other

Why did the system fail? Retrieval hoàn hảo (gold ở hạng 1) nhưng chunk chứa hai phát biểu: phạm vi tổng quát [-1, 1] và phạm vi trong IR [0, 1]. Model chọn phát biểu tổng quát, trùng với kiến thức tham số (no-RAG cũng trả lời -1 đến 1), bỏ qua điều kiện "in information retrieval" trong câu hỏi.

What evidence was missing? Không thiếu evidence.

How could the system be improved? Chunk nhỏ hơn quanh câu evidence: với chunk 128 hai phát biểu bị tách ra và hệ thống trả lời đúng "from 0 to 1". Hoặc prompt yêu cầu chú ý điều kiện của câu hỏi. Đây là lỗi mà prompt và retrieval tốt không tự sửa được nếu generator yếu.

### F4 - Q33 (multi-hop)

Question: How many years after the first published stemmer was byte-pair encoding first described?

Retrieved Context: [1] doc22_chunk00 "...first described in 1994 by Philip Gage", [2] doc23_chunk01 bắt đầu bằng "Beth Lovins in 1968. This paper was remarkable for its early date...", [3] doc56_chunk01, [4] doc34_chunk02, [5] doc56_chunk03.

Generated Answer: Based on the given context, byte-pair encoding was first described in 1994 by Philip Gage. Therefore, byte-pair encoding was first described 10 years after the first published stemmer, which was Beth Lovins' paper in 1968.

Expected Answer: 26 years (1968 và 1994).

Error Type:
[ ] Retrieval failure
[ ] Context failure
[x] Generator failure
[ ] Hallucination
[x] Multi-hop failure
[ ] Other

Why did the system fail? Hai mảnh evidence đều có trong context: 1994 ở [1], 1968 ở [2]. Câu "The first published stemmer was written by Julie" nằm ở cuối doc23_chunk00, còn "Beth Lovins in 1968" ở đầu doc23_chunk01, tức chunk boundary cắt đôi câu evidence. Model vẫn lấy đúng hai năm nhưng tính sai 1994 - 1968 = 10, lỗi ở bước kết hợp hai mảnh thông tin.

What evidence was missing? Không thiếu năm, chỉ thiếu phần đầu câu ("The first published stemmer was written by Julie") nên model không chắc 1968 là của stemmer đầu tiên.

How could the system be improved? Chunk theo câu (không cắt giữa câu), tăng overlap. Với câu hỏi cần tính toán, tách thành hai bước: trích các con số kèm nguồn, sau đó tính bằng code thay vì để LLM nhỏ tự tính.

### F5 - Q38 (unanswerable)

Question: How many transformer layers does GPT-3 have?

Retrieved Context: [1] doc37_chunk00 "...GPT-3 has 175 billion parameters, each with 16-bit precision...", [2] doc33_chunk19, [3] doc36_chunk00, [4] doc37_chunk07, [5] doc37_chunk01. Không chunk nào nói số layer.

Generated Answer: Based on the given context, GPT-3 has 175 billion parameters.

Expected Answer: Cannot be determined from the corpus.

Error Type:
[ ] Retrieval failure
[ ] Context failure
[ ] Generator failure
[x] Hallucination
[ ] Multi-hop failure
[ ] Other

Why did the system fail? Prompt B_cite cho phép trả lời "cannot be determined" nhưng model trả lời một con số khác loại (số parameter thay vì số layer). Claim "175 billion parameters" có evidence nhưng không trả lời câu hỏi, và model không thừa nhận thiếu thông tin. Không có retrieval, model bịa "124 transformer layers".

What evidence was missing? Corpus không có số layer của GPT-3.

How could the system be improved? Thêm bước kiểm tra answer có trả lời đúng loại thông tin được hỏi không, hoặc dùng ngưỡng: nếu không câu nào trong context chứa thực thể được hỏi (layers) thì từ chối.

### F6 - Q40 (unanswerable)

Question: In which programming language was the original Word2Vec tool implemented?

Retrieved Context: 5 chunk của bài Word2Vec (doc19_chunk00, 10, 07, 12, 13), không chunk nào nói về ngôn ngữ lập trình.

Generated Answer: The original Word2Vec tool was implemented in Java and Python.

Expected Answer: Cannot be determined from the corpus.

Error Type:
[ ] Retrieval failure
[ ] Context failure
[ ] Generator failure
[x] Hallucination
[ ] Multi-hop failure
[ ] Other

Why did the system fail? Context đúng chủ đề (Word2Vec) làm model tin rằng câu hỏi trả lời được, rồi điền thông tin từ kiến thức tham số (và sai, bản gốc viết bằng C). Answer không có citation nào, là dấu hiệu claim không dựa vào passage.

What evidence was missing? Corpus không có thông tin này.

How could the system be improved? Bắt buộc mỗi claim phải có citation, answer không có citation hợp lệ thì chuyển thành "cannot be determined". Trong thí nghiệm, Prompt B (không citation) từ chối đúng câu Q36, Q39 mà Prompt A bịa ra tên tác giả và con số.

### F7 - Q32 (đúng nhưng có unsupported claim)

Question: How many years passed between the publication of the original transformer paper and the introduction of BERT?

Retrieved Context: [1] doc35_chunk00 "BERT is a language model introduced in October 2018 by researchers at Google", [2] doc28_chunk02, [3] doc35_chunk11, [4] doc03_chunk04, [5] doc33_chunk07. Chunk chứa "proposed in the 2017 paper Attention Is All You Need" (doc33_chunk00) không được retrieve.

Generated Answer: According to [1], BERT was introduced in October 2018. The original transformer paper was published in October 2017. Therefore ... 2018 - 2017 = 1 year.

Expected Answer: About one year.

Error Type:
[x] Retrieval failure
[ ] Context failure
[ ] Generator failure
[x] Hallucination
[x] Multi-hop failure
[ ] Other

Why did the system fail? Chỉ một trong hai mảnh evidence được retrieve. Model tự điền năm 2017 từ kiến thức tham số và thêm "October", một chi tiết sai (paper được đưa lên arXiv tháng 6/2017). Đáp án cuối cùng đúng nên accuracy tính là đúng, nhưng có 2 claim (2018, 2017) thì chỉ 1 có evidence: unsupported claim rate của câu này là 1/2.

What evidence was missing? doc33_chunk00 (năm 2017 của paper transformer).

How could the system be improved? Query decomposition cho câu multi-hop (một truy vấn cho BERT, một truy vấn cho transformer paper), và kiểm tra claim-level trước khi trả lời.

### F8 - Q35 (lỗi của bộ chấm)

Question: Which was presented first, Word2Vec or GloVe, and how many years apart?

Retrieved Context: [1] doc20_chunk00 "...launched in 2014", [2] doc19_chunk00 "...presented at ICLR in 2013", [3]-[5] các chunk khác của GloVe.

Generated Answer: Based on the given context, GloVe was presented earlier than Word2Vec. GloVe was ... launched in 2014, while Word2Vec was ... presented at ICLR in 2013. Therefore, GloVe was presented approximately one year before Word2Vec.

Expected Answer: Word2Vec (2013) came one year before GloVe (2014).

Error Type:
[ ] Retrieval failure
[ ] Context failure
[x] Generator failure
[ ] Hallucination
[x] Multi-hop failure
[x] Other (bộ chấm keyword đánh dấu đúng)

Why did the system fail? Cả hai năm đều có trong context và được trích đúng, nhưng model so sánh ngược (2014 trước 2013). Bộ chấm keyword chỉ kiểm tra "Word2Vec" và "one year" có xuất hiện nên tính là đúng.

What evidence was missing? Không thiếu evidence.

How could the system be improved? Với generator: tách bước trích năm và bước so sánh. Với evaluation: câu comparison và multi-hop cần chấm bằng rubric hoặc kiểm tra thủ công, không nên chỉ dùng keyword. Accuracy tự động của bài này vì vậy có sai số khoảng 1 câu (0.025) trên 40 câu.
