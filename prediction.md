# Prediction

Các dự đoán dưới đây được ghi trước khi chạy thực nghiệm (hệ thống: Qwen2.5-1.5B-Instruct, Dense bge-small-en-v1.5, corpus 72 bài Wikipedia về NLP/IR/ML). Phần kiểm chứng ở cuối file được bổ sung sau khi có kết quả.

## Phần B - Prompt A và Prompt B

1. Prompt nào ít hallucinate hơn: Prompt B. Prompt B buộc model chỉ dùng context và cho phép trả lời "cannot be determined", còn Prompt A không cấm model trộn kiến thức tham số (parametric knowledge) vào câu trả lời, nên khi context thiếu thông tin model sẽ tự điền.

2. Trường hợp hai prompt cho kết quả khác nhau:
- Context không chứa câu trả lời (câu hỏi unanswerable hoặc retrieval failure): Prompt B từ chối trả lời, Prompt A vẫn trả lời từ trí nhớ của model (có thể đúng nếu model biết, có thể bịa).
- Context mâu thuẫn hoặc khác với kiến thức của model (ví dụ số liệu mới hơn): Prompt B bám theo context, Prompt A có thể dùng kiến thức cũ.
- Khi context chứa rõ ràng câu trả lời, hai prompt cho kết quả gần như giống nhau.

3. Prompt không sửa được retrieval failure. Nếu evidence không nằm trong Top-K thì Prompt B tốt nhất cũng chỉ từ chối trả lời (an toàn hơn nhưng vẫn không đúng), còn Prompt A nếu trả lời đúng là nhờ trí nhớ của model chứ không nhờ context, nên câu trả lời không được grounding. Prompt chỉ thay đổi cách model xử lý context sai, không biến context sai thành context đúng.

## Phần C - Prediction trước khi chạy

### Prediction 1 - RAG có luôn tốt hơn LLM không có retrieval?

Không. Trên corpus này RAG sẽ có accuracy trung bình cao hơn rõ rệt vì model 1.5B không nhớ được các chi tiết cụ thể (năm, tác giả, số tham số, giá trị tham số mặc định). Tuy nhiên sẽ có một nhóm câu "LLM đúng, RAG sai": câu hỏi kiến thức phổ thông mà model đã biết nhưng retriever trả về chunk sai, hoặc prompt grounding làm model từ chối trả lời khi context thiếu. Dự đoán: accuracy RAG khoảng 0.6-0.75, no-RAG khoảng 0.25-0.4.

### Prediction 2 - Retrieval trả về các chunks không liên quan

Câu trả lời có thể tệ hơn. Với prompt grounding, model sẽ từ chối trả lời những câu mà nó vốn trả lời đúng được khi không có context, hoặc tệ hơn là lấy một chi tiết sai trong chunk không liên quan nhưng cùng chủ đề (ví dụ hỏi năm ra đời của GPT-3 nhưng context nói về GPT-2). Câu trả lời tốt hơn là không thể vì context không thêm thông tin đúng nào.

### Prediction 3 - Tăng K: 1 -> 3 -> 5 -> 10

Không nhất thiết tăng. Recall@K chắc chắn tăng (không giảm) theo K, nhưng answer accuracy dự đoán tăng mạnh từ K = 1 lên K = 3, gần như bão hòa ở K = 5 và có thể giảm nhẹ ở K = 10 vì context dài khoảng 2.500-3.000 token với 90% là nhiễu, model nhỏ dễ bị phân tán. Faithfulness dự đoán giảm khi K lớn, còn latency tăng gần tuyến tính theo độ dài context.

### Prediction 4 - Chunk quá nhỏ

- Retrieval dễ hơn theo nghĩa xếp hạng chính xác hơn: chunk nhỏ chỉ nói về một ý nên embedding tập trung, chunk chứa evidence dễ lên hạng 1 (MRR cao).
- Context ít đầy đủ hơn: câu trả lời có thể bị cắt sang chunk kế bên, chunk mất chủ ngữ hoặc định nghĩa ở câu trước (đại từ "it", "this model"), và Top-5 chunk nhỏ chỉ có khoảng 600 token nên các câu hỏi cần nhiều câu (procedural, comparison) bị thiếu thông tin.

### Prediction 5 - Chunk quá lớn

- Có, mỗi chunk bao phủ nhiều nội dung hơn nên khả năng evidence nằm trong Top-K tăng, đặc biệt với câu hỏi cần nhiều câu liền nhau. Nhưng embedding một đoạn dài nhiều chủ đề bị trung bình hóa nên xếp hạng kém chính xác hơn với câu hỏi về một chi tiết nhỏ.
- Có, context noise tăng: 5 chunk x 512 token phần lớn là nội dung không liên quan, prompt dài hơn, latency và chi phí token tăng, model nhỏ dễ chọn nhầm chi tiết.

## Kiểm chứng sau thực nghiệm

Phần này viết sau khi chạy evaluation.ipynb, không sửa các dự đoán ở trên. Số liệu từ answer_results.csv và retrieval_results.csv (40 câu).

Phần B:
1. Đúng. Prompt B từ chối đúng 3/5 câu unanswerable, Prompt A chỉ 1/5 (Prompt A bịa tên tác giả HNSW "Jon Kleinberg" ở Q36 và vocabulary "1 million words" ở Q39).
2. Đúng một phần. Hai prompt khác nhau ở 5 câu: Q36, Q39 (unanswerable, B từ chối, A bịa) và Q22 (context có cả 774 million và 1.5 billion, A đúng từ kiến thức tham số, B sai). Ngoài ra Q30, Q33 khác nhau nhưng không do grounding: ở Q30 Prompt B bỏ mất ý dữ liệu ranking từ human annotators, ở Q33 Prompt B tính đúng 26 năm còn Prompt A (và B_cite) tính sai.
3. Đúng. Với Q20 evidence không có trong Top-5, cả Prompt A, B và B_cite đều không cho câu trả lời có grounding.

Prediction 1: đúng về chiều, sai về độ lớn. RAG đúng 0.850, no-RAG 0.425 (dự đoán 0.6-0.75 và 0.25-0.4). Nhóm "A correct, B wrong" có 2 câu (Q20, Q22) như dự đoán.

Prediction 2: đúng. Chunk cùng chủ đề có con số khác làm model trả lời sai câu nó vốn biết (Q20: 80% thay vì 15%, Q22: 774 million thay vì 1.5 billion). Ở thí nghiệm distractor, Q02 đúng với 1 distractor nhưng sai với 9 distractor.

Prediction 3: đúng một phần. Recall@K tăng 0.600, 0.871, 0.871, 0.943; accuracy 0.675, 0.775, 0.850, 0.850, tức bão hòa từ K = 5 nhưng không giảm ở K = 10. Dự đoán faithfulness giảm là sai: faithfulness tăng 0.543, 0.711, 0.757, 0.816. Dự đoán latency tăng tuyến tính chỉ đúng với số token (363 lên 2.752); trên GPU latency gần như không đổi (1.81 s, 1.74 s, 1.71 s, 1.86 s). Ảnh hưởng thật của K lớn là citation rate giảm (0.40 xuống 0.125) và câu unanswerable bị trả lời bừa nhiều hơn (0.6 xuống 0.4).

Prediction 4: sai về retrieval, đúng về context. Chunk 128 có MRR thấp nhất (0.606 so với 0.773 và 0.895) chứ không cao hơn; Recall@5 cũng thấp nhất (0.771). Context ít đầy đủ hơn: accuracy 0.775, evidence support 0.650 là thấp nhất trong 3 kích thước.

Prediction 5: đúng về retrieval, đúng một phần về noise. Chunk 512 có Recall@5 0.986 và MRR 0.895, cao nhất. Prompt dài 2.504 token (gấp 1.8 lần chunk 256) và câu unanswerable bị trả lời bừa nhiều hơn (0.4 so với 0.6), nhưng accuracy tổng (0.875) không giảm. Trên corpus Wikipedia với câu hỏi một câu evidence, noise của chunk lớn ít gây hại hơn dự đoán.
