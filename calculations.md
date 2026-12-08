# Calculations

## A1. Retrieval score

Query: "How does gradient descent update the parameters?"

Xếp hạng theo cosine similarity:

| Rank | Chunk | sim(q, C) |
|---|---|---|
| 1 | C1 | 0.91 |
| 2 | C2 | 0.62 |
| 3 | C3 | 0.08 |

K = 2 nên context được retrieve là C = Top2(q, D) = {C1, C2}, đưa vào prompt theo thứ tự C1 -> C2:

[1] C1: Gradient descent updates model parameters using the gradient of the loss function.
[2] C2: Newton's method uses second-order information.

C3 bị loại. Chỉ C1 trả lời được câu hỏi, C2 là chunk cùng chủ đề tối ưu hóa nhưng không liên quan trực tiếp (distractor), nên Precision@2 = 1/2 = 0.5, Recall@2 = 1/1 = 1, RR = 1/1 = 1.

## A2. Context ordering

K = 3, sắp xếp giảm dần theo score: 0.92 > 0.88 > 0.71

Thứ tự context: C1 -> C2 -> C3 (passage [1], [2], [3] trong prompt).

Vì sao ranking vẫn ảnh hưởng đến generation dù LLM nhận cả ba chunk:

- Ranking quyết định chunk nào được vào prompt. Top-K là một ngưỡng cắt, chunk relevant xếp hạng K+1 sẽ không bao giờ tới được generator.
- Ranking quyết định vị trí của chunk trong prompt. LLM không chú ý đều mọi vị trí: thông tin ở đầu (và cuối) context được dùng nhiều hơn thông tin ở giữa (lost in the middle). Nếu evidence đúng bị xếp sau một distractor có score cao, model dễ lấy thông tin từ distractor.
- Khi context bị giới hạn độ dài (context window, chi phí token), các chunk xếp cuối là chunk bị cắt bớt trước.
- Số thứ tự [1], [2], [3] dùng cho citation đi theo ranking, nên ranking sai làm citation dễ trỏ vào nguồn không chứa evidence.
- Score gần nhau (0.92 và 0.88) không có nghĩa C1 chắc chắn đúng hơn C2. Nếu C1 là distractor và C2 là evidence, generation vẫn có thể sai dù Recall@3 = 1.
