"""Prompt construction P = f(q, C).

PROMPT_A, PROMPT_B giữ nguyên nội dung của đề (Phần B). Mọi template có chung một dòng giới hạn
độ dài câu trả lời để so sánh công bằng (chỉ khác nhau ở phần chỉ dẫn grounding / citation).
- no_rag        : Baseline 1, không có context
- A             : Prompt A của đề
- B             : Prompt B của đề (chỉ dùng context, được phép trả lời "cannot be determined")
- B_cite        : Prompt B + yêu cầu trích nguồn [n] (cấu hình mặc định của hệ thống RAG)
"""

LENGTH = "Keep the answer short (one to three sentences)."
ABSTAIN = "The answer cannot be determined from the context."

TEMPLATES = {
    "no_rag": (
        "Answer the question.\n" + LENGTH + "\n\n"
        "Question:\n{question}"
    ),
    "A": (
        "Answer the question.\n" + LENGTH + "\n\n"
        "Question:\n{question}\n\n"
        "Context:\n{context}"
    ),
    "B": (
        "Answer the question using only the provided context.\n\n"
        "If the context does not contain enough information,\n"
        "say that the answer cannot be determined from the context.\n" + LENGTH + "\n\n"
        "Question:\n{question}\n\n"
        "Context:\n{context}"
    ),
    "B_cite": (
        "Answer the question using only the provided context.\n\n"
        "If the context does not contain enough information,\n"
        "say that the answer cannot be determined from the context.\n" + LENGTH + "\n"
        "After each sentence, cite the passage(s) that support it with their number in square brackets, "
        "for example [1] or [2][3].\n\n"
        "Question:\n{question}\n\n"
        "Context:\n{context}"
    ),
}


def format_context(contexts):
    """Đánh số passage [1..K] theo đúng thứ tự retrieval, kèm id nguồn để LLM trích dẫn."""
    return "\n\n".join(f"[{i}] ({c['chunk_id']}, {c['title']})\n{c['text']}" for i, c in enumerate(contexts, 1))


def build_prompt(query, contexts, template="B_cite"):
    if template == "no_rag" or contexts is None:
        return TEMPLATES["no_rag"].format(question=query)
    return TEMPLATES[template].format(question=query, context=format_context(contexts))
