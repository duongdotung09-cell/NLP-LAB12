"""Generator a = G(P): Qwen2.5-1.5B-Instruct chạy local, greedy decoding.

Hai backend cho cùng một model:
- llamacpp (LAB12_BACKEND=llamacpp): bản GGUF Q8_0 chính thức của Qwen (Qwen/Qwen2.5-1.5B-Instruct-GGUF) chạy bằng
  llama-server, offload lên iGPU qua Vulkan (Intel Iris Xe), gọi endpoint /v1/chat/completions
  (chat template của model nằm trong file GGUF). Đo bằng llama-bench: prefill 335 tok/s, decode 20 tok/s,
  nhanh hơn chạy CPU khoảng 2.5 lần. Không dùng backend OpenCL vì sinh ra chuỗi "!!!!" với prompt dài.
  Đặt LAB12_DEVICE=none để chạy thuần CPU.
- hf (mặc định): transformers. Có GPU (Google Colab T4) thì chạy float16 trên CUDA,
  không có GPU thì float32 trên CPU (khoảng 30 s cho một prompt 1.500 token).
  Kết quả thí nghiệm trong bài được sinh bằng backend hf (mặc định) trên GPU T4 của Google Colab.

Greedy (temperature = 0) để kết quả tái lập được. Mỗi lần sinh được cache vào cache/generations.jsonl
theo hash(backend, model, prompt, max_new_tokens), kèm latency và số token đo ở lần sinh đầu tiên.
"""

import atexit
import hashlib
import json
import os
import subprocess
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
GEN_CACHE = os.path.join(ROOT, "cache", "generations.jsonl")
LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
GGUF_REPO, GGUF_FILE = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q8_0.gguf"
BACKEND = os.environ.get("LAB12_BACKEND", "hf")
DEVICE = os.environ.get("LAB12_DEVICE", "Vulkan0")
if BACKEND == "llamacpp":
    BACKEND_TAG = f"llamacpp-q8_0-{DEVICE}"
else:
    import torch as _torch
    HF_DEVICE = "cuda" if _torch.cuda.is_available() else "cpu"
    BACKEND_TAG = "hf-fp16-cuda" if HF_DEVICE == "cuda" else "hf-fp32"
PORT = int(os.environ.get("LAB12_PORT", "8089"))
SYSTEM = "You are a helpful assistant."
MAX_NEW_TOKENS = 160
THREADS = int(os.environ.get("LAB12_THREADS", "4"))
COOLDOWN = float(os.environ.get("LAB12_COOLDOWN", "0"))  # giây nghỉ sau mỗi lần sinh, giảm tải nhiệt cho máy

_llm = {}
_server = None
_cache = None
_lock = threading.Lock()


# ---------------------------------------------------------------- llama.cpp backend

def _post(path, payload, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _server_up():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def start_server(threads=THREADS, ctx=8192):
    """Khởi động llama-server (nếu chưa chạy) với file GGUF tải từ Hugging Face Hub."""
    global _server
    if _server_up():
        return
    from huggingface_hub import hf_hub_download
    gguf = hf_hub_download(GGUF_REPO, GGUF_FILE)
    _server = subprocess.Popen(["llama-server", "-m", gguf, "--port", str(PORT), "-t", str(threads),
                                "-c", str(ctx), "--seed", "0", "-np", "1", "--device", DEVICE,
                                "-ngl", "0" if DEVICE == "none" else "99"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    atexit.register(_server.terminate)
    for _ in range(240):
        if _server_up():
            return
        time.sleep(0.5)
    raise RuntimeError("llama-server did not start")


def _generate_llamacpp(prompt, max_new_tokens):
    start_server()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    t0 = time.perf_counter()
    r = _post("/v1/chat/completions", {"messages": messages, "max_tokens": max_new_tokens,
                                        "temperature": 0, "top_k": 1, "seed": 0, "cache_prompt": False})
    latency = (time.perf_counter() - t0) * 1000
    return (r["choices"][0]["message"]["content"].strip(), r["usage"]["prompt_tokens"],
            r["usage"]["completion_tokens"], latency)


# ---------------------------------------------------------------- transformers backend

def load_llm(name=LLM_NAME):
    if name not in _llm:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if HF_DEVICE == "cuda" else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
        except TypeError:  # transformers cũ dùng torch_dtype
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
        model.to(HF_DEVICE).eval()
        _llm[name] = (tok, model)
    return _llm[name]


def _generate_hf(prompt, max_new_tokens):
    import torch
    tok, model = load_llm()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids = {k: v.to(HF_DEVICE) for k, v in ids.items()}
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    if HF_DEVICE == "cuda":
        torch.cuda.synchronize()
    latency = (time.perf_counter() - t0) * 1000
    new = out[0, ids["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip(), int(ids["input_ids"].shape[1]), int(len(new)), latency


# ---------------------------------------------------------------- cache + API

def _key(prompt, max_new_tokens):
    return hashlib.sha1(f"{BACKEND_TAG}|{LLM_NAME}|{max_new_tokens}|{SYSTEM}|{prompt}".encode("utf-8")).hexdigest()


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.exists(GEN_CACHE):
            with open(GEN_CACHE, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:  # dòng cuối bị cắt nếu tiến trình dừng giữa lúc ghi
                            continue
                        _cache[r["key"]] = r
    return _cache


def generate(prompt, max_new_tokens=MAX_NEW_TOKENS, use_cache=True):
    """Trả về dict(answer, prompt_tokens, output_tokens, latency_ms, cached)."""
    cache = _load_cache()
    key = _key(prompt, max_new_tokens)
    if use_cache and key in cache:
        return {**cache[key], "cached": True}
    fn = _generate_llamacpp if BACKEND == "llamacpp" else _generate_hf
    answer, n_in, n_out, latency = fn(prompt, max_new_tokens)
    rec = {"key": key, "backend": BACKEND, "model": LLM_NAME, "answer": answer, "prompt_tokens": n_in,
           "output_tokens": n_out, "latency_ms": round(latency, 1)}
    with _lock:
        cache[key] = rec
        os.makedirs(os.path.dirname(GEN_CACHE), exist_ok=True)
        with open(GEN_CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {**rec, "cached": False}


def generate_answer(prompt):
    return generate(prompt)["answer"]


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "Answer the question.\n\nQuestion:\nWhat is TF-IDF?"
    r = generate(q, use_cache=False)
    print(r["answer"])
    print(f"({r['prompt_tokens']} prompt tokens, {r['output_tokens']} output tokens, {r['latency_ms']:.0f} ms)")
