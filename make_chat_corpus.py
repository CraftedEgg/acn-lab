"""生成 ChatML 格式的训练语料（给选择器训练用，覆盖对话模板分布）。"""
import re
from pathlib import Path

tk = Path(__file__).resolve().parent
corpus = (tk / "data" / "corpus.txt").read_text(encoding="utf-8")

def wrap(system, user, assistant):
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant}<|im_end|>\n")

sysp = "你是一个乐于助人的中文 AI 助手。"
parts = []

# 对话样板（先覆盖 chat 模板与常见问候/自我介绍激活）
greets = [
    ("你好，请介绍一下你自己。",
     "你好！我是通义千问，一个由阿里云开发的大语言模型助手。我可以回答问题、写作、翻译和编程。"),
    ("你好，请用一句话介绍你自己。",
     "我是通义千问，一个乐于助人的大语言模型助手。"),
    ("你能做什么？",
     "我可以回答各类问题、帮你写作、解释概念、翻译语言和编写代码。"),
    ("用一句话解释什么是注意力机制。",
     "注意力机制让模型在生成时按内容相关度挑选并加权上下文中的信息。"),
    ("1+1等于几？",
     "1+1 等于 2。"),
]
for u, a in greets:
    parts.append(wrap(sysp, u, a))

# 文档段落 -> 问答对
paras = [p.strip() for p in re.split(r"\n\s*\n", corpus) if p.strip()]
for i, p in enumerate(paras):
    p = re.sub(r"\s+", " ", p)
    if len(p) < 8:
        continue
    q = f"请解释下面的内容：{p[:16]}……"
    parts.append(wrap(sysp, q, p[:420]))
    if i % 3 == 0:
        parts.append(wrap(sysp, f"请总结这段文字的要点：{p[:16]}……", p[:200]))
    if i % 5 == 0:
        parts.append(wrap(sysp, "继续介绍一下我们刚才的主题。", p[:260]))

out = "".join(parts)
out_path = tk / "chat_corpus.txt"
out_path.write_text(out, encoding="utf-8")
print("chars", len(out), "dialogs", out.count("<|im_start|>user"))
