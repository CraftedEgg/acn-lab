# -*- coding: utf-8 -*-
"""冒烟：Engine.generate(reread=True, choices=...) 的 choice_probs 通道（mock 张量，CPU）。"""
import sys, types
import torch

sys.path.insert(0, r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\gitee_takeover\acn-selector")
sys.path.insert(0, r"D:\Users\Administrator\Documents\deepseek-harness\default-workspace\gitee_takeover\acn-selector")

from acn_v31_smoke import MockCards  # noqa
from acn_v23_cached_retrieval import Engine

torch.manual_seed(0)
cards = MockCards(V=1000, D=64, nh=4, nkv=2, hd=16, L=2)


class FakeTok:
    def encode(self, text):
        n = 2000
        ids = [(i * 7 + 3) % 900 + 20 for i in range(n)]
        return types.SimpleNamespace(ids=ids)

    def decode(self, ids):
        return "A"


tok = FakeTok()
cfg = dict(chunk=1024, sink=16, cardG=64, topk=16, rank=4, exact=True, sel_mode="global",
           final_union=True, decode_compress="int8", pos_scale=1.0, ntk_scale=1.0,
           final_only_retr=False, yarn_factor=2.0, debug_block=-1, yarn_mscale=None,
           prefill_rebase=False)
eng = Engine(cards, tok, cfg, max_context=4096, max_new=1, decode_topk=8,
             yarn_factor=2.0, reread=True, reread_suffix=256)

got = {}
for kind, payload in eng.generate([{"role": "user", "content": "hi"}], max_tokens=1,
                                  temperature=0.0, choices={"A": [32, 362], "B": [33, 425],
                                                             "C": [34, 356], "D": [35, 422]}):
    got[kind] = payload
print("kinds:", list(got))
print("choice_probs:", got.get("choice_probs"))
assert "choice_probs" in got, "no choice_probs yielded"
assert set(got["choice_probs"]) == {"A", "B", "C", "D"}, got["choice_probs"]
assert all(v < 0 for v in got["choice_probs"].values()), "logprob should be <= 0"
print("SMOKE OK")
