# -*- coding: utf-8 -*-
"""语料预设与下载器（供 workbench.py 调用）。
所有源都从 B 机可访问的 hf-mirror / gutenberg 直接拉取；用 requests 以兼容代理/证书。
"""
from __future__ import annotations

import codecs
import json
import os
import tempfile
import time
from pathlib import Path

import requests

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "acn-workbench/1.0"


def _get(url, **kw):
    """带 429/5xx 退避重试的 GET（hf-mirror 偶发限流）。"""
    last = None
    for delay in (0, 5, 12, 30, 60):
        if delay:
            time.sleep(delay)
        try:
            r = SESSION.get(url, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                try:
                    r.close()
                except Exception:
                    pass
                continue
            return r
        except Exception as e:
            last = repr(e)
    raise RuntimeError(f"request failed after retries: {last}")

PRESETS = [
    {"id": "wiki_zh", "name": "中文维基（0xDing 过滤版 2023-07）",
     "kind": "wiki_json",
     "url": "https://hf-mirror.com/datasets/0xDing/wikipedia-cn-20230720-filtered/resolve/main/wikipedia-cn-20230720-filtered.json",
     "default_tokens": 400000, "note": "推荐；Range 流式取头部，200k tokens 约 2 秒"},
    {"id": "thucnews", "name": "THUCNews 中文新闻（seamew，50k 条）",
     "kind": "arrow_text",
     "url": "https://hf-mirror.com/datasets/seamew/THUCNews/resolve/main/thuc_news-train.arrow",
     "text_col": "text", "default_tokens": 300000, "note": "arrow 3.2MB，需 pyarrow"},
    {"id": "wikitext2", "name": "WikiText-2 raw（英文基准）",
     "kind": "parquet_text",
     "url": "https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet",
     "text_col": "text", "default_tokens": 200000, "note": "parquet 6.4MB"},
    {"id": "wikitext103", "name": "WikiText-103 raw（英文，大）",
     "kind": "parquet_text",
     "url": "https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet",
     "text_col": "text", "default_tokens": 1000000, "note": "parquet 157MB，下载需几分钟"},
    {"id": "tinystories", "name": "TinyStories valid（英文短故事）",
     "kind": "text_url",
     "url": "https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
     "default_tokens": 300000, "note": "19MB 文本，流式按 token 截断"},
    {"id": "gutenberg_pp", "name": "Gutenberg: Pride and Prejudice（英文）",
     "kind": "text_url", "url": "https://www.gutenberg.org/files/1342/1342-0.txt",
     "default_tokens": 120000, "note": "英文书 ~0.7MB"},
    {"id": "gutenberg_md", "name": "Gutenberg: Moby Dick（英文）",
     "kind": "text_url", "url": "https://www.gutenberg.org/files/2701/2701-0.txt",
     "default_tokens": 250000, "note": "英文书 ~1.2MB"},
    {"id": "gutenberg_sh", "name": "Gutenberg: Sherlock Holmes（英文）",
     "kind": "text_url", "url": "https://www.gutenberg.org/files/1661/1661-0.txt",
     "default_tokens": 120000, "note": "英文书 ~0.6MB"},
    {"id": "wikitext103_val", "name": "WikiText-103 raw validation（英文百科）",
     "kind": "parquet_text",
     "url": "https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/validation-00000-of-00001.parquet",
     "text_col": "text", "default_tokens": 120000, "note": "parquet 0.66MB；与中文维基同域对照"},
    {"id": "tinystories_v2", "name": "TinyStoriesV2-GPT4 valid（英文短故事）",
     "kind": "text_url",
     "url": "https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
     "default_tokens": 100000, "note": "22.5MB 流式按 token 截断；词汇窄，少量混合用"},
    {"id": "gsm8k", "name": "GSM8K 数学应用题（英文）",
     "kind": "parquet_text",
     "url": "https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet",
     "text_cols": ["question", "answer"], "default_tokens": 20000, "note": "parquet 2.3MB；question+answer 拼接"},
    {"id": "oasst1", "name": "OASST1 人工多轮对话（英文）",
     "kind": "jsonl_gz_url",
     "url": "https://hf-mirror.com/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz",
     "default_tokens": 50000, "note": "Range 前 5MB 解压；只取 en 已审非合成"},
    {"id": "fineweb_edu_zh", "name": "FineWeb-Edu-Chinese-V2.1（教育/科普/百科）",
     "kind": "parquet_text",
     "url": "https://hf-mirror.com/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/4_5/000000.parquet",
     "text_col": "text", "default_tokens": 120000, "note": "parquet 8.7MB（首片 1772 行，Apache-2.0）"},
    {"id": "gutenberg_zh_nahan", "name": "Gutenberg 中文：《吶喊》",
     "kind": "text_url",
     "url": "https://www.gutenberg.org/cache/epub/27166/pg27166.txt",
     "default_tokens": 60000, "note": "281KB 繁体公版；含 PG 头尾"},
    {"id": "gutenberg_zh_xiyou", "name": "Gutenberg 中文：《西遊記》",
     "kind": "text_url",
     "url": "https://www.gutenberg.org/cache/epub/23962/pg23962.txt",
     "default_tokens": 40000, "note": "2.26MB 繁体公版；流式按 token 截断"},
    {"id": "chinese_histories", "name": "二十六史（文言）",
     "kind": "parquet_text",
     "url": "https://hf-mirror.com/datasets/JinyangWang27/chinese-official-histories/resolve/main/data/train-00000-of-00001.parquet",
     "text_col": "text", "default_tokens": 30000, "note": "parquet 56MB；文言，少量混入"},
]


class Counter:
    """用 Qwen tokenizer 数 token；tokenizers 不可用时退化为字符数×0.55。"""

    def __init__(self, tokenizer_path: str | None = None):
        self.tok = None
        if tokenizer_path:
            try:
                from tokenizers import Tokenizer
                self.tok = Tokenizer.from_file(str(tokenizer_path))
            except Exception:
                self.tok = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tok is None:
            return max(1, int(len(text) * 0.55))
        return len(self.tok.encode(text).ids)


def _download_bytes(url: str, log, timeout: float = 600) -> bytes:
    t0 = time.time()
    last = t0
    with _get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        buf = bytearray()
        n = 0
        for piece in r.iter_content(262144):
            if not piece:
                continue
            buf += piece
            n += len(piece)
            now = time.time()
            if now - last > 2.0:
                last = now
                pct = f" {100 * n / total:.0f}%" if total else ""
                log(f"下载中 {n / 1e6:.1f}MB{pct} ({n / 1e6 / max(0.1, now - t0):.1f} MB/s)")
    return bytes(buf)


def _download_to_file(url: str, path: Path, log):
    t0 = time.time()
    last = t0
    with _get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        n = 0
        with open(path, "wb") as f:
            for piece in r.iter_content(262144):
                if not piece:
                    continue
                f.write(piece)
                n += len(piece)
                now = time.time()
                if now - last > 2.0:
                    last = now
                    pct = f" {100 * n / total:.0f}%" if total else ""
                    log(f"下载中 {n / 1e6:.1f}MB{pct} ({n / 1e6 / max(0.1, now - t0):.1f} MB/s)")


def fetch_wiki_json(url: str, target_tokens: int, counter: Counter, log):
    """流式（HTTP Range）解析 JSON 数组，每条取 completion 字段。"""
    dec = json.JSONDecoder()
    buf = ""
    pos = 0
    i = 0
    texts = []
    count = 0
    chunk = 4 * 1024 * 1024
    while count < target_tokens:
        try:
            with _get(url, headers={"Range": f"bytes={pos}-{pos + chunk - 1}"},
                             timeout=180, stream=True) as r:
                r.raise_for_status()
                if pos > 0 and r.status_code == 200:
                    log("服务端不支持 Range，放弃后续分块")
                    break
                raw = b""
                for piece in r.iter_content(262144):
                    raw += piece
                    if len(raw) >= chunk:
                        break
        except Exception as e:
            log(f"抓取失败: {e!r}")
            break
        if not raw:
            break
        pos += len(raw)
        buf += raw.decode("utf-8", errors="ignore")
        while i < len(buf):
            while i < len(buf) and buf[i] in " \t\r\n,[]":
                i += 1
            if i >= len(buf):
                break
            try:
                obj, j = dec.raw_decode(buf, i)
            except json.JSONDecodeError:
                break
            i = j
            t = obj.get("completion") if isinstance(obj, dict) else None
            if not t or len(t) < 80:
                continue
            texts.append(t)
            count += counter.count(t)
            if count >= target_tokens:
                break
        buf = buf[i:]
        i = 0
        log(f"已抓取 {pos / 1e6:.1f}MB，文章 {len(texts)} 篇，≈{count} tokens")
    return "\n\n".join(texts), count


def _pick_text_col(names, prefer):
    if prefer and prefer in names:
        return prefer
    return names[0]


def fetch_arrow_text(url: str, target_tokens: int, counter: Counter, log, text_col: str = "text"):
    import pyarrow as pa
    import pyarrow.ipc as ipc

    raw = _download_bytes(url, log)
    log(f"arrow 已下载 {len(raw) / 1e6:.1f}MB，解析中…")
    try:
        tbl = ipc.open_stream(pa.BufferReader(raw)).read_all()
    except Exception:
        tbl = ipc.open_file(pa.BufferReader(raw)).read_all()
    names = list(tbl.column_names)
    colname = _pick_text_col(names, text_col)
    texts = []
    count = 0
    for v in tbl[colname].to_pylist():
        if not v:
            continue
        s = str(v)
        texts.append(s)
        count += counter.count(s)
        if count >= target_tokens:
            break
    return "\n\n".join(texts), count


def fetch_parquet_text(url: str, target_tokens: int, counter: Counter, log, text_col: str = "text",
                       text_cols=None):
    import pyarrow.parquet as pq

    fd, tmp = tempfile.mkstemp(suffix=".parquet")
    os.close(fd)
    try:
        _download_to_file(url, Path(tmp), log)
        log(f"parquet 已下载 {os.path.getsize(tmp) / 1e6:.1f}MB，读取中…")
        pf = pq.ParquetFile(tmp)
        names = pf.schema_arrow.names
        if text_cols:
            want = [c for c in text_cols if c in names] or [names[0]]
        else:
            want = [_pick_text_col(names, text_col)]
        texts = []
        count = 0
        for batch in pf.iter_batches(batch_size=2048, columns=want):
            rows = batch.to_pylist()
            for row in rows:
                if len(want) == 1:
                    v = row.get(want[0])
                    s = str(v) if v else ""
                else:
                    s = "\n".join(str(row.get(c) or "") for c in want).strip("\n")
                if s:
                    texts.append(s)
                    count += counter.count(s)
                    if count >= target_tokens:
                        break
            if count >= target_tokens:
                break
            log(f"已读取 ≈{count} tokens")
        return "\n\n".join(texts), count
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def fetch_jsonl_gz_url(url: str, target_tokens: int, counter: Counter, log, max_bytes: int = 5_000_000):
    """Range 拉取 gz jsonl 的前 max_bytes 字节，解压到断行，过滤出英文已审非合成消息。"""
    import zlib

    with _get(url, headers={"Range": f"bytes=0-{max_bytes - 1}"}, stream=True, timeout=180) as r:
        r.raise_for_status()
        raw = r.content
    log(f"jsonl.gz 已取 {len(raw) / 1e6:.1f}MB，解压中…")
    buf = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw).decode("utf-8", errors="ignore")
    lines = buf.splitlines()[:-1]  # 丢掉可能被截断的最后一行
    texts = []
    count = 0
    for ln in lines:
        try:
            o = json.loads(ln)
        except Exception:
            continue
        if o.get("lang") == "en" and o.get("review_result") and not o.get("deleted") and not o.get("synthetic"):
            t = o.get("text") or ""
            if t:
                texts.append(t)
                count += counter.count(t)
                if count >= target_tokens:
                    break
    return "\n\n".join(texts), count


def fetch_text_url(url: str, target_tokens: int, counter: Counter, log):
    dec = codecs.getincrementaldecoder("utf-8")("ignore")
    parts = []
    count = 0
    last = time.time()
    with _get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        for piece in r.iter_content(32768):
            if not piece:
                continue
            s = dec.decode(piece)
            parts.append(s)
            count += counter.count(s)
            if time.time() - last > 2:
                last = time.time()
                log(f"已读取 ≈{count} tokens")
            if count >= target_tokens:
                break
    return "".join(parts), count


def run_download(preset: dict, target_tokens: int, counter: Counter, log):
    kind = preset.get("kind")
    if kind == "wiki_json":
        return fetch_wiki_json(preset["url"], target_tokens, counter, log)
    if kind == "arrow_text":
        return fetch_arrow_text(preset["url"], target_tokens, counter, log, preset.get("text_col", "text"))
    if kind == "parquet_text":
        return fetch_parquet_text(preset["url"], target_tokens, counter, log, preset.get("text_col", "text"),
                                  preset.get("text_cols"))
    if kind == "jsonl_gz_url":
        return fetch_jsonl_gz_url(preset["url"], target_tokens, counter, log)
    if kind == "text_url":
        return fetch_text_url(preset["url"], target_tokens, counter, log)
    raise ValueError(f"未知语料类型: {kind}")
