"""Read GGUF metadata / tensor shapes without external deps (small standalone reader)."""
import struct
import sys

FP = struct.Struct("<Q")
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")

T_UINT8, T_INT8 = 0, 1
T_UINT16, T_INT16 = 2, 3
T_UINT32, T_INT32 = 4, 5
T_FLOAT32, T_BOOL, T_STRING = 6, 7, 8
T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 9, 10, 11, 12

FMT = {0: "B", 1: "b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
       6: "<f", 7: "?", 10: "<Q", 11: "<q", 12: "<d"}
SIZE = {k: struct.calcsize(v) for k, v in FMT.items()}


def read_str(f):
    n = U64.unpack(f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def read_val(f, t):
    if t == T_STRING:
        return read_str(f)
    if t == T_ARRAY:
        sub = U32.unpack(f.read(4))[0]
        n = U64.unpack(f.read(8))[0]
        return [read_val(f, sub) for _ in range(n)]
    if t in FMT:
        return struct.unpack(FMT[t], f.read(SIZE[t]))[0]
    raise ValueError(f"unknown type {t}")


def main(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            print("not a GGUF file:", magic)
            return
        version = U32.unpack(f.read(4))[0]
        n_tensors = U64.unpack(f.read(8))[0]
        n_kv = U64.unpack(f.read(8))[0]
        print("gguf_version", version, "tensors", n_tensors, "kv", n_kv)
        kv = {}
        for _ in range(n_kv):
            k = read_str(f)
            t = U32.unpack(f.read(4))[0]
            v = read_val(f, t)
            kv[k] = v
        for k, v in kv.items():
            if isinstance(v, list) and len(v) > 12:
                v = f"[{len(v)} items: {v[:4]} ...]"
            print(f"{k} = {v}")
        print("--- tensors (name, dims, ggml_type) ---")
        for _ in range(n_tensors):
            name = read_str(f)
            nd = U32.unpack(f.read(4))[0]
            dims = [U64.unpack(f.read(8))[0] for _ in range(nd)]
            ggml_type = U32.unpack(f.read(4))[0]
            _offset = U64.unpack(f.read(8))[0]
            if (".0." in name or name in ("token_embd.weight", "output.weight", "output_norm.weight")
                    or "ffn" in name and name.startswith("blk.0.")):
                print(name, dims, "type", ggml_type)


if __name__ == "__main__":
    main(sys.argv[1])
