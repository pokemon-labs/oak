"""Export an rby5 PyTorch checkpoint to the torch-free RBY5NET1 binary format.

    python -m oak.nn.rby5_export CKPT OUT [--weights ema|net] [--dtype f32|f16]

Reads the PyTorch zip archive directly with stdlib `zipfile` + `pickle` +
`numpy` (no `torch` required, so it works inside the pkmn.ai arena build).

Format (`RBY5NET1`):
  - Magic:  "RBY5NET1\\n"
  - Header: UTF-8 lines padded with zero bytes to HEADER (64 KiB):
      cfg KEY VALUE
      t NAME OFFSET DTYPE DIM0 [DIM1 ...]
      end
  - Data:   starts at byte HEADER; every tensor is 64-byte aligned,
            little-endian float32 (`f32`) or float16 (`f16`).

Q-head weights (`q_move.*`, `q_switch.*`) are omitted because test-time search
only uses the policy and value heads.
"""

from __future__ import annotations

import argparse
import io
import pickle
import sys
import zipfile

import numpy as np

MAGIC = b"RBY5NET1\n"
HEADER = 1 << 16  # 64 KiB text header
ALIGN = 64

# Mirrors oak.nn.rby5.SIZES: (d, depth, heads, ff, rms_eps)
SIZES: dict[str, tuple[int, int, int, int, float]] = {
    "rby5": (512, 6, 8, 1024, 1e-6),
    "rby5_alt": (384, 8, 6, 1024, 1e-6),
    "rby5_tiny": (64, 2, 2, 128, 1e-6),
}

DTYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "BFloat16Storage": "bfloat16",
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}

SKIP_PREFIXES = ("q_move.", "q_switch.")


class _Stub:
    """Inert placeholder for optimizer/RNG/dataclass objects in checkpoints."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Stub()

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _StorageType:
    def __init__(self, name: str):
        self.name = name


def _rebuild_tensor(storage, offset, size, stride, *rest):
    data, dtype = storage
    item = np.dtype(dtype).itemsize
    if not size:
        return data[offset].copy()
    return np.lib.stride_tricks.as_strided(
        data[offset:], shape=tuple(size), strides=tuple(s * item for s in stride)
    ).copy()


def _rebuild_parameter(data, *rest):
    return data


class _Unpickler(pickle.Unpickler):
    ALLOWED = {
        ("collections", "OrderedDict"),
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("builtins", "slice"),
        ("builtins", "complex"),
        ("_codecs", "encode"),
    }

    def __init__(self, f, zf: zipfile.ZipFile, prefix: str):
        super().__init__(f)
        self.zf = zf
        self.prefix = prefix
        self.cache: dict[str, tuple[np.ndarray, np.dtype]] = {}

    def find_class(self, module: str, name: str):
        if module == "torch._utils" and name in (
            "_rebuild_tensor_v2",
            "_rebuild_tensor",
            "_rebuild_parameter",
        ):
            return (
                _rebuild_parameter if name == "_rebuild_parameter" else _rebuild_tensor
            )
        if module == "torch" and name in DTYPES:
            return _StorageType(name)
        if module.startswith("numpy") or (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        return _Stub

    def persistent_load(self, pid):
        tag, stype, key, _loc, _numel = pid
        assert tag == "storage", f"unexpected persistent id: {pid!r}"
        if key not in self.cache:
            raw = self.zf.read(f"{self.prefix}data/{key}")
            dt = DTYPES[stype.name]
            if dt == "bfloat16":
                u16 = np.frombuffer(raw, dtype="<u2")
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32)
                self.cache[key] = (arr, np.dtype(np.float32))
            else:
                arr = np.frombuffer(raw, dtype=np.dtype(dt).newbyteorder("<"))
                self.cache[key] = (arr, np.dtype(dt))
        return self.cache[key]


def load_checkpoint(path: str) -> dict:
    """Load a PyTorch zip checkpoint without importing torch."""
    with zipfile.ZipFile(path, "r") as zf:
        pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl")]
        if not pkl_names:
            raise ValueError(f"{path}: no data.pkl found in zip archive")
        pkl_name = pkl_names[0]
        prefix = pkl_name[: -len("data.pkl")]
        with zf.open(pkl_name) as f:
            return _Unpickler(io.BytesIO(f.read()), zf, prefix).load()


def infer_config(ck: dict, state: dict[str, np.ndarray]) -> dict[str, object]:
    """Infer rby5 architecture dimensions from checkpoint config + weight shapes."""
    cfg = ck.get("config") or {}
    size = cfg.get("size") if isinstance(cfg, dict) else None
    cls_tok = state["cls_token"]
    d = int(cls_tok.shape[0])
    w3_0 = state["blocks.0.w3.weight"]
    ff = int(w3_0.shape[1])

    depth = 0
    while f"blocks.{depth}.norm1.weight" in state:
        depth += 1
    if depth == 0:
        raise ValueError("no transformer blocks found in state dict")

    if size in SIZES:
        sd, sdepth, heads, sff, rms_eps = SIZES[size]
        if (sd, sdepth, sff) != (d, depth, ff):
            raise ValueError(
                f"size={size!r} expects ({sd},{sdepth},{sff}), got ({d},{depth},{ff})"
            )
    else:
        # Infer heads from standard d_head = 64 (or 32 for tiny d=64).
        if d % 64 == 0 and d >= 128:
            heads = d // 64
        elif d % 32 == 0:
            heads = d // 32
        else:
            raise ValueError(f"cannot infer heads for d={d}, size={size!r}")
        rms_eps = 1e-6

    return {
        "d": d,
        "depth": depth,
        "heads": heads,
        "ff": ff,
        "rms_eps": rms_eps,
    }


def _strip_prefix(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Strip `_orig_mod.` if saved from a `torch.compile`-wrapped module."""
    out = {}
    for k, v in state.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        out[k] = v
    return out


def _is_f16_candidate(name: str, arr: np.ndarray) -> bool:
    """Keep 1D norms/biases/role vectors in f32; quantize 2D weights/embeddings."""
    return arr.ndim >= 2


def write_rby5_bin(
    state: dict[str, np.ndarray],
    cfg: dict[str, object],
    out_path: str,
    *,
    dtype: str = "f32",
) -> dict[str, int]:
    """Write an RBY5NET1 binary file from numpy arrays + config."""
    if dtype not in ("f32", "f16"):
        raise ValueError(f"unsupported dtype: {dtype!r}")

    state = _strip_prefix(state)
    lines = [
        f"cfg d {int(cfg['d'])}",
        f"cfg depth {int(cfg['depth'])}",
        f"cfg heads {int(cfg['heads'])}",
        f"cfg ff {int(cfg['ff'])}",
        f"cfg rms_eps {float(cfg['rms_eps']):.9g}",
    ]

    blobs: list[tuple[int, bytes]] = []
    offset = 0
    n_tensors = 0
    n_f16 = 0
    for name in sorted(state.keys()):
        if name.startswith(SKIP_PREFIXES):
            continue
        arr = np.asarray(state[name])
        use_f16 = dtype == "f16" and _is_f16_candidate(name, arr)
        if use_f16:
            data = np.ascontiguousarray(arr.astype("<f2")).tobytes()
            dt_tag = "f16"
            n_f16 += 1
        else:
            data = np.ascontiguousarray(arr.astype("<f4")).tobytes()
            dt_tag = "f32"
        dims = " ".join(str(x) for x in arr.shape)
        lines.append(f"t {name} {offset} {dt_tag} {dims}")
        blobs.append((offset, data))
        offset = (offset + len(data) + ALIGN - 1) & ~(ALIGN - 1)
        n_tensors += 1

    lines.append("end")
    header = MAGIC + ("\n".join(lines) + "\n").encode("utf-8")
    if len(header) > HEADER:
        raise ValueError(f"header {len(header)} exceeds {HEADER} bytes")

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(b"\x00" * (HEADER - len(header)))
        pos = 0
        for off, data in blobs:
            if off > pos:
                f.write(b"\x00" * (off - pos))
            f.write(data)
            pos = off + len(data)
        if offset > pos:
            f.write(b"\x00" * (offset - pos))

    return {
        "tensors": n_tensors,
        "f16_tensors": n_f16,
        "bytes": HEADER + offset,
    }


def export_checkpoint(
    ckpt_path: str,
    out_path: str,
    *,
    weights: str = "ema",
    dtype: str = "f32",
) -> dict[str, object]:
    ck = load_checkpoint(ckpt_path)
    if weights not in ck:
        raise KeyError(f"weights key {weights!r} not in {list(ck.keys())}")
    state = _strip_prefix(ck[weights])
    cfg = infer_config(ck, state)
    info = write_rby5_bin(state, cfg, out_path, dtype=dtype)
    return {**cfg, **info}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export rby5 .pt checkpoint to RBY5NET1")
    p.add_argument("ckpt", help="Path to PyTorch .pt checkpoint")
    p.add_argument("out", help="Output .bin path")
    p.add_argument("--weights", default="ema", choices=("ema", "net", "model"))
    p.add_argument("--dtype", default="f32", choices=("f32", "f16"))
    args = p.parse_args(argv)
    info = export_checkpoint(
        args.ckpt, args.out, weights=args.weights, dtype=args.dtype
    )
    print(
        f"exported {args.out}: d={info['d']} depth={info['depth']} "
        f"heads={info['heads']} ff={info['ff']} tensors={info['tensors']} "
        f"(f16={info['f16_tensors']}) size={info['bytes'] / (1 << 20):.2f} MiB",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
