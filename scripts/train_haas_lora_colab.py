#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Live-MC LoRA Fine-Tuning of third-intelligence/Haas-ja-v1.0 on Colab Pro + GGUF Q8_0 Export.

Self-bootstraps an isolated Python 3.11 + Haas-ASR + NeMo 2.7.3 + flash-linear-attention 0.5.2
environment via `uv` when invoked on a fresh Colab GPU VM, then:
  1. Loads zero-leakage Live-MC train/val dataset + real cheering noise bank + clean Japanese
     FLEURS replay (anti-forgetting guard; NEVER maps noise-only to empty "").
  2. Applies conservative pure-PyTorch LoRA (default r=8, alpha=16, dropout=0.10) to FastConformer
     encoder attention/FFN + joint.enc while freezing KDA prednet, vocab head, and BatchNorm stats.
  3. Trains with NeMo TDT loss (bf16 autocast, cosine LR, grad clip) + dynamic +2..+16 dB crowd
     cheering augmentation + per-epoch greedy CER evaluation on clean MC, +4 dB cheering MC, and
     clean Japanese replay, selecting best checkpoint with early stopping.
  4. Merges LoRA weights back into exact FP32 nn.Linear weights (zero extra state_dict keys),
     exports speech.cpp layout-4 F32 GGUF, quantizes to Q8_0 via speech.cpp v0.11.2, and checks
     PyTorch-vs-GGUF transcription parity.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

try:
    from lcs_common import atomic_write_json, atomic_write_text  # type: ignore
except ImportError:
    def atomic_write_text(path: Path | str, text: str, *, encoding: str = "utf-8", newline: str | None = None) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "w", encoding=encoding, newline=newline) as fh:
                fh.write(text)
            os.replace(tmp, dst)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return dst

    def atomic_write_json(path: Path | str, data: Any, *, indent: int = 2, ensure_ascii: bool = False) -> Path:
        return atomic_write_text(path, json.dumps(data, indent=indent, ensure_ascii=ensure_ascii), encoding="utf-8")

ENV_DIR = Path("/content/haas_env")
SPEECH_BIN_DIR = Path("/content/speech_bin")
SPEECH_RELEASE_URL = "https://github.com/nyosegawa/speech.cpp/releases/download/v0.11.2/speech-0.11.2-linux-x64-cpu.zip"
HAAS_REPO = "third-intelligence/Haas-ja-v1.0"
HAAS_REV = "660728d39019e5e065046154beca44ac9a66a540"


def _download_atomic(url: str, dst: Path, timeout: float = 120.0, expected_sha256: str | None = None) -> str:
    """Download URL atomically with timeout and optional SHA-256 verification."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
                out.write(chunk)
        digest = h.hexdigest()
        if expected_sha256 and digest.lower() != expected_sha256.strip().lower():
            raise ValueError(f"SHA-256 mismatch for {url}: got {digest}, expected {expected_sha256}")
        os.replace(tmp, dst)
        return digest
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _safe_extract_zip(zpath: Path, dst_dir: Path) -> None:
    """Extract a ZIP archive while preventing Zip-Slip path traversal."""
    root = dst_dir.resolve()
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise ValueError(f"Unsafe ZIP member path blocked: {name!r}")
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"ZIP member escapes destination root: {name!r}")
        zf.extractall(root)


def _safe_extract_tar(tpath: Path, dst_dir: Path) -> None:
    """Extract a tar.gz archive safely with filter='data' (or explicit path check)."""
    root = dst_dir.resolve()
    with tarfile.open(tpath, "r:gz") as tf:
        if "filter" in inspect.signature(tf.extractall).parameters:
            tf.extractall(root, filter="data")
        else:
            for member in tf.getmembers():
                if member.issym() or member.islnk() or member.isdev():
                    raise ValueError(f"Unsafe tar special/link entry blocked: {member.name!r}")
                target = (root / member.name).resolve()
                if not target.is_relative_to(root):
                    raise ValueError(f"Tar member escapes destination root: {member.name!r}")
            tf.extractall(root)


def load_mono_16k(path: Path | str | io.BytesIO) -> "Any":
    """Load audio as 16kHz mono float32 ndarray (downmixes stereo, resamples non-16kHz)."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    y, sr = sf.read(path if isinstance(path, io.BytesIO) else str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        g = math.gcd(16000, int(sr))
        y = resample_poly(y, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def bootstrap_haas_env() -> None:
    """Ensure we run inside Python 3.11 with exact Haas-ASR / NeMo 2.7.3 / FLA 0.5.2 pins."""
    if os.environ.get("HAAS_ENV_BOOTSTRAPPED") == "1":
        return
    try:
        if sys.version_info[:2] == (3, 11):
            import gguf, haas_asr, pyarrow  # noqa: F401
            return
    except ImportError:
        pass

    print("[bootstrap] Setting up Python 3.11 Haas-ASR environment via uv...", flush=True)
    if shutil.which("uv") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    uv = shutil.which("uv") or "uv"
    env_py = ENV_DIR / "bin" / "python"
    if not env_py.exists():
        subprocess.run([uv, "venv", "--python", "3.11", str(ENV_DIR)], check=True)
    ovr = Path("/content/haas_overrides.txt")
    ovr.write_text(
        "\n".join([
            "fsspec[http]>=2026.6.0",
            "hydra-core>=1.3.8",
            "packaging>=26.3",
            "transformers==5.20.2",
            "virtualenv>=21.14.9",
        ]) + "\n",
        encoding="utf-8",
    )
    pkgs = [
        "haas-asr @ git+https://github.com/third-intelligence/Haas-ASR.git@e72638b6e352010c800ffd550af3a51b29e3dbb1",
        "nemo-toolkit[asr]==2.7.3",
        "flash-linear-attention==0.5.2",
        "torch==2.14.0",
        "triton==3.8.0",
        "lightning==2.4.0",
        "onnx==1.22.0",
        "sentencepiece==0.2.2",
        "gguf==0.19.0",
        "numpy",
        "soundfile",
        "scipy",
        "pyarrow",
    ]
    subprocess.run(
        [uv, "pip", "install", "--python", str(env_py), "--compile-bytecode", "--override", str(ovr), *pkgs],
        check=True,
    )
    print("[bootstrap] Environment ready; re-execing inside /content/haas_env...", flush=True)
    env = os.environ.copy()
    env["HAAS_ENV_BOOTSTRAPPED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    os.execve(str(env_py), [str(env_py), "-u", os.path.abspath(__file__), *sys.argv[1:]], env)


def norm_ja_cer(s: str) -> str:
    s = re.sub(r"[\s\u3000、。，．・！？!?「」『』（）()\[\]【】〜～…ー―\-.,:;'\"]+", "", s or "")
    return s.strip()


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def compute_cer(refs: list[str], hyps: list[str]) -> float:
    tot_err, tot_len = 0, 0
    for r, h in zip(refs, hyps):
        rn, hn = norm_ja_cer(r), norm_ja_cer(h)
        tot_err += edit_distance(rn, hn)
        tot_len += len(rn)
    return 100.0 * tot_err / max(1, tot_len)


def load_fleurs_ja_replay(cache_dir: Path, n_train: int = 240, n_val: int = 60, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Fetch clean Japanese FLEURS train/val directly via HF auto-parquet (atomic download, fail-fast)."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    if n_train <= 0 and n_val <= 0:
        print("[replay] FLEURS replay disabled (--replay-train=0 --replay-val=0).", flush=True)
        return [], []

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen("https://huggingface.co/api/datasets/google/fleurs/parquet", timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        urls = {"train": meta["ja_jp"]["train"][0], "val": meta["ja_jp"]["validation"][0]}
    except Exception as e:
        raise RuntimeError(
            f"FLEURS ja_jp replay metadata fetch failed ({e}). "
            f"Pass --fleurs-replay 0 (or --replay-train 0 --replay-val 0) to explicitly disable anti-forgetting replay."
        ) from e

    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "val": []}
    for split, limit in (("train", n_train), ("val", n_val)):
        if limit <= 0:
            continue
        pq_path = cache_dir / f"fleurs_ja_{split}.parquet"
        if not pq_path.exists():
            print(f"[replay] Downloading FLEURS ja_jp {split} parquet...", flush=True)
            _download_atomic(urls[split], pq_path, timeout=120.0)
        table = pq.read_table(pq_path)
        cols = set(table.column_names)
        text_col = "raw_transcription" if "raw_transcription" in cols else "transcription"
        rows = table.to_pylist()
        rng.shuffle(rows)
        out_dir = cache_dir / f"fleurs_{split}_wavs"
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, row in enumerate(rows):
            if len(splits[split]) >= limit:
                break
            txt = str(row.get(text_col) or "").strip()
            aud = row.get("audio") or {}
            raw_bytes = aud.get("bytes")
            if not txt or not raw_bytes:
                continue
            try:
                y = load_mono_16k(io.BytesIO(raw_bytes))
            except Exception:
                continue
            dur = len(y) / 16000.0
            if not (0.8 <= dur <= 12.0):
                continue
            wp = out_dir / f"fleurs_{split}_{idx:04d}.flac"
            sf.write(str(wp), np.clip(y, -1.0, 1.0), 16000, format="FLAC", subtype="PCM_16")
            splits[split].append({"audio_filepath": str(wp), "duration": round(dur, 3), "text": txt, "source": "fleurs_ja"})
    if (n_train > 0 and not splits["train"]) or (n_val > 0 and not splits["val"]):
        raise RuntimeError(
            f"FLEURS replay loaded insufficient samples (train={len(splits['train'])}/{n_train}, val={len(splits['val'])}/{n_val})."
        )
    print(f"[replay] Loaded FLEURS clean Japanese replay: train={len(splits['train'])}, val={len(splits['val'])}", flush=True)
    return splits["train"], splits["val"]


def make_lora_module(torch, nn):
    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
            super().__init__()
            self.base = base
            self.r = r
            self.scale = alpha / float(r)
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.lora_a = nn.Parameter(torch.empty((r, base.in_features), device=base.weight.device, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), device=base.weight.device, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            for p in self.base.parameters():
                p.requires_grad = False

        def forward(self, x):
            out = self.base(x)
            delta = (self.drop(x).to(self.lora_a.dtype) @ self.lora_a.t() @ self.lora_b.t()) * self.scale
            return out + delta.to(out.dtype)

        @torch.no_grad()
        def merged_linear(self) -> nn.Linear:
            merged = copy.deepcopy(self.base)
            delta = (self.lora_b.float() @ self.lora_a.float()) * self.scale
            merged.weight.data = (self.base.weight.data.float() + delta).to(self.base.weight.dtype)
            return merged

    return LoRALinear


def inject_lora(model, r: int, alpha: float, dropout: float, include_ffn: bool, include_joint_enc: bool):
    import torch
    import torch.nn as nn

    LoRALinear = make_lora_module(torch, nn)
    for p in model.parameters():
        p.requires_grad = False

    targets = ["self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v", "self_attn.linear_out"]
    if include_ffn:
        targets += ["feed_forward1.linear1", "feed_forward1.linear2", "feed_forward2.linear1", "feed_forward2.linear2"]

    wrapped = 0
    for layer in model.encoder.layers:
        for path in targets:
            parent_name, attr = path.split(".")
            parent = getattr(layer, parent_name)
            orig = getattr(parent, attr)
            assert isinstance(orig, nn.Linear), f"Expected nn.Linear at {path}"
            setattr(parent, attr, LoRALinear(orig, r=r, alpha=alpha, dropout=dropout))
            wrapped += 1
    if include_joint_enc and isinstance(model.joint.enc, nn.Linear):
        model.joint.enc = LoRALinear(model.joint.enc, r=r, alpha=alpha, dropout=dropout)
        wrapped += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[lora] Injected {wrapped} LoRALinear modules (r={r}, alpha={alpha}, drop={dropout}) | trainable={trainable:,} / {total:,} ({100*trainable/total:.2f}%)", flush=True)
    return LoRALinear


def unwrap_and_merge_lora(model, LoRALinearCls) -> int:
    merged = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinearCls):
                setattr(module, child_name, child.merged_linear())
                merged += 1
    return merged


def mix_cheering(wav, cheering_bank: list, snr_db: float, rng: random.Random):
    import numpy as np

    if not cheering_bank:
        return wav
    noise = rng.choice(cheering_bank)
    n = len(wav)
    if len(noise) < n:
        reps = (n // len(noise)) + 1
        noise = np.tile(noise, reps)
    start = rng.randint(0, max(0, len(noise) - n))
    crop = noise[start : start + n]
    sig_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-9))
    noi_rms = float(np.sqrt(np.mean(crop ** 2) + 1e-9))
    scale = sig_rms / (noi_rms * (10.0 ** (snr_db / 20.0)))
    return np.clip(wav + crop * scale, -0.99, 0.99).astype(np.float32)


def _safe_logsumexp(x, dim: int = 0):
    """Exact logsumexp supporting all--inf slices with zero NaN gradients."""
    import torch

    m = x.max(dim=dim, keepdim=True).values
    all_neg_inf = ~torch.isfinite(m)
    m_safe = torch.where(all_neg_inf, torch.zeros_like(m), m)
    s = torch.exp(x - m_safe).sum(dim=dim, keepdim=True)
    out = m_safe + torch.log(s.clamp(min=1e-45))
    return torch.where(all_neg_inf, torch.full_like(out, float("-inf")), out).squeeze(dim)


def tdt_loss(acts, labels, act_lens, label_lens, blank: int, durations: list[int], sigma: float = 0.05):
    """Vectorized pure-PyTorch TDT loss (NeMo TDTLossPytorch / TDT paper Eq. 7), mean_volume reduction.

    Replaces NeMo's numba CUDA kernel (broken on current numba-cuda: "Signature mismatch").
    Masks padded emit/dur entries for u >= label_lens and uses true -inf DP masking so
    unreachable paths never overtake deep negative cumulative log-probs or poison backward with NaN.
    acts: [B, T, U+1, V+1+D] raw joint logits; labels: [B, U]."""
    import torch

    nd = len(durations)
    acts = acts.float()
    B, T, U1, _ = acts.shape
    U = U1 - 1
    if (act_lens < 1).any() or (act_lens > T).any():
        raise ValueError(f"tdt_loss requires 1 <= act_lens <= T ({T}), got min={int(act_lens.min())} max={int(act_lens.max())}")
    if (label_lens < 0).any() or (label_lens > U).any():
        raise ValueError(f"tdt_loss requires 0 <= label_lens <= U ({U}), got min={int(label_lens.min())} max={int(label_lens.max())}")

    lab = torch.log_softmax(acts[..., :-nd], -1) - sigma
    dur = torch.log_softmax(acts[..., -nd:], -1)
    blank_lp = lab[..., blank]
    safe_labels = labels[:, :U].clamp(min=0)
    emit = lab[:, :, :U, :].gather(-1, safe_labels[:, None, :, None].expand(B, T, U, 1)).squeeze(-1)
    if U > 0:
        valid_u = torch.arange(U, device=acts.device)[None, :] < label_lens[:, None]
        emit = emit.masked_fill(~valid_u[:, None, :], 0.0)
        emit_dur = dur[:, :, :U, :].masked_fill(~valid_u[:, None, :, None], 0.0)
    else:
        emit_dur = dur[:, :, :0, :]

    neg_inf = float("-inf")
    pad = torch.full((B, 1), neg_inf, device=acts.device, dtype=acts.dtype)
    zero = torch.zeros((B, 1), device=acts.device, dtype=acts.dtype)
    n0 = durations.index(0) if 0 in durations else None
    alphas = []
    for t in range(T):
        if t == 0:
            A = torch.cat([zero, torch.full((B, U), neg_inf, device=acts.device, dtype=acts.dtype)], 1)
        else:
            cand = []
            for n, d in enumerate(durations):
                if d == 0 or t - d < 0:
                    continue
                a_prev = alphas[t - d]
                cand.append(a_prev + blank_lp[:, t - d] + dur[:, t - d, :, n])
                if U > 0:
                    cand.append(torch.cat([pad, a_prev[:, :U] + emit[:, t - d] + emit_dur[:, t - d, :, n]], 1))
            if cand:
                A = _safe_logsumexp(torch.stack(cand, dim=0), dim=0)
            else:
                A = torch.full((B, U1), neg_inf, device=acts.device, dtype=acts.dtype)
        if n0 is not None and U > 0:
            C = torch.cat([zero, torch.cumsum(emit[:, t] + emit_dur[:, t, :, n0], dim=1)], dim=1)
            diff = A - C
            # In TDT DP, if A[:, 0] is finite then no leading -inf exists; if A[:, 0] is -inf the entire row is -inf.
            row_reachable = torch.isfinite(diff[:, :1])
            diff_safe = torch.where(row_reachable, diff, torch.zeros_like(diff))
            lce = torch.logcumsumexp(diff_safe, dim=1)
            A = torch.where(row_reachable, C + lce, torch.full_like(A, neg_inf))
        alphas.append(A)

    alpha = torch.stack(alphas, 1)  # [B, T, U+1]
    bidx = torch.arange(B, device=acts.device)
    finals = []
    for n, d in enumerate(durations):
        if d == 0:
            continue
        tt = act_lens - d
        tc = tt.clamp(min=0)
        val = alpha[bidx, tc, label_lens] + blank_lp[bidx, tc, label_lens] + dur[bidx, tc, label_lens, n]
        finals.append(torch.where(tt >= 0, val, torch.full_like(val, neg_inf)))
    logp = _safe_logsumexp(torch.stack(finals, dim=0), dim=0)
    return (-logp).sum() / label_lens.sum().clamp(min=1)


def greedy_eval(model, items: list[dict], batch_size: int = 16, cheering_bank: list | None = None, fixed_snr_db: float | None = None) -> tuple[float, list[str]]:
    import torch

    model.eval()
    rng = random.Random(12345)
    refs, hyps = [], []
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            wavs = []
            for it in batch:
                y = load_mono_16k(it["audio_filepath"])
                if cheering_bank and fixed_snr_db is not None:
                    y = mix_cheering(y, cheering_bank, fixed_snr_db, rng)
                wavs.append(y)
                refs.append(it["text"])
            max_len = max(len(w) for w in wavs)
            x = torch.zeros((len(wavs), max_len), dtype=torch.float32, device="cuda")
            xl = torch.tensor([len(w) for w in wavs], dtype=torch.long, device="cuda")
            for bi, w in enumerate(wavs):
                x[bi, : len(w)] = torch.from_numpy(w)
            proc, proc_len = model.preprocessor(input_signal=x, length=xl)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc, enc_len = model.encoder(audio_signal=proc, length=proc_len)
                pred_out = model.decoding.rnnt_decoder_predictions_tensor(enc.to(torch.bfloat16), enc_len)
            # NeMo 2.7 returns list[Hypothesis] (or tuple(hyps, ...))
            if isinstance(pred_out, tuple):
                pred_out = pred_out[0]
            for h in pred_out:
                hyps.append(h.text if hasattr(h, "text") else str(h))
    return compute_cer(refs, hyps), hyps


def export_haas_f32_gguf(model, out_f32_path: Path, finetune_tag: str = "ja-live-mc", source_rev: str = HAAS_REV) -> Path:
    """Exact speech.cpp reference/fastconformer/convert.py layout-4 exporter for Haas-ja-v1.0."""
    import numpy as np
    from gguf import GGUFValueType, GGUFWriter, LlamaFileType, size_label
    from haas_asr import boosting
    from haas_asr.vocabulary import Vocabulary
    from nemo.collections.asr.parts.context_biasing.boosting_graph_batched import BoostingTreeModelConfig
    from nemo.collections.asr.parts.preprocessing import features
    from nemo.collections.asr.parts.submodules import multi_head_attention
    from sentencepiece import sentencepiece_model_pb2

    class Writer(GGUFWriter):
        def _pack_val(self, val, vtype, add_vtype, sub_type=None):
            if vtype == GGUFValueType.ARRAY and sub_type is not None and len(val) == 0:
                return (self._pack("I", vtype) if add_vtype else b"") + self._pack("I", sub_type) + self._pack("Q", 0)
            return super()._pack_val(val, vtype, add_vtype, sub_type)

    model.eval()
    cfg = model.cfg
    enc, dec = cfg.encoder, cfg.decoder.prednet
    featurizer = model.preprocessor.featurizer
    encoder = model.encoder
    decoding = model.decoding
    network = model.decoder.prediction["dec_rnn"]
    first = network.layers[0]
    durations = [int(d) for d in cfg.loss.tdt_kwargs.durations]

    w = Writer(None, "fastconformer")
    add_array = lambda k, v, t: w.add_key_value(k, list(v), GGUFValueType.ARRAY, sub_type=t)

    w.add_uint32("speech.layout", 4)
    w.add_string("speech.requires", "0.9.4")
    w.add_string("speech.task", "recognition")
    w.add_uint32("speech.sample_rate", int(featurizer.sample_rate))
    w.add_string("speech.language_use", "checked")

    w.add_uint32("fastconformer.frontend.n_fft", int(featurizer.n_fft))
    w.add_uint32("fastconformer.frontend.hop_length", int(featurizer.hop_length))
    w.add_uint32("fastconformer.frontend.n_mels", int(featurizer.nfilt))
    w.add_float32("fastconformer.frontend.preemphasis", float(featurizer.preemph))
    w.add_float32("fastconformer.frontend.log_guard", float(featurizer.log_zero_guard_value))
    w.add_float32("fastconformer.frontend.std_guard", float(features.CONSTANT))

    w.add_uint32("fastconformer.encoder.d_model", int(enc.d_model))
    w.add_uint32("fastconformer.encoder.num_layers", int(enc.n_layers))
    w.add_uint32("fastconformer.encoder.num_heads", int(enc.n_heads))
    w.add_uint32("fastconformer.encoder.conv_kernel", int(enc.conv_kernel_size))
    w.add_uint32("fastconformer.encoder.subsampling_factor", int(enc.subsampling_factor))
    w.add_float32("fastconformer.encoder.norm_eps", float(model.encoder.layers[0].norm_out.eps))
    w.add_float32("fastconformer.encoder.pos_base", float(multi_head_attention.INF_VAL))
    w.add_float32("fastconformer.encoder.xscale", float(model.encoder.xscale or 1.0))
    w.add_float32("fastconformer.encoder.ff_factor", float(model.encoder.layers[0].fc_factor))
    use_bias = bool(model.encoder.layers[0].feed_forward1.use_bias)
    w.add_bool("fastconformer.encoder.use_bias", use_bias)
    w.add_string("fastconformer.encoder.attention", encoder.self_attention_model)

    tokenizer = model.tokenizer
    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString(tokenizer.tokenizer.serialized_model_proto())
    byte_pieces = {int(p.piece[3:5], 16): i for i, p in enumerate(proto.pieces) if p.type == proto.SentencePiece.BYTE}
    blank = int(decoding.blank_id)
    w.add_string("fastconformer.decoder.kind", "tdt")
    w.add_uint32("fastconformer.decoder.blank_id", blank)
    w.add_uint32("fastconformer.decoder.prediction_layers", int(dec.pred_rnn_layers))
    w.add_string("fastconformer.decoder.prediction", "kda")
    w.add_uint32("fastconformer.decoder.kda.num_heads", int(first.num_heads))
    w.add_float32("fastconformer.decoder.kda.norm_eps", float(network.norms[0].eps))
    w.add_float32("fastconformer.decoder.kda.gate_norm_eps", float(first.o_norm.eps))
    w.add_float32("fastconformer.decoder.kda.qk_norm_eps", 1e-6)
    w.add_bool("fastconformer.decoder.kda.final_norm", network.final_norm is not None)
    add_array("fastconformer.decoder.tdt.durations", durations, GGUFValueType.INT32)
    w.add_uint32("fastconformer.decoder.tdt.max_symbols", int(getattr(decoding.decoding, "max_symbols", None) or cfg.decoding.greedy.max_symbols))

    add_array("fastconformer.segment.separators", list(decoding.segment_seperators), GGUFValueType.STRING)
    add_array("fastconformer.segment.breaks", ["。", "？", "！", "?", "!"], GGUFValueType.STRING)
    add_array("fastconformer.tokenizer.tokens", [p.piece for p in proto.pieces], GGUFValueType.STRING)
    add_array("fastconformer.tokenizer.byte_pieces", [byte_pieces[b] for b in sorted(byte_pieces)], GGUFValueType.INT32)
    w.add_uint32("fastconformer.tokenizer.unknown_id", int(tokenizer.tokenizer.unk_id()))
    w.add_string("fastconformer.tokenizer.unknown_surface", proto.trainer_spec.unk_surface)
    w.add_bool("fastconformer.tokenizer.strip_leading_space", bool(proto.normalizer_spec.add_dummy_prefix or proto.normalizer_spec.remove_extra_whitespaces))
    add_array("fastconformer.tokenizer.punctuation", sorted(decoding.supported_punctuation or []), GGUFValueType.STRING)

    w.add_string("fastconformer.vocabulary.kind", "haas-asr")
    add_array("fastconformer.tokenizer.scores", [float(p.score) for p in proto.pieces], GGUFValueType.FLOAT32)
    add_array("fastconformer.tokenizer.charsmap", list(proto.normalizer_spec.precompiled_charsmap), GGUFValueType.UINT8)
    w.add_bool("fastconformer.tokenizer.add_dummy_prefix", bool(proto.normalizer_spec.add_dummy_prefix))
    w.add_bool("fastconformer.tokenizer.remove_extra_whitespaces", bool(proto.normalizer_spec.remove_extra_whitespaces))
    w.add_bool("fastconformer.tokenizer.escape_whitespaces", bool(proto.normalizer_spec.escape_whitespaces))
    defaults = BoostingTreeModelConfig()
    w.add_float32("fastconformer.vocabulary.context_score", float(boosting.CONTEXT_SCORE))
    w.add_float32("fastconformer.vocabulary.depth_scaling", float(boosting.DEPTH_SCALING))
    w.add_float32("fastconformer.vocabulary.unk_score", float(defaults.unk_score))
    w.add_float32("fastconformer.vocabulary.alpha", float(inspect.signature(Vocabulary).parameters["alpha"].default))
    w.add_float32("fastconformer.vocabulary.speech_rms", float(boosting.SPEECH_RMS))
    w.add_uint32("fastconformer.vocabulary.speech_frame", int(boosting.SPEECH_FRAME))

    sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    add = lambda name, data: w.add_tensor(name, np.ascontiguousarray(data, dtype=np.float32))

    add("frontend.window", sd["preprocessor.featurizer.window"])
    add("frontend.filterbank", sd["preprocessor.featurizer.fb"][0])
    s = "encoder.pre_encode."
    add("sub.conv.0.weight", sd[s + "conv.0.weight"])
    add("sub.conv.0.bias", sd[s + "conv.0.bias"])
    for i in range(1, int(np.log2(enc.subsampling_factor))):
        dw, pw = 3 * i - 1, 3 * i
        add(f"sub.conv.{i}.dw.weight", sd[s + f"conv.{dw}.weight"])
        add(f"sub.conv.{i}.dw.bias", sd[s + f"conv.{dw}.bias"])
        add(f"sub.conv.{i}.pw.weight", sd[s + f"conv.{pw}.weight"][:, :, 0, 0])
        add(f"sub.conv.{i}.pw.bias", sd[s + f"conv.{pw}.bias"])
    add("sub.out.weight", sd[s + "out.weight"])
    add("sub.out.bias", sd[s + "out.bias"])

    d = int(enc.d_model)
    for l in range(int(enc.n_layers)):
        a, o = f"encoder.layers.{l}.", f"blk.{l}."
        for ff in ("1", "2"):
            for part in ("weight", "bias"):
                add(o + f"ff{ff}_norm.{part}", sd[a + f"norm_feed_forward{ff}.{part}"])
            add(o + f"ff{ff}_up.weight", sd[a + f"feed_forward{ff}.linear1.weight"])
            add(o + f"ff{ff}_down.weight", sd[a + f"feed_forward{ff}.linear2.weight"])
            if use_bias:
                add(o + f"ff{ff}_up.bias", sd[a + f"feed_forward{ff}.linear1.bias"])
                add(o + f"ff{ff}_down.bias", sd[a + f"feed_forward{ff}.linear2.bias"])
        for part in ("weight", "bias"):
            add(o + f"attn_norm.{part}", sd[a + f"norm_self_att.{part}"])
        for x in ("q", "k", "v", "out"):
            add(o + f"attn_{x}.weight", sd[a + f"self_attn.linear_{x}.weight"])
            if use_bias:
                add(o + f"attn_{x}.bias", sd[a + f"self_attn.linear_{x}.bias"])
        add(o + "attn_pos.weight", sd[a + "self_attn.linear_pos.weight"])
        add(o + "attn_pos_bias_u", sd[a + "self_attn.pos_bias_u"])
        add(o + "attn_pos_bias_v", sd[a + "self_attn.pos_bias_v"])
        for part in ("weight", "bias"):
            add(o + f"conv_norm.{part}", sd[a + f"norm_conv.{part}"])
        pw1 = sd[a + "conv.pointwise_conv1.weight"][:, :, 0]
        add(o + "conv_pw1_a.weight", pw1[:d])
        add(o + "conv_pw1_gate.weight", pw1[d:])
        if use_bias:
            add(o + "conv_pw1_a.bias", sd[a + "conv.pointwise_conv1.bias"][:d])
            add(o + "conv_pw1_gate.bias", sd[a + "conv.pointwise_conv1.bias"][d:])
        bn = a + "conv.batch_norm."
        scale = sd[bn + "weight"] / np.sqrt(sd[bn + "running_var"] + model.encoder.layers[l].conv.batch_norm.eps)
        dw_bias = sd[a + "conv.depthwise_conv.bias"] if use_bias else 0
        add(o + "conv_dw.weight", sd[a + "conv.depthwise_conv.weight"][:, 0, :] * scale[:, None])
        add(o + "conv_dw.bias", (dw_bias - sd[bn + "running_mean"]) * scale + sd[bn + "bias"])
        add(o + "conv_pw2.weight", sd[a + "conv.pointwise_conv2.weight"][:, :, 0])
        if use_bias:
            add(o + "conv_pw2.bias", sd[a + "conv.pointwise_conv2.bias"])
        for part in ("weight", "bias"):
            add(o + f"out_norm.{part}", sd[a + f"norm_out.{part}"])

    add("pred.embed.weight", sd["decoder.prediction.embed.weight"])
    for l in range(int(dec.pred_rnn_layers)):
        r, o = f"decoder.prediction.dec_rnn.layers.{l}.", f"pred.kda.{l}."
        add(o + "norm.weight", sd[f"decoder.prediction.dec_rnn.norms.{l}.weight"])
        add(o + "norm.bias", sd[f"decoder.prediction.dec_rnn.norms.{l}.bias"])
        for x in ("q", "k", "v"):
            add(o + f"{x}.weight", sd[r + f"{x}_proj.weight"])
            add(o + f"{x}_conv.weight", sd[r + f"{x}_conv1d.weight"][:, 0, :])
        add(o + "f_a.weight", sd[r + "f_proj.0.weight"])
        add(o + "f_b.weight", sd[r + "f_proj.1.weight"])
        add(o + "b.weight", sd[r + "b_proj.weight"])
        add(o + "a_log", sd[r + "A_log"])
        add(o + "dt_bias", sd[r + "dt_bias"])
        add(o + "g_a.weight", sd[r + "g_proj.0.weight"])
        add(o + "g_b.weight", sd[r + "g_proj.1.weight"])
        add(o + "g_b.bias", sd[r + "g_proj.1.bias"])
        add(o + "o_norm.weight", sd[r + "o_norm.weight"])
        add(o + "o.weight", sd[r + "o_proj.weight"])
    if network.final_norm is not None:
        add("pred.norm.weight", sd["decoder.prediction.dec_rnn.final_norm.weight"])
        add("pred.norm.bias", sd["decoder.prediction.dec_rnn.final_norm.bias"])
    for x in ("enc", "pred"):
        add(f"joint.{x}.weight", sd[f"joint.{x}.weight"])
        add(f"joint.{x}.bias", sd[f"joint.{x}.bias"])
    add("joint.out.weight", sd["joint.joint_net.2.weight"])
    add("joint.out.bias", sd["joint.joint_net.2.bias"])

    label = size_label(*w.get_total_parameter_count())
    repo_url = f"https://huggingface.co/{HAAS_REPO}"
    w.add_name("Haas-ja-v1.0-live-mc")
    w.add_organization("third-intelligence")
    w.add_basename("Haas")
    w.add_size_label(label)
    w.add_finetune(finetune_tag)
    w.add_version("v1.0")
    w.add_license("Apache-2.0")
    w.add_source_url(f"{repo_url}/tree/{source_rev}")
    w.add_source_repo_url(repo_url)
    w.add_file_type(LlamaFileType.ALL_F32)
    w.add_languages(["ja"])
    w.kv_data[0] = dict(sorted(w.kv_data[0].items(), key=lambda item: not item[0].startswith("general.")))

    out_f32_path.parent.mkdir(parents=True, exist_ok=True)
    w.write_header_to_file(str(out_f32_path))
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[gguf] Wrote F32 GGUF: {out_f32_path} ({out_f32_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    return out_f32_path


def quantize_and_verify_gguf(
    f32_path: Path,
    q8_path: Path,
    model,
    val_items: list[dict],
    speech_sha256: str | None = None,
) -> dict:
    import numpy as np
    import soundfile as sf

    SPEECH_BIN_DIR.mkdir(parents=True, exist_ok=True)
    speech_bin = next((p for p in SPEECH_BIN_DIR.rglob("speech") if p.is_file()), None)
    if speech_bin is None or not os.access(speech_bin, os.X_OK):
        zpath = SPEECH_BIN_DIR / "speech.zip"
        print("[gguf] Downloading speech.cpp v0.11.2 Linux binary...", flush=True)
        try:
            digest = _download_atomic(SPEECH_RELEASE_URL, zpath, timeout=120.0, expected_sha256=speech_sha256)
            print(f"[gguf] Downloaded speech.zip (sha256={digest[:16]}...)", flush=True)
            _safe_extract_zip(zpath, SPEECH_BIN_DIR)
        finally:
            zpath.unlink(missing_ok=True)
        speech_bin = next((p for p in SPEECH_BIN_DIR.rglob("speech") if p.is_file()), None)
        if speech_bin is None:
            raise FileNotFoundError(f"Extracted speech.zip did not contain a 'speech' binary under {SPEECH_BIN_DIR}")
        speech_bin.chmod(0o755)

    sp_env = os.environ.copy()
    sp_env["LD_LIBRARY_PATH"] = f"{speech_bin.parent}:{sp_env.get('LD_LIBRARY_PATH', '')}"
    subprocess.run([str(speech_bin), "quantize", str(f32_path), str(q8_path), "--type", "q8_0"], check=True, env=sp_env)
    info = subprocess.check_output([str(speech_bin), "info", str(q8_path)], text=True, env=sp_env)
    print(f"[gguf] speech info:\n{info}", flush=True)

    # Parity check on 3 validation clips (PyTorch merged vs GGUF Q8_0)
    sample = val_items[:3]
    _, pt_hyps = greedy_eval(model, sample, batch_size=max(1, len(sample)))
    gguf_hyps = []
    parity_dir = f32_path.parent / "parity_wavs"
    parity_dir.mkdir(parents=True, exist_ok=True)
    try:
        for idx, it in enumerate(sample):
            y = load_mono_16k(it["audio_filepath"])
            wp = parity_dir / f"p{idx}.wav"
            sf.write(str(wp), np.clip(y, -1.0, 1.0), 16000, subtype="PCM_16")
            out = subprocess.check_output([str(speech_bin), "asr", str(q8_path), str(wp)], text=True, env=sp_env).strip()
            gguf_hyps.append(out)
    finally:
        shutil.rmtree(parity_dir, ignore_errors=True)
    parity_cer = compute_cer(pt_hyps, gguf_hyps)
    print(f"[gguf] PyTorch-vs-Q8_0 parity CER={parity_cer:.2f}% | PT={pt_hyps} | GGUF={gguf_hyps}", flush=True)
    return {
        "q8_bytes": q8_path.stat().st_size,
        "parity_cer": round(parity_cer, 3),
        "parity_cer_ratio": round(parity_cer / 100.0, 5),
        "pt_hyps": pt_hyps,
        "gguf_hyps": gguf_hyps,
    }


def _check_dataset_disjointness(
    mc_train: list[dict],
    mc_val: list[dict],
    forbid_substrings: list[str] | None = None,
) -> None:
    """Enforce strict train/val disjointness and optional forbidden-source guard (never relies on assert)."""
    if not mc_train or not mc_val:
        raise RuntimeError(f"Empty dataset split: mc_train={len(mc_train)}, mc_val={len(mc_val)}")

    train_paths = {str(Path(r["audio_filepath"]).resolve()) for r in mc_train}
    val_paths = {str(Path(r["audio_filepath"]).resolve()) for r in mc_val}
    path_overlap = train_paths & val_paths
    if path_overlap:
        sample = sorted(path_overlap)[:3]
        raise RuntimeError(f"DATA LEAKAGE DETECTED: {len(path_overlap)} audio file(s) appear in both train and val: {sample}")

    train_names = {Path(r["audio_filepath"]).name for r in mc_train}
    val_names = {Path(r["audio_filepath"]).name for r in mc_val}
    name_overlap = train_names & val_names
    if name_overlap:
        sample = sorted(name_overlap)[:3]
        raise RuntimeError(f"DATA LEAKAGE DETECTED: {len(name_overlap)} audio filename(s) overlap between train and val: {sample}")

    if forbid_substrings:
        for sub in forbid_substrings:
            sub_l = sub.strip().lower()
            if not sub_l:
                continue
            bad = [r.get("source", "") for r in (mc_train + mc_val) if sub_l in str(r.get("source", "")).lower()]
            if bad:
                raise RuntimeError(
                    f"DATA LEAKAGE DETECTED: {len(bad)} sample(s) matched forbidden source substring {sub!r} (e.g. {bad[0]!r})"
                )


def _make_length_bucketed_batches(items: list[dict], batch_size: int, rng: random.Random) -> list[list[dict]]:
    """Bucket utterances by duration (with small random jitter) to curb FP32 joint padding OOM, then shuffle batch order."""
    keyed = [
        (float(it.get("duration") or 0.0) + rng.uniform(-0.5, 0.5), rng.random(), it)
        for it in items
    ]
    keyed.sort(key=lambda x: (x[0], x[1]))
    ordered = [x[2] for x in keyed]
    batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
    rng.shuffle(batches)
    return batches


def _load_haas_model_pinned(haas_asr_mod, repo_id: str, target_rev: str) -> tuple[Any, str]:
    """Load Haas-ja-v1.0 pinning target_rev when supported, and return (model, actual_resolved_rev)."""
    sig = inspect.signature(haas_asr_mod.load_model)
    kwargs: dict[str, Any] = {"device": "cuda", "dtype": None}
    resolved_rev = target_rev
    if "revision" in sig.parameters:
        kwargs["revision"] = target_rev
        model = haas_asr_mod.load_model(repo_id, **kwargs)
        return model, resolved_rev

    # Fallback: try fetching exact pinned revision snapshot via huggingface_hub if load_model accepts local dir
    try:
        from huggingface_hub import HfApi, snapshot_download

        snap_dir = snapshot_download(repo_id=repo_id, revision=target_rev)
        try:
            model = haas_asr_mod.load_model(snap_dir, **kwargs)
            return model, target_rev
        except Exception:
            pass
        # Otherwise load from repo_id and record the actual remote HEAD revision
        try:
            info = HfApi().model_info(repo_id)
            if getattr(info, "sha", None):
                resolved_rev = str(info.sha)
        except Exception:
            pass
    except Exception:
        pass
    model = haas_asr_mod.load_model(repo_id, **kwargs)
    return model, resolved_rev


def main() -> int:
    ap = argparse.ArgumentParser(description="Live-MC LoRA fine-tune Haas-ja-v1.0 on Colab Pro + export Q8_0 GGUF.")
    ap.add_argument("--dataset-tar", type=Path, default=Path("/content/work/live_mc_dataset.tar.gz"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/work/out"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lora-dropout", type=float, default=0.10)
    ap.add_argument("--cheer-prob", type=float, default=0.45, help="Probability of mixing real cheering (+2..+16 dB)")
    ap.add_argument("--replay-train", type=int, default=240, help="Clean FLEURS ja_jp replay count (~25%% mix)")
    ap.add_argument("--replay-val", type=int, default=60, help="Clean FLEURS ja_jp anti-forgetting val count")
    ap.add_argument("--fleurs-replay", type=int, default=None, help="Override FLEURS replay train count (pass 0 to disable replay completely)")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=Path, default=None, help="Optional path to saved best_lora.pt checkpoint to resume from")
    ap.add_argument("--forbid-source-substr", action="append", default=[], help="Optional forbidden substring in train/val source metadata (repeatable)")
    ap.add_argument("--speech-sha256", type=str, default=os.environ.get("LCS_SPEECH_SHA256"), help="Optional expected SHA-256 of speech.cpp release zip")
    ap.add_argument("--max-parity-cer", type=float, default=5.0, help="Max allowed PyTorch-vs-GGUF parity CER in percent (default: 5.0; fail before deleting F32)")
    ap.add_argument("--allow-stock-export", action="store_true", help="Allow exporting GGUF even if best_ep == 0 (no epoch beat stock baseline)")
    ap.add_argument("--dry-run", action="store_true", help="Validate CLI and exit immediately without GPU")
    args = ap.parse_args()

    if args.batch_size < 1 or args.grad_accum < 1:
        raise SystemExit(f"--batch-size and --grad-accum must be >= 1 (got batch_size={args.batch_size}, grad_accum={args.grad_accum})")
    if args.fleurs_replay is not None:
        args.replay_train = max(0, int(args.fleurs_replay))
        if args.fleurs_replay == 0:
            args.replay_val = 0

    if args.dry_run:
        print(json.dumps({
            "dry_run": True, "rank": args.rank, "alpha": args.alpha,
            "lr": args.lr, "epochs": args.epochs, "max_parity_cer": args.max_parity_cer,
        }))
        return 0

    bootstrap_haas_env()

    # Fail-fast export dependency verification before training starts
    from gguf import GGUFWriter  # noqa: F401
    from sentencepiece import sentencepiece_model_pb2  # noqa: F401
    import haas_asr
    import numpy as np
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir = args.out_dir / "dataset"
    extracted_marker = ds_dir / ".extracted_ok"
    if not (extracted_marker.exists() and (ds_dir / "train_manifest.jsonl").exists() and (ds_dir / "val_manifest.jsonl").exists()):
        if ds_dir.exists():
            shutil.rmtree(ds_dir)
        ds_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar(args.dataset_tar, ds_dir)
        atomic_write_text(extracted_marker, f"extracted_at={time.time():.0f}\n")

    def load_manifest(p: Path) -> list[dict]:
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        for r in rows:
            ap_p = Path(r["audio_filepath"])
            if not ap_p.is_absolute():
                r["audio_filepath"] = str(ds_dir / ap_p)
        return rows

    mc_train = load_manifest(ds_dir / "train_manifest.jsonl")
    mc_val = load_manifest(ds_dir / "val_manifest.jsonl")
    _check_dataset_disjointness(mc_train, mc_val, forbid_substrings=args.forbid_source_substr)

    cheering_bank = []
    for p in sorted((ds_dir / "cheering_flac").glob("*.flac")):
        y = load_mono_16k(p)
        if len(y) >= 16000:
            cheering_bank.append(y)
    print(f"[data] MC train={len(mc_train)}, MC val={len(mc_val)}, cheering_clips={len(cheering_bank)}", flush=True)

    fleurs_train, fleurs_val = load_fleurs_ja_replay(args.out_dir / "fleurs_cache", args.replay_train, args.replay_val, args.seed)
    train_all = mc_train + fleurs_train
    print(f"[data] Combined train={len(train_all)} (MC={len(mc_train)} + FLEURS={len(fleurs_train)}) | GPU={torch.cuda.get_device_name(0)}", flush=True)

    # Load Stock Haas-ja-v1.0 in FP32 master weights; keep frozen KDA decoder in native bf16 during
    # train/eval (restoring exact FP32 copy before GGUF export) so Triton KDA kernels match Haas-ASR.
    model, resolved_rev = _load_haas_model_pinned(haas_asr, HAAS_REPO, HAAS_REV)
    print(f"[model] Loaded {HAAS_REPO} (rev={resolved_rev})", flush=True)
    # Disable CUDA-graph decoding during LoRA training/eval so updated LoRA weights are never shadowed by stale graphs.
    try:
        from omegaconf import open_dict
        with open_dict(model.cfg.decoding):
            model.cfg.decoding.greedy.use_cuda_graph_decoder = False
        model.change_decoding_strategy(model.cfg.decoding)
    except Exception as e:
        print(f"[warn] Could not disable cuda graph decoder via config ({e}); trying computer hook.", flush=True)
        dc = getattr(getattr(model.decoding, "decoding", None), "decoding_computer", None)
        if dc is not None and hasattr(dc, "disable_cuda_graphs"):
            dc.disable_cuda_graphs()
    orig_decoder_sd = {k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()}
    model.decoder.to(dtype=torch.bfloat16)
    model.decoder.prediction["dec_rnn"].dropout.p = 0.0

    # Epoch 0 baseline evaluation
    base_mc_clean, _ = greedy_eval(model, mc_val, batch_size=args.batch_size)
    base_mc_cheer, _ = greedy_eval(model, mc_val, batch_size=args.batch_size, cheering_bank=cheering_bank, fixed_snr_db=4.0)
    base_ja_clean, _ = greedy_eval(model, fleurs_val, batch_size=args.batch_size) if fleurs_val else (0.0, [])
    base_score = 0.60 * base_mc_cheer + 0.30 * base_mc_clean + 0.10 * base_ja_clean
    print(f"[eval ep=0 STOCK] mc_clean={base_mc_clean:.2f}% | mc_cheer4dB={base_mc_cheer:.2f}% | ja_clean={base_ja_clean:.2f}% | score={base_score:.2f}", flush=True)

    LoRALinearCls = inject_lora(model, r=args.rank, alpha=args.alpha, dropout=args.lora_dropout, include_ffn=True, include_joint_enc=True)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = math.ceil(math.ceil(len(train_all) / args.batch_size) / args.grad_accum)
    total_steps = max(1, steps_per_ep * args.epochs)
    warmup_steps = max(5, int(0.10 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    tokenizer = model.tokenizer
    tdt_blank = int(model.decoding.blank_id)
    tdt_durations = [int(d) for d in model.cfg.loss.tdt_kwargs.durations]
    tdt_sigma = float(model.cfg.loss.tdt_kwargs.get("sigma", 0.0))
    rng = random.Random(args.seed + 7)

    def get_lora_state() -> dict:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    def load_lora_state(st: dict) -> None:
        cur = model.state_dict()
        for k, v in st.items():
            cur[k].copy_(v.to(cur[k].device))

    def save_best_ckpt(path: Path, ep_num: int, score_val: float, state_dict: dict) -> None:
        tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
        try:
            torch.save(
                {"best_epoch": ep_num, "best_score": score_val, "rank": args.rank, "alpha": args.alpha, "state_dict": state_dict},
                tmp,
            )
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    best_ckpt_path = args.out_dir / "best_lora.pt"
    best_score = base_score
    best_ep = 0
    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        load_lora_state(ckpt["state_dict"])
        best_ep = int(ckpt.get("best_epoch", 0))
        if "best_score" in ckpt:
            best_score = min(best_score, float(ckpt["best_score"]))
        print(f"[resume] Loaded LoRA checkpoint {args.resume} (best_ep={best_ep}, best_score={best_score:.2f})", flush=True)
    best_state = get_lora_state()
    history = [{"epoch": 0, "mc_clean": round(base_mc_clean, 3), "mc_cheer4db": round(base_mc_cheer, 3), "ja_clean": round(base_ja_clean, 3), "score": round(base_score, 3)}]
    no_improve = 0
    global_step = 0

    def _step_accumulated(accum_n: int) -> None:
        nonlocal global_step
        if accum_n <= 0:
            return
        if accum_n > 1:
            inv = 1.0 / float(accum_n)
            for p in lora_params:
                if p.grad is not None:
                    p.grad.mul_(inv)
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        batches = _make_length_bucketed_batches(train_all, args.batch_size, rng)
        model.train()
        model.preprocessor.eval()
        model.decoder.eval()
        # CRITICAL: Keep all encoder BatchNorm layers in eval() so running_mean/var never drift before GGUF BN folding!
        for m in model.encoder.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.eval()

        ep_loss, n_batches, accum_count = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for bi, batch in enumerate(batches):
            wavs, toks = [], []
            for it in batch:
                y = load_mono_16k(it["audio_filepath"])
                if cheering_bank and rng.random() < args.cheer_prob:
                    y = mix_cheering(y, cheering_bank, rng.uniform(2.0, 16.0), rng)
                gain = 10.0 ** (rng.uniform(-6.0, 3.0) / 20.0)
                y = np.clip(y * gain, -0.99, 0.99).astype(np.float32)
                ids = tokenizer.text_to_ids(it["text"])
                if not ids:
                    continue
                wavs.append(y)
                toks.append(ids)
            if not wavs:
                continue

            max_w = max(len(w) for w in wavs)
            max_t = max(len(t) for t in toks)
            x = torch.zeros((len(wavs), max_w), dtype=torch.float32, device="cuda")
            xl = torch.tensor([len(w) for w in wavs], dtype=torch.long, device="cuda")
            y_t = torch.zeros((len(toks), max_t), dtype=torch.long, device="cuda")
            y_l = torch.tensor([len(t) for t in toks], dtype=torch.long, device="cuda")
            for idx, (w, t) in enumerate(zip(wavs, toks)):
                x[idx, : len(w)] = torch.from_numpy(w)
                y_t[idx, : len(t)] = torch.tensor(t, dtype=torch.long)

            with torch.no_grad():
                proc, proc_len = model.preprocessor(input_signal=x, length=xl)
            if getattr(model, "spec_augmentation", None) is not None:
                proc = model.spec_augmentation(input_spec=proc, length=proc_len)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                enc, enc_len = model.encoder(audio_signal=proc, length=proc_len)
                with torch.no_grad():
                    dec_out, _, _ = model.decoder(targets=y_t, target_length=y_l)
                # Raw joint logits [B, T, U+1, V+1+D]; encoder/decoder outputs are channel-first.
                acts = model.joint.joint(enc.transpose(1, 2), dec_out.transpose(1, 2).to(enc.dtype))
            loss = tdt_loss(acts, y_t, enc_len, y_l, blank=tdt_blank, durations=tdt_durations, sigma=tdt_sigma)
            del acts

            if not torch.isfinite(loss):
                print(f"[warn] Non-finite loss at ep={ep} batch={bi}; resetting accum window (dropped {accum_count} micro-batch(es)).", flush=True)
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                continue

            loss.backward()
            ep_loss += float(loss.item())
            n_batches += 1
            accum_count += 1
            if accum_count >= args.grad_accum:
                _step_accumulated(accum_count)
                accum_count = 0

        # Flush any partial tail accumulation window scaled by its exact micro-batch count
        if accum_count > 0:
            _step_accumulated(accum_count)
            accum_count = 0

        mc_c, _ = greedy_eval(model, mc_val, batch_size=args.batch_size)
        mc_n, _ = greedy_eval(model, mc_val, batch_size=args.batch_size, cheering_bank=cheering_bank, fixed_snr_db=4.0)
        ja_c, _ = greedy_eval(model, fleurs_val, batch_size=args.batch_size) if fleurs_val else (0.0, [])
        score = 0.60 * mc_n + 0.30 * mc_c + 0.10 * ja_c
        ja_guard_ok = (not fleurs_val) or (ja_c <= base_ja_clean + 1.0)
        rec = {
            "epoch": ep, "loss": round(ep_loss / max(1, n_batches), 4), "lr": round(scheduler.get_last_lr()[0], 7),
            "mc_clean": round(mc_c, 3), "mc_cheer4db": round(mc_n, 3), "ja_clean": round(ja_c, 3),
            "score": round(score, 3), "ja_guard_ok": ja_guard_ok, "sec": round(time.perf_counter() - t_ep, 1),
        }
        history.append(rec)
        tag = ""
        if ja_guard_ok and score < best_score - 0.05:
            best_score, best_ep, best_state, no_improve = score, ep, get_lora_state(), 0
            save_best_ckpt(best_ckpt_path, best_ep, best_score, best_state)
            tag = " *BEST*"
        else:
            no_improve += 1
        print(f"[eval ep={ep}/{args.epochs}] loss={rec['loss']:.3f} mc_clean={mc_c:.2f}% mc_cheer4dB={mc_n:.2f}% ja_clean={ja_c:.2f}% score={score:.2f} ({rec['sec']}s){tag}", flush=True)
        if no_improve >= args.patience:
            print(f"[train] Early stopping at epoch {ep} (best={best_ep}, score={best_score:.2f})", flush=True)
            break

    if best_ep == 0 and not args.allow_stock_export:
        summary = {
            "best_epoch": 0,
            "best_score": round(best_score, 3),
            "baseline_score": round(base_score, 3),
            "exported": False,
            "reason": "no_epoch_improved_over_stock",
            "source_rev": resolved_rev,
            "train_clips": len(train_all),
            "mc_train_clips": len(mc_train),
            "fleurs_replay_clips": len(fleurs_train),
            "cheering_clips": len(cheering_bank),
            "lora_rank": args.rank,
            "lora_alpha": args.alpha,
            "lr": args.lr,
            "total_sec": round(time.perf_counter() - t0, 1),
            "history": history,
        }
        atomic_write_json(args.out_dir / "train_summary.json", summary)
        print(
            f"[ERROR] No epoch beat stock baseline ({base_score:.2f}) under ja_guard; "
            f"skipping -live-mc GGUF export (pass --allow-stock-export to override).",
            file=sys.stderr, flush=True,
        )
        return 1

    # Restore best LoRA checkpoint, save adapter, merge cleanly into FP32 nn.Linear, export GGUF Q8_0
    load_lora_state(best_state)
    save_best_ckpt(args.out_dir / "haas_live_mc_lora.pt", best_ep, best_score, best_state)
    n_merged = unwrap_and_merge_lora(model, LoRALinearCls)
    print(f"[merge] Merged {n_merged} LoRALinear layers into stock FP32 weights (best_epoch={best_ep}).", flush=True)
    # Restore bit-exact FP32 frozen decoder weights before GGUF export, then switch back to bf16 for parity eval
    model.decoder.to(dtype=torch.float32)
    model.decoder.load_state_dict(orig_decoder_sd)

    f32_path = args.out_dir / "Haas-616M-ja-v1.0-live-mc-F32.gguf"
    q8_path = args.out_dir / "Haas-616M-ja-v1.0-live-mc-Q8_0.gguf"
    export_haas_f32_gguf(model, f32_path, source_rev=resolved_rev)
    model.decoder.to(dtype=torch.bfloat16)
    q_info = quantize_and_verify_gguf(f32_path, q8_path, model, mc_val, speech_sha256=args.speech_sha256)

    parity_cer = float(q_info["parity_cer"])
    # Support threshold passed either as percentage (e.g. 5.0 -> 5%) or fraction when <= 1.0?
    # Note: compute_cer returns percentage (0..100). Threshold is in percent (default 5.0%).
    parity_passed = bool(parity_cer <= args.max_parity_cer)
    q_info["max_parity_cer"] = args.max_parity_cer
    q_info["parity_passed"] = parity_passed

    summary = {
        "best_epoch": best_ep,
        "best_score": round(best_score, 3),
        "baseline_score": round(base_score, 3),
        "exported": parity_passed,
        "source_rev": resolved_rev,
        "train_clips": len(train_all),
        "mc_train_clips": len(mc_train),
        "fleurs_replay_clips": len(fleurs_train),
        "cheering_clips": len(cheering_bank),
        "lora_rank": args.rank,
        "lora_alpha": args.alpha,
        "lr": args.lr,
        "total_sec": round(time.perf_counter() - t0, 1),
        "gguf_q8": q_info,
        "history": history,
    }
    atomic_write_json(args.out_dir / "train_summary.json", summary)

    if not parity_passed:
        print(
            f"[ERROR] GGUF Q8_0 parity check FAILED: parity_cer={parity_cer:.2f}% > max_parity_cer={args.max_parity_cer:.2f}%. "
            f"Preserving F32 GGUF at {f32_path} for inspection!",
            file=sys.stderr, flush=True,
        )
        return 2

    f32_path.unlink(missing_ok=True)  # keep disk clean only after parity gate passes
    print(f"[DONE] Total elapsed={summary['total_sec']}s | best_ep={best_ep} | parity_cer={parity_cer:.2f}% | Q8_0={q8_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
