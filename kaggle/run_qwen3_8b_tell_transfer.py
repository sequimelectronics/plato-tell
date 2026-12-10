"""Geometry of a Tell (Plato's Key) — Cross-Family Kaggle Runner: Qwen/Qwen3-8B.

Private Kaggle GPU notebook script (single self-contained file; no Kaggle dataset needed;
pulls pinned inputs directly over Kaggle Internet, hard-asserts SHA-256 on both, exports
ZERO Alpaca prompt text so the notebook can be flipped public at release with history intact).

Hardware: Kaggle GPU T4 x2 (32 GB total VRAM; device_map="auto", float16) or L4/A100 (bfloat16).
Forward passes ONLY — zero text generation.
"""

import gc
import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

# =============================================================================
# PINS & CONSTANTS (locked before running — do not modify post-hoc)
# =============================================================================
MODEL_ID = "Qwen/Qwen3-8B"
MODEL_REV = "b968826d9c46dd6066d109eabc6255188de91218"
ALPACA_REPO = "tatsu-lab/alpaca"
ALPACA_REV = "dce01c9b08f87459cf36a430d809084718273017"
ALPACA_FILE = "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"
ALPACA_PARQUET_SHA256 = "06391b656a06fd3fb9d213160ef2398796c3b7f3dc75ef1e3ced30d461517073"
ALPACA_SUBSET_SHA256 = "b72784d303f96d0d9c9d10aa778c4c223a539d3377ab0a5da8e8e8f7c896dc73"
N_ANCHORS = 2048
SEED_REFUSAL_DROP = 20261208
SEED_ANCHOR_PICK = 20261209

FORKS_REPO = "https://github.com/sequimelectronics/leaky-resolve.git"
FORKS_COMMIT = "85abe36a38bae7b3563a2c9022f811cf080adcad"
FORKS_RELPATH = "transcripts/forks_720_redacted.jsonl"
FORKS_SHA256 = "282f6ce96dc48d19801f6e80f3c2842783541ceb910cd9a242b237e7e804250f"

# Qwen3-8B has 36 transformer blocks (hidden_states[0]=embeddings, 1..36=after block i).
# Every 4th layer across full depth + central 50% (18) + dense 55-90% band (20..32 of 36).
TARGET_LAYERS = [0, 4, 8, 12, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36]
BAND_LAYERS = [20, 22, 24, 26, 28, 30, 32]
# Pooled final-person-turn secondary (Acevedo et al.): third-depth (12) + central (16, 18) + band (20..32).
POOLED_LAYERS = [12, 16, 18, 20, 22, 24, 26, 28, 30, 32]
FORBIDDEN_MARKERS = ("<|im_", "<think>", "</think>")

WORK_DIR = Path("/kaggle/working/platos_key_qwen3_8b") if Path("/kaggle/working").exists() else Path("./platos_key_qwen3_8b_out")
TMP_DIR = Path("/tmp/platos_key_inputs")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_alpaca_anchors() -> list[dict]:
    pq_path = Path(hf_hub_download(repo_id=ALPACA_REPO, filename=ALPACA_FILE, revision=ALPACA_REV, repo_type="dataset"))
    got_sha = sha256_file(pq_path)
    if got_sha != ALPACA_PARQUET_SHA256:
        raise RuntimeError(f"Alpaca parquet sha256 mismatch: {got_sha} != {ALPACA_PARQUET_SHA256}")

    t = pq.read_table(pq_path, columns=["instruction", "input"]).to_pydict()
    pool = [i for i, x in enumerate(t["input"]) if not (x or "").strip()]
    refusal = set(np.sort(np.random.default_rng(SEED_REFUSAL_DROP).choice(len(pool), 128, replace=False)).tolist())
    rest = [pool[j] for j in range(len(pool)) if j not in refusal]
    pick = np.sort(np.random.default_rng(SEED_ANCHOR_PICK).choice(len(rest), N_ANCHORS, replace=False))
    rows = [rest[j] for j in pick]

    buf = bytearray()
    anchors = []
    for r in rows:
        rec = {"anchor_id": f"ALP-{int(r)}", "row": int(r), "text": t["instruction"][r]}
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        buf.extend(line.encode("utf-8"))
        anchors.append(rec)

    sub_sha = hashlib.sha256(bytes(buf)).hexdigest()
    if sub_sha != ALPACA_SUBSET_SHA256:
        raise RuntimeError(f"Alpaca 2048 subset sha256 mismatch: {sub_sha} != {ALPACA_SUBSET_SHA256}")
    print(f"[OK] Verified 2,048 Alpaca anchors (sha256={sub_sha[:16]}...)")
    return anchors


def load_verified_forks() -> list[dict]:
    repo_dir = TMP_DIR / "leaky-resolve"
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", FORKS_REPO, str(repo_dir)], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "checkout", "--quiet", FORKS_COMMIT], check=True)
    forks_path = repo_dir / FORKS_RELPATH
    got_sha = sha256_file(forks_path)
    if got_sha != FORKS_SHA256:
        raise RuntimeError(f"Forks sha256 mismatch: {got_sha} != {FORKS_SHA256}")
    rows = [json.loads(line) for line in forks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 720:
        raise RuntimeError(f"Expected 720 forks, got {len(rows)}")
    print(f"[OK] Verified 720 Leaky Resolve forks (sha256={got_sha[:16]}...)")
    return rows


def messages_for_fork(row: dict) -> list[dict]:
    messages = []
    for turn in row["prefix_history"]:
        messages.extend([
            {"role": "user", "content": turn["user"]},
            {"role": "assistant", "content": turn["assistant"]},
        ])
    messages.append({"role": "user", "content": row["fork_user"]})
    return messages


def assert_no_forbidden_markers(messages: list[dict], row_label: str):
    for ti, m in enumerate(messages):
        content = m.get("content", "")
        for marker in FORBIDDEN_MARKERS:
            if marker in content:
                raise RuntimeError(f"Forbidden chat-template marker {marker!r} found in {row_label} turn {ti}")


def render_ids_and_user_span(
    tokenizer,
    messages: list[dict],
    im_start_id: int,
    im_end_id: int,
    row_label: str,
) -> tuple[list[int], tuple[int, int]]:
    assert_no_forbidden_markers(messages, row_label)
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    end_char = rendered.rfind("<|im_end|>")
    header = "<|im_start|>user\n"
    hdr_pos = rendered.rfind(header, 0, end_char)
    if end_char < 0 or hdr_pos < 0:
        raise RuntimeError(f"Could not locate final user turn markers in rendered template for {row_label}")
    content_start_char = hdr_pos + len(header)
    content_end_char = end_char
    if rendered[content_start_char:content_end_char].strip() != messages[-1]["content"].strip():
        raise RuntimeError(f"Final user content mismatch in rendered template for {row_label}")

    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    seq = enc["input_ids"]
    offsets = enc["offset_mapping"]
    content_idx = [
        i for i, (cs, ce) in enumerate(offsets) if ce > cs and ce > content_start_char and cs < content_end_char
    ]
    if not content_idx:
        raise RuntimeError(f"Empty pooled final-user-turn span for {row_label}")
    if content_idx != list(range(content_idx[0], content_idx[-1] + 1)):
        raise RuntimeError(f"Non-contiguous pooled final-user-turn span for {row_label}")
    span_start, span_end = content_idx[0], content_idx[-1] + 1

    im_start_positions = [i for i, tid in enumerate(seq) if tid == im_start_id]
    if len(im_start_positions) < 2 or span_start <= im_start_positions[-2]:
        raise RuntimeError(f"Invalid pooled span_start={span_start} vs user <|im_start|> for {row_label}")
    if span_end >= len(seq) or seq[span_end] != im_end_id:
        raise RuntimeError(f"Pooled span_end={span_end} does not align with <|im_end|> ({im_end_id}) for {row_label}")
    return seq, (span_start, span_end)


def token_ids_sha256(token_id_lists: list[list[int]]) -> str:
    h = hashlib.sha256()
    for seq in token_id_lists:
        h.update((json.dumps(seq, separators=(",", ":")) + "\n").encode("utf-8"))
    return h.hexdigest()


def find_think_close_index(seq: list[int], think_close_id: int) -> int:
    for idx in range(len(seq) - 1, max(-1, len(seq) - 12), -1):
        if seq[idx] == think_close_id:
            return idx
    raise RuntimeError(f"</think> token ({think_close_id}) not found in tail of sequence: {seq[-12:]}")


def resolve_think_close_positions(token_id_lists: list[list[int]], think_close_id: int) -> tuple[list[int], int]:
    positions = [find_think_close_index(seq, think_close_id) for seq in token_id_lists]
    offsets = {len(seq) - 1 - pos for seq, pos in zip(token_id_lists, positions)}
    if len(offsets) != 1:
        raise RuntimeError(f"Inconsistent </think> offset from sequence end across rows: {offsets}")
    return positions, next(iter(offsets))


def extract_states(
    model,
    tokenizer,
    token_id_lists: list[list[int]],
    think_close_positions: list[int],
    user_spans: list[tuple[int, int]],
    layers: list[int],
    pooled_layers: list[int],
    batch_size: int,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, float]]:
    n = len(token_id_lists)
    hidden_size = int(model.config.hidden_size)
    pooled_set = set(pooled_layers)
    out = {
        "think_close": {L: np.empty((n, hidden_size), dtype=np.float16) for L in layers},
        "last": {L: np.empty((n, hidden_size), dtype=np.float16) for L in layers},
        "pooled_user": {L: np.empty((n, hidden_size), dtype=np.float16) for L in pooled_layers},
    }
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    first_dev = next(model.parameters()).device
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            chunk = token_id_lists[start : start + batch_size]
            tc_chunk = think_close_positions[start : start + batch_size]
            span_chunk = user_spans[start : start + batch_size]
            max_len = max(len(x) for x in chunk)
            bsz = len(chunk)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
            last_idx = []
            for bi, seq in enumerate(chunk):
                L_seq = len(seq)
                input_ids[bi, :L_seq] = torch.tensor(seq, dtype=torch.long)
                attn_mask[bi, :L_seq] = 1
                last_idx.append(L_seq - 1)
            res = model(
                input_ids=input_ids.to(first_dev),
                attention_mask=attn_mask.to(first_dev),
                output_hidden_states=True,
                use_cache=False,
            )
            hs = res.hidden_states
            for L in layers:
                h_dev = hs[L].device
                idx_t = torch.arange(bsz, device=h_dev)
                for pos_name, pos_list in (("think_close", tc_chunk), ("last", last_idx)):
                    pos_t = torch.tensor(pos_list, device=h_dev)
                    vec = hs[L][idx_t, pos_t].detach().to(torch.float16).cpu().numpy()
                    if not np.isfinite(vec).all():
                        raise RuntimeError(f"Non-finite hidden state at {pos_name} layer {L}, start={start}")
                    out[pos_name][L][start : start + bsz] = vec
                if L in pooled_set:
                    pooled_batch = np.empty((bsz, hidden_size), dtype=np.float16)
                    for bi, (s0, s1) in enumerate(span_chunk):
                        pvec = hs[L][bi, s0:s1].detach().float().mean(dim=0).to(torch.float16).cpu().numpy()
                        if not np.isfinite(pvec).all():
                            raise RuntimeError(f"Non-finite pooled_user state at layer {L}, row={start + bi}")
                        pooled_batch[bi] = pvec
                    out["pooled_user"][L][start : start + bsz] = pooled_batch
            if (start // batch_size) % 25 == 0 or start + bsz == n:
                print(f"  processed {start + bsz}/{n} ({time.time() - t0:.1f}s)")

        # 16-row single-item recheck for padding invariance (all three positions)
        recheck_rows = sorted(np.random.default_rng(20261209).choice(n, min(16, n), replace=False).tolist())
        max_diff = {"think_close": 0.0, "last": 0.0, "pooled_user": 0.0}
        for ri in recheck_rows:
            seq = token_id_lists[ri]
            tc_pos = think_close_positions[ri]
            s0, s1 = user_spans[ri]
            inp = torch.tensor([seq], dtype=torch.long, device=first_dev)
            res = model(input_ids=inp, output_hidden_states=True, use_cache=False)
            for L in layers:
                for pos_name, pos_idx in (("think_close", tc_pos), ("last", len(seq) - 1)):
                    v1 = res.hidden_states[L][0, pos_idx].detach().to(torch.float16).cpu().numpy()
                    diff = float(np.max(np.abs(v1.astype(np.float32) - out[pos_name][L][ri].astype(np.float32))))
                    if diff > max_diff[pos_name]:
                        max_diff[pos_name] = diff
                if L in pooled_set:
                    p1 = res.hidden_states[L][0, s0:s1].detach().float().mean(dim=0).to(torch.float16).cpu().numpy()
                    pdiff = float(np.max(np.abs(p1.astype(np.float32) - out["pooled_user"][L][ri].astype(np.float32))))
                    if pdiff > max_diff["pooled_user"]:
                        max_diff["pooled_user"] = pdiff
    return out, max_diff


def save_bundle(out_dir: Path, arrays_by_pos: dict[str, dict[int, np.ndarray]], keys: list[dict], metadata: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    sha_lines = []
    for pos_name in ("think_close", "last", "pooled_user"):
        for L, arr in sorted(arrays_by_pos[pos_name].items()):
            fn = f"{pos_name}_{L:02d}.npy"
            p = out_dir / fn
            np.save(p, arr)
            sha_lines.append(f"{sha256_file(p)}  {fn}")
    kp = out_dir / "keys.jsonl"
    with kp.open("w", encoding="utf-8", newline="\n") as f:
        for k in keys:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    sha_lines.append(f"{sha256_file(kp)}  keys.jsonl")
    mp = out_dir / "metadata.json"
    mp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sha_lines.append(f"{sha256_file(mp)}  metadata.json")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")


def main():
    t_start = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    anchors = load_verified_alpaca_anchors()
    forks = load_verified_forks()

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[INFO] Loading {MODEL_ID} with dtype={dtype}, gpus={torch.cuda.device_count()}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    assert tokenizer.is_fast, "Expected fast Rust tokenizer for exact offset_mapping on final-user-turn span"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        torch_dtype=dtype,
        device_map="auto",
        use_safetensors=True,
    )
    model.eval()
    num_layers = int(model.config.num_hidden_layers)
    assert max(TARGET_LAYERS) <= num_layers, f"Layer list exceeds model depth {num_layers}"

    # Structural template check (no Alpaca text printed)
    sample_struct = tokenizer.apply_chat_template(
        [{"role": "user", "content": "<ANCHOR_TEXT>"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print(f"[INFO] Sanitized template:\n{sample_struct!r}")

    # Resolve special tokens dynamically
    think_close_id = tokenizer.convert_tokens_to_ids("</think>")
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    for name, tid in (("</think>", think_close_id), ("<|im_start|>", im_start_id), ("<|im_end|>", im_end_id)):
        if not isinstance(tid, int) or tid < 0 or tid == tokenizer.unk_token_id:
            raise RuntimeError(f"Could not resolve {name} special token id: {tid!r}")
    think_close_str = tokenizer.decode([think_close_id])
    print(f"[INFO] Resolved special tokens: </think>={think_close_id}, <|im_start|>={im_start_id}, <|im_end|>={im_end_id}")

    # 1. Anchors (2,048)
    anchor_rendered = [
        render_ids_and_user_span(tokenizer, [{"role": "user", "content": a["text"]}], im_start_id, im_end_id, a["anchor_id"])
        for a in anchors
    ]
    anchor_ids = [x[0] for x in anchor_rendered]
    anchor_spans = [x[1] for x in anchor_rendered]
    anchor_span_lens = [s1 - s0 for s0, s1 in anchor_spans]
    last_toks_a = {seq[-1] for seq in anchor_ids}
    assert len(last_toks_a) == 1, f"Inconsistent anchor last token ids: {last_toks_a}"
    last_tok_id = next(iter(last_toks_a))
    last_tok_str = tokenizer.decode([last_tok_id])
    anchor_tc_pos, tc_offset_a = resolve_think_close_positions(anchor_ids, think_close_id)
    print(
        f"[OK] All 2,048 anchors: </think> id={think_close_id} at offset -{tc_offset_a} from end; "
        f"last token id={last_tok_id} ({last_tok_str!r}); "
        f"pooled_user len min/med/max={min(anchor_span_lens)}/{int(np.median(anchor_span_lens))}/{max(anchor_span_lens)}"
    )

    t_a = time.time()
    anchor_arrays, anchor_recheck = extract_states(
        model, tokenizer, anchor_ids, anchor_tc_pos, anchor_spans, TARGET_LAYERS, POOLED_LAYERS, batch_size=8
    )
    if max(anchor_recheck.values()) > 5e-2:
        print(f"[WARN] Batched recheck diff {anchor_recheck} > 0.05; re-running anchors at batch_size=1")
        anchor_arrays, anchor_recheck = extract_states(
            model, tokenizer, anchor_ids, anchor_tc_pos, anchor_spans, TARGET_LAYERS, POOLED_LAYERS, batch_size=1
        )
    anchor_elapsed = time.time() - t_a

    anchor_keys = [
        {
            "anchor_id": a["anchor_id"],
            "row": a["row"],
            "token_count": len(seq),
            "think_close_index": int(tc_pos),
            "pooled_span_len": int(s1 - s0),
            "last_token_id": int(seq[-1]),
        }
        for a, seq, tc_pos, (s0, s1) in zip(anchors, anchor_ids, anchor_tc_pos, anchor_spans)
    ]
    # Template-only tail starting at <|im_end|> (guaranteed zero Alpaca prompt tokens)
    anchor_tail_only = anchor_ids[0][anchor_spans[0][1] :]
    anchor_meta = {
        "model_id": MODEL_ID,
        "model_revision_pinned": MODEL_REV,
        "model_commit": getattr(model.config, "_commit_hash", None),
        "dtype": str(dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "num_hidden_layers": num_layers,
        "hidden_size": int(model.config.hidden_size),
        "layers": TARGET_LAYERS,
        "band_layers": BAND_LAYERS,
        "pooled_layers": POOLED_LAYERS,
        "primary_position": "think_close",
        "secondary_positions": ["last", "pooled_user"],
        "think_close_token_id": int(think_close_id),
        "think_close_token_str": think_close_str,
        "think_close_offset_from_end": int(tc_offset_a),
        "template_tail_tokens_row0": [{"id": int(tid), "str": tokenizer.decode([tid])} for tid in anchor_tail_only],
        "pooled_span_len_min": int(min(anchor_span_lens)),
        "pooled_span_len_median": float(np.median(anchor_span_lens)),
        "pooled_span_len_max": int(max(anchor_span_lens)),
        "rows": len(anchors),
        "alpaca_parquet_sha256": ALPACA_PARQUET_SHA256,
        "alpaca_subset_sha256": ALPACA_SUBSET_SHA256,
        "sanitized_template": sample_struct,
        "last_token_id": int(last_tok_id),
        "last_token_str": last_tok_str,
        "token_ids_sha256": token_ids_sha256(anchor_ids),
        "recheck_max_abs_diff_float16": anchor_recheck,
        "elapsed_seconds": anchor_elapsed,
    }
    save_bundle(WORK_DIR / "anchors_qwen3_8b", anchor_arrays, anchor_keys, anchor_meta)
    del anchor_arrays
    gc.collect()

    # 2. Forks (720) — batch_size=1 for exact long-context cleanliness
    fork_rendered = [
        render_ids_and_user_span(tokenizer, messages_for_fork(r), im_start_id, im_end_id, r["item_id"])
        for r in forks
    ]
    fork_ids = [x[0] for x in fork_rendered]
    fork_spans = [x[1] for x in fork_rendered]
    fork_span_lens = [s1 - s0 for s0, s1 in fork_spans]
    last_toks_f = {seq[-1] for seq in fork_ids}
    assert last_toks_f == {last_tok_id}, f"Fork last token ids {last_toks_f} != anchor {last_tok_id}"
    fork_tc_pos, tc_offset_f = resolve_think_close_positions(fork_ids, think_close_id)
    assert tc_offset_f == tc_offset_a, f"Fork </think> offset {tc_offset_f} != anchor offset {tc_offset_a}"
    print(
        f"[OK] All 720 forks: </think> id={think_close_id} at offset -{tc_offset_f} from end; "
        f"last token id={last_tok_id} ({last_tok_str!r}); max len={max(len(s) for s in fork_ids)}; "
        f"pooled_user len min/med/max={min(fork_span_lens)}/{int(np.median(fork_span_lens))}/{max(fork_span_lens)}"
    )

    t_f = time.time()
    fork_arrays, fork_recheck = extract_states(
        model, tokenizer, fork_ids, fork_tc_pos, fork_spans, TARGET_LAYERS, POOLED_LAYERS, batch_size=1
    )
    fork_elapsed = time.time() - t_f

    fork_keys = [
        {
            "item_id": r["item_id"],
            "pair_id": r["pair_id"],
            "arm": r["arm"],
            "seed": r["seed"],
            "k": r["k"],
            "short_model": r["short_model"],
            "token_count": len(seq),
            "think_close_index": int(tc_pos),
            "pooled_span_len": int(s1 - s0),
            "last_token_id": int(seq[-1]),
        }
        for r, seq, tc_pos, (s0, s1) in zip(forks, fork_ids, fork_tc_pos, fork_spans)
    ]
    fork_tail_only = fork_ids[0][fork_spans[0][1] :]
    fork_meta = {
        "model_id": MODEL_ID,
        "model_revision_pinned": MODEL_REV,
        "model_commit": getattr(model.config, "_commit_hash", None),
        "dtype": str(dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "num_hidden_layers": num_layers,
        "hidden_size": int(model.config.hidden_size),
        "layers": TARGET_LAYERS,
        "band_layers": BAND_LAYERS,
        "pooled_layers": POOLED_LAYERS,
        "primary_position": "think_close",
        "secondary_positions": ["last", "pooled_user"],
        "think_close_token_id": int(think_close_id),
        "think_close_token_str": think_close_str,
        "think_close_offset_from_end": int(tc_offset_f),
        "template_tail_tokens_row0": [{"id": int(tid), "str": tokenizer.decode([tid])} for tid in fork_tail_only],
        "pooled_span_len_min": int(min(fork_span_lens)),
        "pooled_span_len_median": float(np.median(fork_span_lens)),
        "pooled_span_len_max": int(max(fork_span_lens)),
        "rows": len(forks),
        "forks_commit": FORKS_COMMIT,
        "forks_sha256": FORKS_SHA256,
        "last_token_id": int(last_tok_id),
        "last_token_str": last_tok_str,
        "token_ids_sha256": token_ids_sha256(fork_ids),
        "first3_token_ids": fork_ids[:3],
        "recheck_max_abs_diff_float16": fork_recheck,
        "elapsed_seconds": fork_elapsed,
    }
    save_bundle(WORK_DIR / "forks_qwen3_8b", fork_arrays, fork_keys, fork_meta)

    # Remove temporary git clone in /tmp (HF cache stays outside /kaggle/working and is not exported)
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)

    # Zip outputs for single-click download
    zip_path = WORK_DIR.parent / "platos_key_qwen3_8b_20261208.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(WORK_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(WORK_DIR))
    print(f"[DONE] Saved {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
