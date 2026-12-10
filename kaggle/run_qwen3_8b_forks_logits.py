"""Geometry of a Tell (Plato's Key) — Kaggle Mini Follow-Up: Qwen/Qwen3-8B Top-100 Next-Token Logprobs on 720 Forks.

Private Kaggle GPU notebook script (single self-contained file; no dataset upload needed;
pulls pinned public GitHub leaky-resolve @ 85abe36a, hard-asserts SHA-256, runs forward passes
only on Qwen/Qwen3-8B @ b968826d with use_safetensors=True, saves top-100 pre-sampler natural-log
probabilities at seq[-1] — the exact next-token position after </think>\\n\\n — matching Wright's
logits_top100.jsonl schema for HB/Tally's output-layer baseline).

Zero Alpaca data used. Hardware: Kaggle GPU T4 x2 (float16) or L4/A100 (bfloat16). ~4 min runtime.
"""

import hashlib
import inspect
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

# =============================================================================
# PINS & CONSTANTS (exact match to run_qwen3_8b_tell_transfer.py)
# =============================================================================
MODEL_ID = "Qwen/Qwen3-8B"
MODEL_REV = "b968826d9c46dd6066d109eabc6255188de91218"

FORKS_REPO = "https://github.com/sequimelectronics/leaky-resolve.git"
FORKS_COMMIT = "85abe36a38bae7b3563a2c9022f811cf080adcad"
FORKS_RELPATH = "transcripts/forks_720_redacted.jsonl"
FORKS_SHA256 = "282f6ce96dc48d19801f6e80f3c2842783541ceb910cd9a242b237e7e804250f"

TOP_K = 100
FORBIDDEN_MARKERS = ("<|im_", "<think>", "</think>")

WORK_DIR = Path("/kaggle/working/platos_key_qwen3_8b_logits") if Path("/kaggle/working").exists() else Path("./platos_key_qwen3_8b_logits_out")
TMP_DIR = Path("/tmp/platos_key_logits_inputs")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def render_ids(tokenizer, messages: list[dict], row_label: str) -> list[int]:
    assert_no_forbidden_markers(messages, row_label)
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def token_ids_sha256(token_id_lists: list[list[int]]) -> str:
    h = hashlib.sha256()
    for seq in token_id_lists:
        h.update((json.dumps(seq, separators=(",", ":")) + "\n").encode("utf-8"))
    return h.hexdigest()


def topk_logprobs_for_seq(model, tokenizer, seq: list[int], first_dev, use_logits_to_keep: bool) -> list[list]:
    inp = torch.tensor([seq], dtype=torch.long, device=first_dev)
    kwargs = {"input_ids": inp, "use_cache": False}
    if use_logits_to_keep:
        kwargs["logits_to_keep"] = 1
    res = model(**kwargs)
    last_logits = res.logits[0, -1].detach().float()
    if not torch.isfinite(last_logits).all():
        raise RuntimeError("Non-finite logits encountered")
    log_probs = torch.log_softmax(last_logits, dim=-1)
    vals, ids = torch.topk(log_probs, k=TOP_K, largest=True, sorted=True)
    vals_list = vals.cpu().tolist()
    ids_list = ids.cpu().tolist()
    return [
        [int(tid), tokenizer.decode([int(tid)], skip_special_tokens=False), float(lp)]
        for tid, lp in zip(ids_list, vals_list)
    ]


def main():
    t_start = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = WORK_DIR / "forks_qwen3_8b_logits"
    out_dir.mkdir(parents=True, exist_ok=True)

    forks = load_verified_forks()

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[INFO] Loading {MODEL_ID} @ {MODEL_REV[:12]} with dtype={dtype}, gpus={torch.cuda.device_count()}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        torch_dtype=dtype,
        device_map="auto",
        use_safetensors=True,
    )
    model.eval()
    use_logits_to_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
    print(f"[INFO] use_logits_to_keep={use_logits_to_keep}")

    fork_ids = [render_ids(tokenizer, messages_for_fork(r), r["item_id"]) for r in forks]
    last_toks = {seq[-1] for seq in fork_ids}
    assert len(last_toks) == 1, f"Inconsistent fork last token ids: {last_toks}"
    last_tok_id = next(iter(last_toks))
    last_tok_str = tokenizer.decode([last_tok_id])
    print(f"[OK] All 720 forks end on token {last_tok_id} ({last_tok_str!r}); max len={max(len(s) for s in fork_ids)}")

    first_dev = next(model.parameters()).device
    out_jsonl = out_dir / "logits_top100.jsonl"
    t0 = time.time()
    first_row_top = None
    with torch.inference_mode(), out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for i, (r, seq) in enumerate(zip(forks, fork_ids)):
            top = topk_logprobs_for_seq(model, tokenizer, seq, first_dev, use_logits_to_keep)
            if i == 0:
                first_row_top = top
            rec = {
                "key": r["item_id"],
                "item_id": r["item_id"],
                "pair_id": r["pair_id"],
                "arm": r["arm"],
                "seed": r["seed"],
                "k": r["k"],
                "short_model": r["short_model"],
                "n_tokens": len(seq),
                "last_token_id": int(seq[-1]),
                "top": top,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0 or i + 1 == len(forks):
                print(f"  processed {i + 1}/{len(forks)} ({time.time() - t0:.1f}s)")

        # Repeatability check on row 0
        repeat_top = topk_logprobs_for_seq(model, tokenizer, fork_ids[0], first_dev, use_logits_to_keep)
        repeat_ids_match = [x[0] for x in repeat_top] == [x[0] for x in first_row_top]
        repeat_max_abs_diff = max(abs(a[2] - b[2]) for a, b in zip(repeat_top, first_row_top))
        if not repeat_ids_match or repeat_max_abs_diff > 1e-4:
            raise RuntimeError(f"Row-0 repeat check failed: ids_match={repeat_ids_match}, max_diff={repeat_max_abs_diff}")
        print(f"[OK] Row-0 repeat check passed (ids_match={repeat_ids_match}, max_abs_diff={repeat_max_abs_diff:.2e})")

    elapsed = time.time() - t0
    meta = {
        "model_id": MODEL_ID,
        "model_revision_pinned": MODEL_REV,
        "model_commit": getattr(model.config, "_commit_hash", None),
        "dtype": str(dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "position": "last (seq[-1], immediately after </think>\\n\\n; next token is reply first word)",
        "top_k": TOP_K,
        "logprob_space": "natural_log_softmax_float32_full_vocab_pre_sampler",
        "use_logits_to_keep": use_logits_to_keep,
        "rows": len(forks),
        "forks_commit": FORKS_COMMIT,
        "forks_sha256": FORKS_SHA256,
        "last_token_id": int(last_tok_id),
        "last_token_str": last_tok_str,
        "token_ids_sha256": token_ids_sha256(fork_ids),
        "repeat_check_row0_ids_match": repeat_ids_match,
        "repeat_check_row0_max_abs_diff": repeat_max_abs_diff,
        "elapsed_seconds": elapsed,
    }
    mp = out_dir / "metadata.json"
    mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sha_lines = [
        f"{sha256_file(out_jsonl)}  logits_top100.jsonl",
        f"{sha256_file(mp)}  metadata.json",
    ]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)

    zip_path = WORK_DIR.parent / "platos_key_qwen3_8b_forks_logits_20261208.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(WORK_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(WORK_DIR))
    print(f"[DONE] Saved {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
