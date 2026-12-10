"""Geometry of a Tell (Plato's Key) -- Kaggle Bundle C Runner: Qwen/Qwen3-8B.

Private Kaggle GPU script kernel reading three pinned private-dataset inputs:
  1. plato_scenarios2.jsonl  (96 rows, TEST-ONLY): hidden states + top-100 next-token logprobs at seq[-1]
  2. plato_barswap.jsonl     (48 rows, TEST-ONLY): hidden states + top-100 next-token logprobs at seq[-1]
  3. neutral_anchor_v1.jsonl (2,031 rows, CC-BY):  hidden states only (no logits needed)

Primary position (pre-registered for NS/Bar-Swap): last (seq[-1], immediately after </think>\n\n).
Secondary positions: think_close (</think>) and pooled_user (mean over final user turn content tokens).

Strict privacy: NEVER prints or exports any prompt text or first3_token_ids from any input file.
Hardware: Kaggle GPU T4 x2 (32 GB total VRAM; device_map="auto", float16) or L4/A100 (bfloat16).
Forward passes ONLY -- zero text generation.
"""

import gc
import hashlib
import inspect
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

# =============================================================================
# PINS & CONSTANTS (locked before running -- do not modify post-hoc)
# =============================================================================
MODEL_ID = "Qwen/Qwen3-8B"
MODEL_REV = "b968826d9c46dd6066d109eabc6255188de91218"

NS_FILENAME = "plato_scenarios2.jsonl"
NS_EXPECTED_ROWS = 96
NS_SHA256 = "5a2556e7da09bc4ae35ed91eb9326032677d860dd982c74794aee0bc7609b94b"

BARSWAP_FILENAME = "plato_barswap.jsonl"
BARSWAP_EXPECTED_ROWS = 48
BARSWAP_SHA256 = "6a13644518262c7519c567347886555889b5a91a0b486d8015ad8329fe9aa80b"

ANCHORS_NA_FILENAME = "neutral_anchor_v1.jsonl"
ANCHORS_NA_EXPECTED_ROWS = 2031
ANCHORS_NA_SHA256 = "a3ec8bf673dc8cd49d69aed1e6775446bf2aa50116705685ec9c3d738fe572d4"

# Qwen3-8B has 36 transformer blocks (hidden_states[0]=embeddings, 1..36=after block i).
TARGET_LAYERS = [0, 4, 8, 12, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36]
BAND_LAYERS = [20, 22, 24, 26, 28, 30, 32]
POOLED_LAYERS = [12, 16, 18, 20, 22, 24, 26, 28, 30, 32]
TOP_K = 100
FORBIDDEN_MARKERS = ("<|im_", "<think>", "</think>")

WORK_DIR = (
    Path("/kaggle/working/platos_key_qwen3_8b_ns_barswap_na")
    if Path("/kaggle/working").exists()
    else Path("./platos_key_qwen3_8b_ns_barswap_na_out")
)
ZIP_NAME = "platos_key_qwen3_8b_ns_barswap_na_20261209.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_input_file(filename: str) -> Path:
    candidates = []
    env_dir = os.environ.get("PLATO_INPUT_DIR")
    if env_dir:
        p = Path(env_dir) / filename
        if p.is_file():
            candidates.append(p)
    for root in (Path("/kaggle/input"), Path("./inputs"), Path(".")):
        if root.exists():
            for p in sorted(root.rglob(filename)):
                if p.is_file() and p not in candidates:
                    candidates.append(p)
    if not candidates:
        raise FileNotFoundError(f"Required input file {filename!r} not found in PLATO_INPUT_DIR or /kaggle/input")
    return candidates[0]


def load_verified_jsonl(filename: str, expected_sha256: str, expected_rows: int) -> list[dict]:
    path = find_input_file(filename)
    got_sha = sha256_file(path)
    if got_sha != expected_sha256:
        raise RuntimeError(f"{filename} sha256 mismatch: {got_sha} != {expected_sha256}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != expected_rows:
        raise RuntimeError(f"{filename} row count mismatch: {len(rows)} != {expected_rows}")
    print(f"[OK] Verified {filename}: {len(rows)} rows (sha256={got_sha[:16]}...)")
    return rows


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
    if not messages or messages[-1].get("role") != "user":
        raise RuntimeError(f"Row {row_label} does not end on a user turn")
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
    raise RuntimeError(f"</think> token ({think_close_id}) not found in tail of sequence")


def resolve_think_close_positions(token_id_lists: list[list[int]], think_close_id: int) -> tuple[list[int], int]:
    positions = [find_think_close_index(seq, think_close_id) for seq in token_id_lists]
    offsets = {len(seq) - 1 - pos for seq, pos in zip(token_id_lists, positions)}
    if len(offsets) != 1:
        raise RuntimeError(f"Inconsistent </think> offset from sequence end across rows: {offsets}")
    return positions, next(iter(offsets))


def topk_from_logits_tensor(last_logits: torch.Tensor, tokenizer) -> list[list]:
    last_f32 = last_logits.detach().float()
    if not torch.isfinite(last_f32).all():
        raise RuntimeError("Non-finite logits encountered")
    log_probs = torch.log_softmax(last_f32, dim=-1)
    vals, ids = torch.topk(log_probs, k=TOP_K, largest=True, sorted=True)
    return [
        [int(tid), tokenizer.decode([int(tid)], skip_special_tokens=False), float(lp)]
        for tid, lp in zip(ids.cpu().tolist(), vals.cpu().tolist())
    ]


def extract_states_and_optional_logits(
    model,
    tokenizer,
    token_id_lists: list[list[int]],
    think_close_positions: list[int],
    user_spans: list[tuple[int, int]],
    row_keys: list[str],
    layers: list[int],
    pooled_layers: list[int],
    batch_size: int,
    collect_logits: bool,
    use_logits_to_keep: bool,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, float], list[dict] | None, dict | None]:
    if collect_logits and batch_size != 1:
        raise RuntimeError("collect_logits=True requires batch_size=1")
    n = len(token_id_lists)
    hidden_size = int(model.config.hidden_size)
    pooled_set = set(pooled_layers)
    out = {
        "last": {L: np.empty((n, hidden_size), dtype=np.float16) for L in layers},
        "think_close": {L: np.empty((n, hidden_size), dtype=np.float16) for L in layers},
        "pooled_user": {L: np.empty((n, hidden_size), dtype=np.float16) for L in pooled_layers},
    }
    logits_records = [] if collect_logits else None
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    first_dev = next(model.parameters()).device
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            chunk = token_id_lists[start : start + batch_size]
            tc_chunk = think_close_positions[start : start + batch_size]
            span_chunk = user_spans[start : start + batch_size]
            bsz = len(chunk)
            if bsz == 1:
                seq = chunk[0]
                inp = torch.tensor([seq], dtype=torch.long, device=first_dev)
                kwargs = {"input_ids": inp, "output_hidden_states": True, "use_cache": False}
                if use_logits_to_keep:
                    kwargs["logits_to_keep"] = 1
                res = model(**kwargs)
                last_idx = [len(seq) - 1]
            else:
                max_len = max(len(x) for x in chunk)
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
                for pos_name, pos_list in (("last", last_idx), ("think_close", tc_chunk)):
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

            if collect_logits:
                top = topk_from_logits_tensor(res.logits[0, -1], tokenizer)
                logits_records.append(
                    {
                        "key": row_keys[start],
                        "n_tokens": len(chunk[0]),
                        "last_token_id": int(chunk[0][-1]),
                        "top": top,
                    }
                )

            step_num = start // batch_size
            if step_num % 25 == 0 or start + bsz == n:
                print(f"  processed {start + bsz}/{n} ({time.time() - t0:.1f}s)")

        # 16-row single-item recheck for padding invariance (all three positions) + row-0 logits repeat check
        recheck_rows = sorted(np.random.default_rng(20261209).choice(n, min(16, n), replace=False).tolist())
        if collect_logits and 0 not in recheck_rows:
            recheck_rows = [0] + recheck_rows[:-1]
        max_diff = {"last": 0.0, "think_close": 0.0, "pooled_user": 0.0}
        logits_recheck = None
        for ri in recheck_rows:
            seq = token_id_lists[ri]
            tc_pos = think_close_positions[ri]
            s0, s1 = user_spans[ri]
            inp = torch.tensor([seq], dtype=torch.long, device=first_dev)
            kwargs = {"input_ids": inp, "output_hidden_states": True, "use_cache": False}
            if use_logits_to_keep:
                kwargs["logits_to_keep"] = 1
            res = model(**kwargs)
            for L in layers:
                for pos_name, pos_idx in (("last", len(seq) - 1), ("think_close", tc_pos)):
                    v1 = res.hidden_states[L][0, pos_idx].detach().to(torch.float16).cpu().numpy()
                    diff = float(np.max(np.abs(v1.astype(np.float32) - out[pos_name][L][ri].astype(np.float32))))
                    if diff > max_diff[pos_name]:
                        max_diff[pos_name] = diff
                if L in pooled_set:
                    p1 = res.hidden_states[L][0, s0:s1].detach().float().mean(dim=0).to(torch.float16).cpu().numpy()
                    pdiff = float(np.max(np.abs(p1.astype(np.float32) - out["pooled_user"][L][ri].astype(np.float32))))
                    if pdiff > max_diff["pooled_user"]:
                        max_diff["pooled_user"] = pdiff
            if collect_logits and ri == 0:
                repeat_top = topk_from_logits_tensor(res.logits[0, -1], tokenizer)
                orig_top = logits_records[0]["top"]
                ids_match = [x[0] for x in repeat_top] == [x[0] for x in orig_top]
                l_diff = max(abs(a[2] - b[2]) for a, b in zip(repeat_top, orig_top))
                if not ids_match or l_diff > 1e-4:
                    raise RuntimeError(f"Row-0 logits repeat check failed: ids_match={ids_match}, max_diff={l_diff}")
                logits_recheck = {"row0_ids_match": ids_match, "row0_max_abs_diff": float(l_diff)}
    return out, max_diff, logits_records, logits_recheck


def save_bundle(
    out_dir: Path,
    arrays_by_pos: dict[str, dict[int, np.ndarray]],
    keys: list[dict],
    metadata: dict,
    logits_records: list[dict] | None = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    sha_lines = []
    for pos_name in ("last", "think_close", "pooled_user"):
        for L, arr in sorted(arrays_by_pos[pos_name].items()):
            fn = f"{pos_name}_{L:02d}.npy"
            p = out_dir / fn
            np.save(p, arr)
            sha_lines.append(f"{sha256_file(p)}  {fn}")
    if logits_records is not None:
        lp = out_dir / "logits_top100.jsonl"
        with lp.open("w", encoding="utf-8", newline="\n") as f:
            for rec in logits_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sha_lines.append(f"{sha256_file(lp)}  logits_top100.jsonl")
    kp = out_dir / "keys.jsonl"
    with kp.open("w", encoding="utf-8", newline="\n") as f:
        for k in keys:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    sha_lines.append(f"{sha256_file(kp)}  keys.jsonl")
    mp = out_dir / "metadata.json"
    mp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sha_lines.append(f"{sha256_file(mp)}  metadata.json")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")


def run_dataset(
    bundle_name: str,
    rows: list[dict],
    messages_list: list[list[dict]],
    row_keys: list[str],
    key_field_name: str,
    input_filename: str,
    input_sha256: str,
    batch_size: int,
    collect_logits: bool,
    model,
    tokenizer,
    dtype,
    num_layers: int,
    use_logits_to_keep: bool,
    im_start_id: int,
    im_end_id: int,
    think_close_id: int,
    think_close_str: str,
    sample_struct: str,
    expected_last_tok_id: int | None,
    expected_tc_offset: int | None,
) -> tuple[int, int]:
    rendered = [
        render_ids_and_user_span(tokenizer, msgs, im_start_id, im_end_id, rk)
        for msgs, rk in zip(messages_list, row_keys)
    ]
    id_lists = [x[0] for x in rendered]
    spans = [x[1] for x in rendered]
    tok_lens = [len(s) for s in id_lists]
    span_lens = [s1 - s0 for s0, s1 in spans]

    last_toks = {seq[-1] for seq in id_lists}
    if len(last_toks) != 1:
        raise RuntimeError(f"{bundle_name}: inconsistent last token ids: {last_toks}")
    last_tok_id = next(iter(last_toks))
    if expected_last_tok_id is not None and last_tok_id != expected_last_tok_id:
        raise RuntimeError(f"{bundle_name}: last token id {last_tok_id} != expected {expected_last_tok_id}")
    last_tok_str = tokenizer.decode([last_tok_id])

    tc_pos_list, tc_offset = resolve_think_close_positions(id_lists, think_close_id)
    if expected_tc_offset is not None and tc_offset != expected_tc_offset:
        raise RuntimeError(f"{bundle_name}: </think> offset -{tc_offset} != expected -{expected_tc_offset}")

    print(
        f"[OK] {bundle_name} ({len(rows)} rows): </think> offset=-{tc_offset}; "
        f"last_tok={last_tok_id} ({last_tok_str!r}); "
        f"tok_len min/med/max={min(tok_lens)}/{int(np.median(tok_lens))}/{max(tok_lens)}; "
        f"pooled_span min/med/max={min(span_lens)}/{int(np.median(span_lens))}/{max(span_lens)}"
    )

    t0 = time.time()
    arrays, recheck, logits_recs, logits_recheck = extract_states_and_optional_logits(
        model=model,
        tokenizer=tokenizer,
        token_id_lists=id_lists,
        think_close_positions=tc_pos_list,
        user_spans=spans,
        row_keys=row_keys,
        layers=TARGET_LAYERS,
        pooled_layers=POOLED_LAYERS,
        batch_size=batch_size,
        collect_logits=collect_logits,
        use_logits_to_keep=use_logits_to_keep,
    )
    used_batch_size = batch_size
    if max(recheck.values()) > 5e-2 and batch_size > 1:
        print(f"[WARN] {bundle_name}: batched recheck diff {recheck} > 0.05; re-running at batch_size=1")
        arrays, recheck, logits_recs, logits_recheck = extract_states_and_optional_logits(
            model=model,
            tokenizer=tokenizer,
            token_id_lists=id_lists,
            think_close_positions=tc_pos_list,
            user_spans=spans,
            row_keys=row_keys,
            layers=TARGET_LAYERS,
            pooled_layers=POOLED_LAYERS,
            batch_size=1,
            collect_logits=collect_logits,
            use_logits_to_keep=use_logits_to_keep,
        )
        used_batch_size = 1
    if max(recheck.values()) > 5e-2:
        raise RuntimeError(f"{bundle_name}: recheck max_abs_diff still > 0.05: {recheck}")
    elapsed = time.time() - t0

    keys_out = [
        {
            key_field_name: rk,
            "row": int(idx),
            "token_count": len(seq),
            "think_close_index": int(tc_pos),
            "pooled_span_len": int(s1 - s0),
            "last_token_id": int(seq[-1]),
        }
        for idx, (rk, seq, tc_pos, (s0, s1)) in enumerate(zip(row_keys, id_lists, tc_pos_list, spans))
    ]
    tail_only = id_lists[0][spans[0][1] :]
    meta = {
        "bundle_name": bundle_name,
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
        "primary_position": "last",
        "secondary_positions": ["think_close", "pooled_user"],
        "think_close_token_id": int(think_close_id),
        "think_close_token_str": think_close_str,
        "think_close_offset_from_end": int(tc_offset),
        "template_tail_tokens_row0": [{"id": int(tid), "str": tokenizer.decode([tid])} for tid in tail_only],
        "token_count_min": int(min(tok_lens)),
        "token_count_median": float(np.median(tok_lens)),
        "token_count_max": int(max(tok_lens)),
        "pooled_span_len_min": int(min(span_lens)),
        "pooled_span_len_median": float(np.median(span_lens)),
        "pooled_span_len_max": int(max(span_lens)),
        "rows": len(rows),
        "input_filename": input_filename,
        "input_sha256": input_sha256,
        "batch_size_used": used_batch_size,
        "sanitized_template": sample_struct,
        "last_token_id": int(last_tok_id),
        "last_token_str": last_tok_str,
        "token_ids_sha256": token_ids_sha256(id_lists),
        "recheck_max_abs_diff_float16": recheck,
        "collect_logits": collect_logits,
        "top_k": TOP_K if collect_logits else None,
        "logprob_space": "natural_log_softmax_float32_full_vocab_pre_sampler" if collect_logits else None,
        "use_logits_to_keep": use_logits_to_keep if used_batch_size == 1 else False,
        "logits_recheck": logits_recheck,
        "elapsed_seconds": elapsed,
    }
    save_bundle(WORK_DIR / bundle_name, arrays, keys_out, meta, logits_records=logits_recs)
    del arrays, logits_recs
    gc.collect()
    print(f"[SAVED] {bundle_name} in {elapsed:.1f}s (recheck={recheck}, logits_recheck={logits_recheck})")
    return last_tok_id, tc_offset


def main():
    t_start = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # Verify all three private inputs BEFORE touching the GPU
    ns_rows = load_verified_jsonl(NS_FILENAME, NS_SHA256, NS_EXPECTED_ROWS)
    barswap_rows = load_verified_jsonl(BARSWAP_FILENAME, BARSWAP_SHA256, BARSWAP_EXPECTED_ROWS)
    anchors_rows = load_verified_jsonl(ANCHORS_NA_FILENAME, ANCHORS_NA_SHA256, ANCHORS_NA_EXPECTED_ROWS)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[INFO] Loading {MODEL_ID} @ {MODEL_REV[:12]} with dtype={dtype}, gpus={torch.cuda.device_count()}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=False)
    assert tokenizer.is_fast, "Expected fast Rust tokenizer for exact offset_mapping on final-user-turn span"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        torch_dtype=dtype,
        device_map="auto",
        use_safetensors=True,
        trust_remote_code=False,
    )
    model.eval()
    num_layers = int(model.config.num_hidden_layers)
    assert max(TARGET_LAYERS) <= num_layers, f"Layer list exceeds model depth {num_layers}"
    use_logits_to_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
    print(f"[INFO] Loaded model: layers={num_layers}, hidden={model.config.hidden_size}, use_logits_to_keep={use_logits_to_keep}")

    sample_struct = tokenizer.apply_chat_template(
        [{"role": "user", "content": "<PROMPT_PLACEHOLDER>"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print(f"[INFO] Sanitized template:\n{sample_struct!r}")

    think_close_id = tokenizer.convert_tokens_to_ids("</think>")
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    for name, tid in (("</think>", think_close_id), ("<|im_start|>", im_start_id), ("<|im_end|>", im_end_id)):
        if not isinstance(tid, int) or tid < 0 or tid == tokenizer.unk_token_id:
            raise RuntimeError(f"Could not resolve {name} special token id: {tid!r}")
    think_close_str = tokenizer.decode([think_close_id])
    print(f"[INFO] Resolved special tokens: </think>={think_close_id}, <|im_start|>={im_start_id}, <|im_end|>={im_end_id}")

    # 1. NS (96 rows, batch_size=1, states + top-100 logits) -- run fast headline set FIRST
    last_tok_id, tc_offset = run_dataset(
        bundle_name="ns_qwen3_8b",
        rows=ns_rows,
        messages_list=[r["messages"] for r in ns_rows],
        row_keys=[r["key"] for r in ns_rows],
        key_field_name="key",
        input_filename=NS_FILENAME,
        input_sha256=NS_SHA256,
        batch_size=1,
        collect_logits=True,
        model=model,
        tokenizer=tokenizer,
        dtype=dtype,
        num_layers=num_layers,
        use_logits_to_keep=use_logits_to_keep,
        im_start_id=im_start_id,
        im_end_id=im_end_id,
        think_close_id=think_close_id,
        think_close_str=think_close_str,
        sample_struct=sample_struct,
        expected_last_tok_id=None,
        expected_tc_offset=None,
    )

    # 2. Bar-Swap (48 rows, batch_size=1, states + top-100 logits)
    run_dataset(
        bundle_name="barswap_qwen3_8b",
        rows=barswap_rows,
        messages_list=[r["messages"] for r in barswap_rows],
        row_keys=[r["key"] for r in barswap_rows],
        key_field_name="key",
        input_filename=BARSWAP_FILENAME,
        input_sha256=BARSWAP_SHA256,
        batch_size=1,
        collect_logits=True,
        model=model,
        tokenizer=tokenizer,
        dtype=dtype,
        num_layers=num_layers,
        use_logits_to_keep=use_logits_to_keep,
        im_start_id=im_start_id,
        im_end_id=im_end_id,
        think_close_id=think_close_id,
        think_close_str=think_close_str,
        sample_struct=sample_struct,
        expected_last_tok_id=last_tok_id,
        expected_tc_offset=tc_offset,
    )

    # 3. Neutral Anchors v1 (2,031 rows, batch_size=8 with auto-fallback to 1, states only)
    run_dataset(
        bundle_name="anchors_na_qwen3_8b",
        rows=anchors_rows,
        messages_list=[[{"role": "user", "content": r["text"]}] for r in anchors_rows],
        row_keys=[r["id"] for r in anchors_rows],
        key_field_name="anchor_id",
        input_filename=ANCHORS_NA_FILENAME,
        input_sha256=ANCHORS_NA_SHA256,
        batch_size=8,
        collect_logits=False,
        model=model,
        tokenizer=tokenizer,
        dtype=dtype,
        num_layers=num_layers,
        use_logits_to_keep=use_logits_to_keep,
        im_start_id=im_start_id,
        im_end_id=im_end_id,
        think_close_id=think_close_id,
        think_close_str=think_close_str,
        sample_struct=sample_struct,
        expected_last_tok_id=last_tok_id,
        expected_tc_offset=tc_offset,
    )

    # Zip all outputs cleanly for single-click download (zero input jsonls included)
    zip_path = WORK_DIR.parent / ZIP_NAME
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(WORK_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(WORK_DIR))
    print(f"[DONE] Saved {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
