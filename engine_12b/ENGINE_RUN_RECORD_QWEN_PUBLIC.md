# Qwen3-8B read two ways: engine run record (public)

Purpose: a reviewer noted that the paper's source model was read in 4-bit through llama.cpp while every target was
read in bfloat16 through transformers, and that the effect of that difference on a state had not been measured. Here
one model, Qwen3-8B, is read both ways on the same 720 fork rows and the same token ids. (The direct check on the
source model itself, the 12B read in bfloat16, is in `scripts/tell_bf16_12b_695.py` and its raw file.)

## The local 4-bit read (2026-12-10)
- Program: `tm-layer-readings`, the reader in this folder, unchanged (program sha256
  `f1c9901545c13af3a3991a44f2f8a0c2720110debcfab867ecbb959131505e04`). It needs no change for Qwen: llama.cpp's Qwen3
  model code names each block's output and the final normed state as its Gemma code does.
- Model file: `qwen3-8b-instruct-Q4_K_M.gguf`, sha256
  `54fffa050078e984116639c83dfb64b5aa6d4cd474e018b076777c632bbccccd`, 5,027,784,224 bytes: bartowski's Q4_K_M
  quantization of `Qwen/Qwen3-8B` (GGUF header: name "Qwen3 8B", 36 blocks, width 4,096). The header records no source
  commit. So the 4-bit side is that quantizer plus llama.cpp commit ddf48f85c (release b12024).
- Input: `items/qwen_forks_items_ids.txt`, the exact token ids the bfloat16 run used (`Qwen/Qwen3-8B` revision
  `b968826d9c46dd6066d109eabc6255188de91218`, chat template with thinking disabled and the generation prompt added;
  the cloud run's own hash of its ids matched). 720 rows, in the order of the forks file; 250 / 1020 / 3780 tokens per
  row (min / median / max). Every row ends with token 271, and the token before it is 151668 (`</think>`).
  `items/qwen_forks_think_items_ids.txt` is the same rows with the last token dropped, so the last position is
  `</think>`; a state does not depend on later tokens.
- Command line (paths shortened):

```
tm-layer-readings --model qwen3-8b-instruct-Q4_K_M.gguf --items qwen_forks_items_ids.txt --out-dir <new folder>
                  --layers 0,1,2,...,35 --norm --ngl 99 --ctx 16384 --ubatch 512
```

| read point | rows | seconds | items sha256 | run record sha256 |
|---|---|---|---|---|
| last position (`seq[-1]`) | 720 | 281.6 | 538f09584e73185c6f856809172ee11e460f87d94e64da3e436ad476ec6fe4ab | 6eaa57650a895dfe648af7f25033c79da4febace4f3b5a4065dd90aa54b2a744 |
| `</think>` | 720 | 442.8 | b9086a27451d3791e8ea13292cea760d802b50fe77bc0e64e8c644296b26d97d | e356a61cc32c4e73cb2ddc17820bad538660a0f36dd517ec393f3af76a3d0ae6 |

Both: exit 0, no network sockets, one row at a time, every block 0 to 35 plus the final normed state, float32, width
4,096. A five-row trial ran before each.

## Agreement with the bfloat16 read (row-by-row cosine; median / 5th percentile / minimum; norm ratio 4-bit / bfloat16)
Pairing: the bfloat16 run's `hidden_states` index XX is this reader's block XX-1 for XX = 4 to 32. Its index 36 is the
state AFTER the final norm (in the transformers version used, the last entry is post-norm), so it pairs with this
reader's normed state, not with block 35.

| bfloat16 index | last position | `</think>` |
|---|---|---|
| 4 | 0.9988 / 0.9981 / 0.9973; 0.996 | 0.9972 / 0.9957 / 0.9924; 0.995 |
| 8 | 0.9970 / 0.9963 / 0.9954; 1.002 | 0.9961 / 0.9953 / 0.9936; 0.997 |
| 12 | 0.9920 / 0.9909 / 0.9895; 0.989 | 0.9962 / 0.9955 / 0.9948; 0.996 |
| 16 | 0.9913 / 0.9896 / 0.9879; 0.995 | 0.9960 / 0.9955 / 0.9950; 0.992 |
| 18 | 0.9924 / 0.9913 / 0.9903; 0.994 | 0.9960 / 0.9955 / 0.9948; 0.993 |
| 20 | 0.9928 / 0.9917 / 0.9907; 0.994 | 0.9957 / 0.9952 / 0.9943; 0.995 |
| 22 | 0.9930 / 0.9916 / 0.9892; 0.990 | 0.9954 / 0.9947 / 0.9940; 1.000 |
| 24 | 0.9933 / 0.9917 / 0.9875; 0.990 | 0.9957 / 0.9950 / 0.9943; 1.000 |
| 26 | 0.9939 / 0.9921 / 0.9873; 0.988 | 0.9965 / 0.9960 / 0.9953; 0.999 |
| 28 | 0.9940 / 0.9918 / 0.9861; 0.987 | 0.9966 / 0.9961 / 0.9955; 0.997 |
| 30 | 0.9949 / 0.9926 / 0.9876; 0.992 | 0.9970 / 0.9965 / 0.9957; 0.994 |
| 32 | 0.9959 / 0.9937 / 0.9893; 0.989 | 0.9973 / 0.9968 / 0.9963; 0.988 |
| 36 (after the final norm) | 0.9953 / 0.9898 / 0.9795; 0.994 | 0.9874 / 0.9847 / 0.9806; 1.010 |

The wrong pairing, for contrast: index 36 against un-normed block 35 gives 0.617 (last position) and 0.866 (`</think>`).
The classifier results across the two reads are in `raw/tell_qwen_parity_raw_20261210.txt`.

## The 12B's bfloat16 read: rows excluded by rule
`BF16_12B_EXCLUDED_ROWS.json` lists, per set, the rows whose token count is one more than a multiple of 32. In the
cloud bfloat16 read of the 12B those rows came out malformed by block 7 (the first recorded block after block 3):
about twice the norm of the other rows and cosine about 0.06 to their average, where ordinary rows give 0.98 to 0.99.
The 4-bit read of the 12B and the cloud reads of the 31B, the 26B and Qwen3-8B show no such rows. The rule uses token
counts alone and no score. It was found after the first all-row comparison of the two reads showed 25 fork rows in
disagreement (the all-row comparison is `scripts/tell_bf16_12b.py`; the reported figures are on the remaining rows, `scripts/tell_bf16_12b_695.py`), and was then applied to every set: forks 25 of 720, main-run rows 32 of 1,188, bar swap 1 of 48, lab anchors
69 of 2,031, Alpaca anchors 27 of 2,048, new scenarios 0 of 96. The cause in that run is not established.

## Limits
- One model and one set (the forks). Cosine and norm only in this record.
- The local file's header records no source commit; its identity rests on its hash and the quantizer's release.
- The second read ran while another program used the CPU, hence its longer time.
