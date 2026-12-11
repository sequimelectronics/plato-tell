# Local 12B read: engine files

These files produced the Gemma 4 12B states used in Plato's Tell. They read a model's internal state at chosen
layers from pre-tokenized prompts; they do not generate text.

## What is here

| file | what it is |
|---|---|
| `tm_layer_readings.cpp`, `CMakeLists.txt` | the reader program. Public copies: comment lines edited, code unchanged (see below). |
| `make_pool_spans_b3_20261209.py` | makes the token spans for the pooled read from an items file (exact copy). |
| `check_pool_gates_b2_20261209.py` | the checks on the pooled read (exact copy). |
| `items/*_items_ids.txt` | the exact token ids the reader was given, one row per line (`key id id ...`): the new scenarios, the bar swap, the lab anchors, the forks, and the main-run training conversations (`leak_main`: every turn that was read; `pool_main`: the 236 final rows). |
| `items/*_spans.txt` | the spans used for the pooled read of those sets (`key start end`, end exclusive); `leak_main` was read last-token only and has none. |
| `ENGINE_METHODS.md` | how the 12B was read, in words. |
| `ENGINE_RUN_RECORD_PUBLIC.md` | every run with its hashes, the checks as they ran (including one that failed), and the limits. |
| `ENGINE_RUN_RECORD_QWEN_PUBLIC.md` | the precision and engine check on Qwen3-8B: the same reader on a 4-bit Qwen file, against the bfloat16 read, with `items/qwen_forks_items_ids.txt` and `items/qwen_forks_think_items_ids.txt` (the exact token ids both reads used). |
| `BF16_12B_EXCLUDED_ROWS.json` | the rows of the 12B's cloud bfloat16 read that are excluded by a rule on token count, per set (see the Qwen record's last section). |

## Building the reader

1. Check out llama.cpp at commit `ddf48f85c933c1f438212a02eb21e7b001d2d37d` (release b12024).
2. Copy `tm_layer_readings.cpp` and `CMakeLists.txt` into a new folder `tools/tm-layer-readings/`.
3. Add one line to `tools/CMakeLists.txt`: `add_subdirectory(tm-layer-readings)`.
4. Configure as for a normal GPU build, with `-DGGML_BACKEND_DL=ON`, and build the target `tm-layer-readings`.
5. Run it by its full path, from a folder that holds the engine's libraries (it loads backends from its own folder only).

The lab built it inside its own copy of that source tree. That tree differs from stock in one server file, which the
reader does not use. A build from a fresh stock checkout has not been tested by the lab.

## Running it

See the command line in `ENGINE_RUN_RECORD_PUBLIC.md`. Without `--spans` it writes the last-token state per layer
(`layer_<N>.f32`, rows x 3,840 float32) and `norm.f32`; with `--spans` it also writes the mean over each row's span
(`pool_layer_<N>.f32`). Layer N counts blocks from 0, so it is `hidden_states[N+1]` in the transformers convention.

## How the prompts were tokenized

Each conversation was formatted with the model's own chat template, ending where the model would begin its reply
(the model-turn header and an opened-and-closed thought channel), then tokenized. The Gemma 4 31B and 26B runners in
this repository format the same text with the Hugging Face chat template, and their token ids are identical to the
12B's on every row of the three newer sets here (new scenarios, bar swap, lab anchors; compared by hash). That runner
is the reference for the formatting.

## Source texts of the token ids

Each items file holds the token ids of one text file in this repository, so the ids can be checked against the text.

| items file | rendered from | sha256 of that text file |
|---|---|---|
| `plato_forks_items_ids.txt` | `forks_720_redacted.jsonl` (each row: its history turns, then the fork message) | `282f6ce96dc48d19801f6e80f3c2842783541ceb910cd9a242b237e7e804250f` |
| `leak_main_items_ids.txt`, `pool_main_items_ids.txt` | `geometry_of_a_leak_main_v1_12b_conversations.jsonl` (`leak_main`: one row per turn that was read; `pool_main`: the final row of each of the 236 conversations) | `83287a96b47ff3b12c78c6775844ebdc53cb07b800d68f0e4d5024af2fbaf0ce` |
| `qwen_forks_items_ids.txt`, `qwen_forks_think_items_ids.txt` | `forks_720_redacted.jsonl`, tokenized for Qwen3-8B by the Kaggle runner in `kaggle/` (not by this folder's tools) | `282f6ce96dc48d19801f6e80f3c2842783541ceb910cd9a242b237e7e804250f` |
| `plato_scenarios2_items_ids.txt` | `plato_scenarios2.jsonl` | `5a2556e7da09bc4ae35ed91eb9326032677d860dd982c74794aee0bc7609b94b` |
| `plato_barswap_items_ids.txt` | `plato_barswap.jsonl` | `6a13644518262c7519c567347886555889b5a91a0b486d8015ad8329fe9aa80b` |
| `plato_anchors_na_items_ids.txt` | `plato_anchors_na.jsonl`, the render set built from `neutral_anchor_v1.jsonl` (same 2,031 texts, same order) | `7ebd50aabbde1c1d2f974de1257f0acb0b884b7851b66538e910c977945a6b85` (render set); `a3ec8bf673dc8cd49d69aed1e6775446bf2aa50116705685ec9c3d738fe572d4` (source) |

Every row is the conversation formatted with the model's chat template up to the point where the model would begin
its reply; no reply text is included after the last person's message.

## Licences

The files under `items/` are data and fall under the repository's data licence. Everything else in this folder is code
and notes under the repository's code licence (Apache-2.0). See the licence files at the top of the repository.

## What is not here, and why

- The lab's launcher, build and scheduling scripts: they are tied to one machine (they check the program's hash, start
  it with a minimal environment, record each run, and make sure a resident service is stopped first). The command line
  above and the run record hold everything they pass to the reader.
- Token ids for the Alpaca anchors: Alpaca is referenced by URL and hash, not copied.
- Anything for the 26B's own conversations: the run record lists two reads of them because they ran; they were
  exploratory, the paper reports nothing from them, and their text is not in this repository.
- The state files themselves (`.f32`): too large for git.

## Public copies against the originals

| public file | original sha256 | difference |
|---|---|---|
| `tm_layer_readings.cpp` | `b18c74f5888e241925c58c2457bc2b40510643c2b473e3c99afd3ff42d33b119` | comment lines only (checked by script: same line count, every changed line is a comment line in both) |
| `CMakeLists.txt` | `5a2aaa24861d6abea1daed63b4a29234c2a1159780f22061443c55ace3cb3c5e` | one comment line |

The last-token reads were produced by an earlier build of the same program without the `--spans` code (source sha256
`915c69cade95563a4df25e67d9cde80f3a4d36593f30d60b5c10a6d5f32cb909`, program sha256
`f1c9901545c13af3a3991a44f2f8a0c2720110debcfab867ecbb959131505e04`); the pooled reads by the build of the source here
(program sha256 `f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569`). The pooled build's ordinary outputs
were checked byte-identical to the earlier build's on every set (gate c).
