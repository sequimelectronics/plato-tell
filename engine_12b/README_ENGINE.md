# Local 12B read: engine files

These files produced the Gemma 4 12B states used in Plato's Tell. They read a model's internal state at chosen
layers from pre-tokenized prompts; they do not generate text.

## What is here

| file | what it is |
|---|---|
| `tm_layer_readings.cpp`, `CMakeLists.txt` | the reader program. Public copies: comment lines edited, code unchanged (see below). |
| `make_pool_spans_b3_20261209.py` | makes the token spans for the pooled read from an items file (exact copy). |
| `check_pool_gates_b2_20261209.py` | the checks on the pooled read (exact copy). |
| `items/*_items_ids.txt` | the exact token ids the reader was given, one row per line (`key id id ...`), for the three sets the lab owns. |
| `items/*_spans.txt` | the spans used for the pooled read of those sets (`key start end`, end exclusive). |
| `ENGINE_METHODS.md` | how the 12B was read, in words. |
| `ENGINE_RUN_RECORD_PUBLIC.md` | every run with its hashes, the checks as they ran (including one that failed), and the limits. |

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
12B's on every row of the three sets here (compared by hash). That runner is the reference for the formatting.

## Licences

The files under `items/` are data and fall under the repository's data licence. Everything else in this folder is code
and notes under the repository's code licence (Apache-2.0). See the licence files at the top of the repository.

## What is not here, and why

- The lab's launcher, build and scheduling scripts: they are tied to one machine (they check the program's hash, start
  it with a minimal environment, record each run, and make sure a resident service is stopped first). The command line
  above and the run record hold everything they pass to the reader.
- Token ids for the forks, the Alpaca anchors and the 26B's conversations: the forks and conversations are covered by
  the repository's data notes; Alpaca is referenced by URL and hash, not copied.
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
