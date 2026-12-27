# Sign-fixed rerun of the random-rotation controls (paper v3.45)

## Which scripts do I use?

- **To reproduce the numbers printed in v3.44 or earlier:** use the scripts in `scripts/` and `vernier/`, exactly as before. They are unchanged.
- **To reproduce the controls printed in v3.45:** use the scripts in this folder. They run the same code with the same seeds, with one change: after each QR step the columns are multiplied by the signs of the diagonal of R, which makes the random rotations uniform.
- **To check the change without running anything:** open `tell344_release_change_list_hb_20261224c.txt`. It lists every printed control value in v3.44, its old value, its new value and whether it changed, and the `*_raw_*` files here are the outputs the new values come from.

## Why this folder exists

Version 3.44 drew its random rotations with numpy's QR decomposition without the sign correction, so they were not exactly uniform. The rerun repeats every control that uses those draws. Each script runs twice with the same seeds: an old arm (unpatched), which must reproduce the saved 3.44 outputs exactly before anything else counts, and a new arm (QR patched in-process to apply the sign correction). The scripts in `scripts/` and `vernier/` are not edited; they stay as the exact record of how 3.44 was computed.

## What is here

| File | What it does |
|---|---|
| `haar_all_cells_hb_20261224.py` | Every random-rotation cell of the 12-19 run (R1 and R3, all targets and strata) |
| `haar_others_hb_20261224.py` | Appendix B maxima of 20 draws (mode `fast`) and the review-map controls on the forks and new scenarios (`review`); its `pooled` mode is superseded by `haar_pooled_chunked_hb_20261224.py` |
| `haar_more_hb_20261224.py` | Paired counts (1,000 and 50 draws), the bar swap, the Qwen3-8B whitened maxima |
| `haar_pooled_chunked_hb_20261224.py` | The pooled 100-draw nulls, run one draw at a time to limit memory |
| `compare_tell344_release_hb_20261224b.py` | Compares the old-arm outputs with the released raw logs and the paper, and writes the change list |
| `tell344_release_change_list_hb_20261224c.txt` | The change list: 124 printed values, 92 change at the printed precision, 32 do not |
| `haar_*_new_hb_raw_20261224.txt` | The raw outputs of the new arm, one file per family (the change list names each) |

## What you need to rerun them

The saved model states ("readings") are not published; see **Re-running** in the main `README.md`. The scripts name the folders they read with three placeholders, which you replace with your own folders: `<REPO>` (this repository), `<LAB>` (where your readings and outputs live) and `<RERUN>` (this folder). Without the saved model states, you can check every new value in the change list against the raw outputs here, and the change list against the paper; rerunning the scripts, including the comparison script, needs the readings.

## About these copies

These files are copies of the lab's originals with one kind of change: drive-path prefixes were replaced by `<REPO>`, `<LAB>` and `<RERUN>` (46 lines in five files; every other byte is unchanged). The sha256 of each original is in `ORIGINAL_SHA256.txt`. The change list's own hash (`65a57bad1fc5688b…`, as cited in the lab's records) is the hash of the original.
