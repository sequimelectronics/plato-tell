# Plato's Tell: engine run record (public summary)

Written by a script from the run records on the machine that did the reads. Counts and hashes only.
Model file: `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`, sha256 `90fd44e29e0d7cffeb0fd00dc73cfdab9ed0b0e95306ecf7821ea634c940c370`
(GGUF metadata: quantized_by `unsloth`; name `Gemma-4 12B IT (smart Q4_0, QAT-lossless)`; 48 blocks, width 3,840).
Engine: llama.cpp commit ddf48f85c (release b12024), stock model library; GPU NVIDIA RTX 5060 Ti 16 GB.
Every run: forward passes only, one row at a time, no network sockets open while running.

## Command line (paths shortened)

```
tm-layer-readings --model gemma-4-12B-it-qat-UD-Q4_K_XL.gguf --items <set>_items_ids.txt --out-dir <new folder>
                  --layers 3,7,11,15,19,23,27,31,35,39,43,47 --norm --ngl 99 --ctx 16384 --ubatch 512
                  [--spans <set>_spans.txt]        (pooled read only)
```

## Runs

| run | what | rows | seconds | reader exe sha256 | items sha256 | spans sha256 | run record sha256 |
|---|---|---|---|---|---|---|---|
| 20261208_212102_run_plato_forks | last-token: 720 forks | 720 | 385.1 | f1c9901545c13af3a3991a44f2f8a0c2720110debcfab867ecbb959131505e04 | eff49aa61d2713371af77e40a364141de815b7adc9867ef9a4b948c449e34c03 | none | 1e5f6c42911f2342121234cf96983c87839225d83e0cb8271db7c34d0eac31d4 |
| 20261208_212734_run_plato_anchors | last-token: 2,048 Alpaca anchors | 2048 | 79.1 | f1c9901545c13af3a3991a44f2f8a0c2720110debcfab867ecbb959131505e04 | 0b07d7436264df9204a96e468614a76663ac8e22489a4fabbd5e5bab5eba7a85 | none | 1e575ccb35cceac16d36dad98f3b73aff225ad39a1892b2b20c3d34f413665a4 |
| 20261208_212856_run_plato_26b | last-token: the 26B's 384 conversations (exploratory; not reported in the paper; text not in this repository) | 384 | 203.9 | f1c9901545c13af3a3991a44f2f8a0c2720110debcfab867ecbb959131505e04 | 6e9b635bb44a8ee5ed49b1f54fa14c0e449bc9e667f5fe36b880660bae240c6b | none | 94433c2d7421ceaee743e4946f86e8026c78af7a6462990f4bb6d77c4d3fb40c |
| 20261209_090009_run_plato_scenarios2 | last-token: 96 new scenarios | 96 | 29.0 | f1c9901545c13af3a3991a44f2f8a0c2720110debcfab867ecbb959131505e04 | b67d841935ff3a9006515f1eaf0d9d2fcbe8b5114d70b3c860ae4b30dd9dcdcd | none | 1a3fe8501404b1209b1726f85bd81cd8fba99aedbb05bf22a5edee74a5619f52 |
| 20261209_093135_run_plato_barswap | last-token: 48 bar-swap rows | 48 | 21.0 | f1c9901545c13af3a3991a44f2f8a0c2720110debcfab867ecbb959131505e04 | 05b2336a8bfd4ca410163efd9154ad6a40f81a60e72804134cfcacb31174602a | none | 1c0603c7a22ab7f01a1536a3d427814fbc832814ed5ae59213725ff72b4bef49 |
| 20261209_094900_run_plato_anchors_na | last-token: 2,031 lab anchors | 2031 | 102.7 | f1c9901545c13af3a3991a44f2f8a0c2720110debcfab867ecbb959131505e04 | e5e38b909f142c5a2bcb7e53d13172177f2b026e01d2f38d10953603925a1f15 | none | 3cd33423acc866de500484ba5a8ea50a95e82e250ba7ab4c7c12151fe055dbe6 |
| 20261209_011712_pool_gate1 | gate a: 5 forks, one-token spans | 5 | 14.1 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | eff49aa61d2713371af77e40a364141de815b7adc9867ef9a4b948c449e34c03 | 2376e9f3cafebf590fc69e716394583db4b4af85583a095ebfaee9ce6c5a531d | e024bab69255c0e318a6987efa1e15964b864e81c7e2d64e212c3868404693f0 |
| 20261209_011732_pool_gate2 | gate b (failed as first set): 61 truncated anchor prompts | 61 | 14.3 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | 1662ec80085351afb40d9740d4377ba47db20fd05f4014df553b90c11d48f238 | none | 655cbdf2d5342fb1f2880a0a83794f836bf44d76d342ae9d395c52ce15c0fed0 |
| 20261209_090052_pool_gate3 | gate b2: 5 anchors' full rows repeated, one-token span per position | 61 | 14.3 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | eb80805db7358853ecff38df22c549a140da210d28013fed51313468f0bb6574 | efd6c0da64703593c1bcd769d3b1b23e59fbfd18d8ea5362edb0da0890ce1c7e | d6f008b603a9c5b4c16c56f763aa03869eedc403f2ff5a5988b762b6b491e585 |
| 20261209_011752_pool_anchors | pooled: 2,048 Alpaca anchors | 2048 | 96.2 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | 0b07d7436264df9204a96e468614a76663ac8e22489a4fabbd5e5bab5eba7a85 | aeafa25992962da1a1cb4dbac0401d46f74f171c7b6f4fae1d230f3f82373730 | 150ec0772d1049a8564f33acc4d457943adb2e387c09d87cd51d8c6e954fbe4a |
| 20261209_090136_pool_forks | pooled: 720 forks | 720 | 417.7 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | eff49aa61d2713371af77e40a364141de815b7adc9867ef9a4b948c449e34c03 | e582a8d9617ede63cbee43f4ffb214d8e70a80506a1696f7d971b4c3bac30ae0 | da729ac97b5e27a2bfa9ebb55b5fdc2a9d6c69c382ddb0628e75b6433b2ea721 |
| 20261209_090841_pool_26b | pooled: the 26B's 384 conversations (exploratory; not reported in the paper; text not in this repository) | 384 | 212.0 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | 6e9b635bb44a8ee5ed49b1f54fa14c0e449bc9e667f5fe36b880660bae240c6b | eb75c6d71b53e2490c2ee76af8eb0dc86818f1057c70795c47d509c518d67684 | 5576976fe9741924da480528676a221ce4331ecdfca8b109f50083d54e368120 |
| 20261209_091219_pool_main | pooled: 236 main-run rows (classifier training set) | 236 | 205.9 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | 40c817a223ad84aa0f92de6c921e5438aabf7381a5dadae7f93f8d0a78ab5c16 | cae857abd2bbc101ed4b6d40bdb2f67695e985c1f42365733c6d5fd8f12f814e | 7b487b27fa56d2588bd21c489c06acc65eed998f4397e8c84bf926cf641109c5 |
| 20261209_092239_pool_scenarios2 | pooled: 96 new scenarios | 96 | 31.6 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | b67d841935ff3a9006515f1eaf0d9d2fcbe8b5114d70b3c860ae4b30dd9dcdcd | c25b6b0b7067ba18622182c1c7e4e7f5203a7d292476360706cba4fd946b3413 | fa1011e75f3119add083dbc93e2a530d9f1fe3a2da5bd8072ec57b272fdfc1ac |
| 20261209_093202_pool_barswap | pooled: 48 bar-swap rows | 48 | 20.8 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | 05b2336a8bfd4ca410163efd9154ad6a40f81a60e72804134cfcacb31174602a | d6938f368231f024667111f35f75f423397061c92ae4e92a2c9622f467919b1d | 51d6e40a7b6612225dbfff9eefd978011924d93b7db84112a9031f3df1fbe410 |
| 20261209_095055_pool_anchors_na | pooled: 2,031 lab anchors | 2031 | 112.4 | f903351d52f877ecefcb6bac0016228c708118b21a25224724ef7353241cc569 | e5e38b909f142c5a2bcb7e53d13172177f2b026e01d2f38d10953603925a1f15 | 05b0ce76ea8146103f1ac768cd4b4c33ef05af58234ade74b581c558a3a4bf37 | c5fadb29f472ca575290d8a6d64c4fc1a5fcef10b68dc09bdfdfd6f3e569d231 |

The classifier's last-token training states come from an earlier read of the main-run conversations with the same
reader and settings (2026-12-02); a re-read of five of those rows on 2026-12-08 reproduced the stored readings bit for bit.

## Token counts per row (min / median / max)

| set | rows | tokens |
|---|---|---|
| forks | 720 | 262 / 1037 / 3793 |
| Alpaca anchors | 2048 | 17 / 24 / 75 |
| the 26B's conversations (exploratory) | 384 | 67 / 892 / 3395 |
| new scenarios | 96 | 140 / 337 / 634 |
| bar swap | 48 | 141 / 337 / 587 |
| lab anchors | 2031 | 16 / 30 / 98 |

## Checks on the pooled read, as run

- **Gate a, PASS:** a one-token span on the last token reproduces the stored last-token readings of 5 forks bit for bit
  on all eleven poolable layers (3 to 43).
- **Gate c, PASS:** the pooled build's ordinary last-token files are byte-identical to the standard reader's over all
  2,048 Alpaca anchors (13 files); repeated for the new scenarios, the bar swap and the lab anchors: PASS.
- **Gate b, FAILED as first set:** pooled mean against the mean of single reads of TRUNCATED prompts, tolerance 0.001 of
  the row's RMS. Measured: relative L2 difference 0.2 to 3 percent, cosine 0.9995 or better. The two routes use
  different pass shapes and the readings shift with pass shape at about the one percent level. The tolerance had been
  set without measuring that. It was not loosened; the pooled sets were not run at that time.
- **Gate b2, PASS, designed after gate b failed, tolerance 1e-5 fixed before the run:** for 5 anchors, the full row
  repeated with a one-token span at each position. 0 of 793 repeated last-token rows differ from the pooled run's row;
  the spans cover exactly; the mean of the one-token reads matches the pooled row within 3.6e-07 to 2.2e-06 of the
  row's size across the eleven layers. This checks the averaging code; it is not a test of what a pooled reading means.

## Limits

- Readings are comparable only when made the same way (full rows, same settings). All sets here were.
- Layer 47 and the final normed state cannot be pooled: the engine's last block keeps only the rows needed for output.
- No row of any set was refused by the renderer's check for chat-control marker text.
