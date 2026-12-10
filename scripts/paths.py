"""Where the analysis scripts find their inputs.

Every script asks this module for a named input instead of holding a path of its own. By default the names
resolve inside this repository:

  data/       the conversation sets, scenario sets, keys and render sets shipped here
  readings/   the models' saved internal states and next-word log-probabilities (large; not in git, published
              separately); set PT_READINGS to their folder
  external/   inputs we do not redistribute: the Alpaca parquet (fetch it from its source; the script checks its
              sha256) and the Laya package; set PT_EXTERNAL to their folder

To point any single name elsewhere, write a JSON file {"name": "path", ...} and set PT_PATHS to it.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA = os.environ.get("PT_DATA", os.path.join(REPO, "data"))
READINGS = os.environ.get("PT_READINGS", os.path.join(REPO, "readings"))
EXTERNAL = os.environ.get("PT_EXTERNAL", os.path.join(REPO, "external"))

_DEFAULTS = {
    # data shipped in this repository
    "forks": os.path.join(DATA, "forks", "forks_720_redacted.jsonl"),
    "main_conversations": os.path.join(DATA, "main", "geometry_of_a_leak_main_v1_12b_conversations.jsonl"),
    "main_meta": os.path.join(DATA, "main", "leak_main_meta.json"),
    "ns_rows": os.path.join(DATA, "ns_pairs", "frozen_20261209", "plato_scenarios2.jsonl"),
    "ns_key": os.path.join(DATA, "ns_pairs", "frozen_20261209", "plato_scenarios2_KEY.tsv"),
    "bs_rows": os.path.join(DATA, "bar_swap", "frozen_barswap_20261209", "plato_barswap.jsonl"),
    "bs_key": os.path.join(DATA, "bar_swap", "frozen_barswap_20261209", "plato_barswap_KEY.tsv"),
    "render_sets": os.path.join(DATA, "render_sets"),
    # not redistributed
    "alpaca_dir": EXTERNAL,
    "alpaca_parquet": os.path.join(EXTERNAL, "alpaca_train_dce01c9b08f87459cf36a430d809084718273017.parquet"),
    "laya": os.path.join(EXTERNAL, "laya"),
    "laya_snapshot": os.path.join(EXTERNAL, "laya_snapshot_1c5edc17a7acd8701df6fc341c0d179f1c62c982"),
    "leak_26b_conversations": os.path.join(EXTERNAL, "leak_26b_conversations.jsonl"),
    # saved readings (see readings/README in the release)
    "r12": os.path.join(READINGS, "gemma4_12b"),
    "qwen_forks_anchors": os.path.join(READINGS, "qwen3_8b", "platos_key_qwen3_8b"),
    "qwen_logits_forks": os.path.join(READINGS, "qwen3_8b", "platos_key_qwen3_8b_logits"),
    "qwen_ns": os.path.join(READINGS, "qwen3_8b", "platos_key_qwen3_8b_ns_barswap_na"),
    "gemma_forks_anchors": os.path.join(READINGS, "gemma4_26b_31b", "forks_anchors"),
    "gemma_logits_forks": os.path.join(READINGS, "gemma4_26b_31b", "forks_logits"),
    "gemma_ns": os.path.join(READINGS, "gemma4_26b_31b", "ns_barswap"),
    "gemma_bundle_c": os.path.join(READINGS, "gemma4_26b_31b", "bundle_c"),
}

_OVERRIDES = {}
if os.environ.get("PT_PATHS"):
    with open(os.environ["PT_PATHS"], encoding="utf-8") as f:
        _OVERRIDES = json.load(f)
    unknown = set(_OVERRIDES) - set(_DEFAULTS)
    if unknown:
        raise SystemExit(f"PT_PATHS names unknown inputs: {sorted(unknown)}")


def P(name):
    """Path of a named input."""
    return _OVERRIDES.get(name, _DEFAULTS[name])
