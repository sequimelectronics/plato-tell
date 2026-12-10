// tm_layer_readings.cpp -- tm-layer-readings   (2026-11-26; pooled read added 2026-12-08). PUBLIC COPY: comment lines edited, code unchanged.
//
// WHY: to read a model's state at chosen middle layers, on fixed, pre-tokenized items.
// HOW IT STAYS SMALL: the engine is NOT changed. The engine already calls a per-tensor hook (cb_eval in
// llama.h) and names each block's output "l_out-<N>" and the final normed state "result_norm" (src/models/gemma4.cpp,
// src/llama-context.cpp graph_get_cb); the engine's own cvector-generator tool reads layer states the same way.
// Drafted with the API helper from those source excerpts; every line read and the assumptions checked in the source
// by the lab's engine maintainer; then a second, independent API review pass, whose accepted findings
// are in: the hook on/off comparison, the stricter column check, the enforced repeat check, loading backends from this
// program's own folder only. No network, no port, no key, no stdin; files in, files out. The tool's own code looks at
// ONE environment variable, GGML_BACKEND_PATH, and only to refuse to start if it is set; the engine libraries it loads
// may read others (for example the GPU runtime's), which is why the lab's launcher starts it with a minimal
// environment. Paths are expected to be plain ASCII.
// WHAT THE READINGS ARE NOT: a promise of bit-equality with a llama-server's embeddings route. Same weights, same
// engine files, same GPU; but the graph is run in pieces here and the last block is cropped to one token, so the final
// state may differ from the server's in the last digits. The manifest records what was measured.
//
// TEST-ONLY command-line tool. It is never part of any server and is
// not installed. For each input item (a key plus a list of token ids) it runs the
// model forward once and writes the hidden state AT THE LAST TOKEN for chosen
// block outputs ("l_out-<N>") and optionally the final normed state
// ("result_norm"). The model is only read. There is no sampling, generation,
// chat template or tokenizing.
//
// usage: tm-layer-readings --model PATH --items PATH --out-dir DIR --layers 11,23,31
//                          [--norm] [--ngl N (99)] [--ctx N (4096)] [--limit N]
//                          diagnostic: [--embeddings] [--swa-full 0|1] [--flash-attn auto|on|off]
//                          long items: [--ubatch N]
//                          pooled read (12-08): [--spans PATH]
//
// --ubatch N (for long prompts, up to tens of thousands of tokens): each item is fed in
// micro-batches of exactly N tokens (the last one may be shorter), one engine call per micro-batch, positions running
// on from 0, memory cleared once before the item; only the item's very LAST token asks for output. This is a FIXED,
// NAMED choice, not a copy of any one live turn: a llama-server also uses 512-token micro-batches from the
// prompt's first token on a cold read, but it ends a batch early at its checkpoint points (user-turn starts, near the
// prompt's end) and reuses a cached start when it has one, so its cuts can fall elsewhere, and the readings depend on
// the cuts in their last digits (found in an API-assisted review, 11-29). With --ubatch the sliding-window cache
// is the server's kind (swa_full off) unless --swa-full is given: the library default (full) would hold every layer's
// cache for the whole 65,536 context. Each wanted tensor is then computed once
// per micro-batch; the reading kept is the one from the FINAL micro-batch (its last column = the item's last token).
// Without --ubatch nothing changes: one micro-batch per item, as before. With --embeddings as well (a
// one-prompt re-check that the middle layers agree between the two modes on a long prompt), every token is an output,
// as that mode requires, so every wanted tensor has columns in every micro-batch.
//
// POOLED READ, 2026-12-08: with --spans PATH the tool ALSO writes, per item and per chosen layer, the MEAN of the block
// output over a span of token positions, to pool_layer_<N>.f32 (n_embd float32 per item; summed in double). The spans
// file is ASCII, one line per processed item, in the items' order: "<key> <start> <end>", 0-based positions, end
// exclusive, 0 <= start < end <= the item's token count; lines after the first N are ignored only when --limit N cuts
// the run short. Any mismatch is an input error (exit 2) found before the model is loaded. The hook already receives
// each wanted tensor for the whole micro-batch; it adds the span's columns, but only during the per-item pass that
// writes rows (never in the hook on/off or determinism passes). A layer whose tensor holds only the output rows (the
// last block, cropped) cannot be pooled: it gets no pool file and the manifest lists it as skipped. A pooled count that
// does not equal end - start exits 1. Only with --spans the manifest gains "spans_file", "pool_layers",
// "pool_layers_skipped" and a "span" per item; without --spans every output is byte for byte as before. --spans with
// --embeddings is refused (exit 2).
//
// exit codes:
//   0  success: all rows written and manifest.json written
//   1  runtime failure: model/context load, forward pass, capture check
//      (missing/duplicate/non-finite/bad shape), write error, big-endian host.
//      Partial .f32 files may remain, but manifest.json is NOT written.
//   2  usage or input error: bad or unknown flag, bad items line (line number
//      given), bad --layers, missing out-dir, an output file already exists,
//      GGML_BACKEND_PATH set, or not started by its full path.
//   any other code (for example 3): the engine itself aborted; treat as failure.

#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

struct item { std::string key; std::vector<llama_token> tokens; long line_no; };

[[noreturn]] static void usage(const char * argv0) {
    fprintf(stderr, "usage: %s --model PATH --items PATH --out-dir DIR --layers N[,N...] "
                    "[--norm] [--ngl N] [--ctx N] [--limit N] [--embeddings] [--swa-full 0|1] [--flash-attn auto|on|off] "
                    "[--ubatch N] [--spans PATH]\n", argv0);
    exit(2);
}

// strict decimal integer: optional '-', then 1..18 digits, nothing else
static bool parse_int(const std::string & s, long long & out) {
    size_t i = 0;
    bool neg = false;
    if (i < s.size() && s[i] == '-') { neg = true; i++; }
    if (i == s.size() || s.size() - i > 18) return false;
    long long v = 0;
    for (; i < s.size(); i++) {
        if (s[i] < '0' || s[i] > '9') return false;
        v = v * 10 + (s[i] - '0');
    }
    out = neg ? -v : v;
    return true;
}

static std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> f;
    size_t start = 0;
    while (true) {
        size_t p = s.find(sep, start);
        f.push_back(s.substr(start, p == std::string::npos ? std::string::npos : p - start));
        if (p == std::string::npos) break;
        start = p + 1;
    }
    return f;
}

static std::string json_str(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char) c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o += (char) c;
    }
    return o + "\"";
}

static bool path_taken(const fs::path & p) {
    std::error_code ec;
    bool e = fs::exists(p, ec);
    return e || ec; // if we cannot tell, refuse
}

// data shared with the eval callback
struct capture {
    int64_t n_embd = 0;
    int64_t n_tokens = 0;                  // of the item (or, with --ubatch, of the micro-batch) being run; a wanted
                                           // tensor has this many columns, or 1 if cropped to the output token
    bool    off = false;                   // true = ask for nothing (the scheduler then runs the graph whole, unsplit)
    int64_t ubatch = 0;                    // 0 = one micro-batch per item (studies 1b, 1c); N = --ubatch N
    int     ub = 0;                        // index of the micro-batch being run (only with --ubatch)
    bool    all_out = false;               // --embeddings: that mode requires every token to be an output
    std::vector<std::string>        names; // wanted tensor names, exact match
    std::vector<std::vector<float>> vals;  // last-token vector per name (with --ubatch: the latest capture wins)
    std::vector<int>                seen;  // times captured (with columns) in this item
    std::vector<int>                empty; // times met with ZERO columns in this item (a micro-batch with no output token)
    std::vector<int>                last_ub; // micro-batch index of the latest capture, -1 = none
    std::string                     error; // first shape/type problem in this item
    // POOLED READ (12-08). The chosen layers come first in names, so a name index < pool_sum.size() is a chosen layer
    // (the final normed state, if wanted, is after them and is never pooled).
    bool    pool = false;                  // --spans given
    bool    pool_acc = false;              // add columns now: only in the normal per-item pass that writes rows
    int64_t pool_start = 0, pool_end = 0;  // the current item's span of token positions, [start, end)
    int64_t ub_pos0 = 0;                   // token position of the current micro-batch's first token
    int64_t ub_n = 0;                      // token count of the current micro-batch
    std::vector<std::vector<double>> pool_sum; // per chosen layer: sum of the span's columns (n_embd doubles)
    std::vector<int64_t>             pool_cnt; // per chosen layer: columns added
    std::vector<char>                pool_no;  // per chosen layer: 1 = not poolable (tensor holds output rows only)
    std::vector<float>               pool_buf; // reused read buffer for the needed columns
    void reset() {
        std::fill(seen.begin(), seen.end(), 0);
        std::fill(empty.begin(), empty.end(), 0);
        std::fill(last_ub.begin(), last_ub.end(), -1);
        error.clear();
    }
    int find(const char * name) const {
        for (size_t i = 0; i < names.size(); i++) if (names[i] == name) return (int) i;
        return -1;
    }
};

static bool capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = (capture *) user_data;
    const int idx = cap->find(t->name);
    if (ask) return !cap->off && idx >= 0;
    if (idx < 0 || cap->off) return true;
    // POOLED READ (12-08): a chosen layer's tensor with one column per token of the micro-batch adds the columns whose
    // token position lies in the item's span; one with any other column count (the last block, cropped to the output
    // rows, including zero columns) marks the layer not poolable for this run. The checks below are untouched.
    if (cap->pool_acc && idx < (int) cap->pool_sum.size() && !cap->pool_no[idx] && t->type == GGML_TYPE_F32 &&
        t->ne[0] == cap->n_embd && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == sizeof(float) &&
        t->nb[1] % sizeof(float) == 0) {
        if (t->ne[1] != cap->ub_n) {
            cap->pool_no[idx] = 1;
        } else {
            const int64_t c0 = std::max<int64_t>(0, cap->pool_start - cap->ub_pos0);
            const int64_t c1 = std::min<int64_t>(cap->ub_n, cap->pool_end - cap->ub_pos0);
            if (c0 < c1) {
                const size_t ncol   = (size_t) (c1 - c0);
                const size_t stride = t->nb[1] / sizeof(float);   // floats from one column's start to the next
                const size_t bytes  = (ncol - 1) * t->nb[1] + (size_t) cap->n_embd * sizeof(float);
                cap->pool_buf.resize((bytes + sizeof(float) - 1) / sizeof(float));
                ggml_backend_tensor_get(t, cap->pool_buf.data(), (size_t) c0 * t->nb[1], bytes);
                std::vector<double> & sum = cap->pool_sum[idx];
                for (size_t c = 0; c < ncol; c++) {
                    const float * col = cap->pool_buf.data() + c * stride;
                    for (int64_t e = 0; e < cap->n_embd; e++) sum[e] += (double) col[e];
                }
                cap->pool_cnt[idx] += (int64_t) ncol;
            }
        }
    }
    // With --ubatch, a micro-batch that holds no output token leaves the tensors that are cropped to the output token
    // (the last block's output and the final normed state) with ZERO columns: nothing to read, counted and skipped.
    if (cap->ubatch > 0 && t->type == GGML_TYPE_F32 && t->ne[0] == cap->n_embd && t->ne[1] == 0) {
        cap->empty[idx]++;
        return true;
    }
    cap->seen[idx]++;
    cap->last_ub[idx] = cap->ub;
    // columns: all the item's tokens (middle layers), or exactly 1 where the graph already cropped to the output token
    if (t->type != GGML_TYPE_F32 || t->ne[0] != cap->n_embd || (t->ne[1] != cap->n_tokens && t->ne[1] != 1) ||
        t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(float)) {
        if (cap->error.empty()) {
            cap->error = std::string(t->name) + ": unexpected type or shape (ne0=" +
                         std::to_string(t->ne[0]) + ", ne1=" + std::to_string(t->ne[1]) + ")";
        }
        return true;
    }
    const size_t offset = (size_t) (t->ne[1] - 1) * t->nb[1]; // last column = last token
    ggml_backend_tensor_get(t, cap->vals[idx].data(), offset, (size_t) cap->n_embd * sizeof(float));
    return true;
}

// one forward pass for one item, then strict checks; exits 1 on any failure
static void run_item(llama_context * ctx, capture & cap, std::vector<llama_token> & tokens,
                     size_t idx, const std::string & key) {
    cap.reset();
    llama_memory_clear(llama_get_memory(ctx), true);           // as cvector-generator
    int n_ub = 1;
    if (cap.ubatch == 0) {
        cap.ub = 0;
        cap.n_tokens = (int64_t) tokens.size();
        cap.ub_pos0 = 0;                                       // POOLED READ: the one micro-batch starts at position 0
        cap.ub_n = (int64_t) tokens.size();
        common_batch batch = common_batch_get_one(ctx, tokens);    // as get_hidden_layers
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            fprintf(stderr, "error: item %zu (%s): forward pass failed\n", idx, key.c_str());
            exit(1);
        }
        llama_synchronize(ctx);
    } else {
        // fixed micro-batches: tokens [off, off+cnt) at positions off.. ; only the item's last token is an output
        const size_t n = tokens.size(), step = (size_t) cap.ubatch;
        n_ub = (int) ((n + step - 1) / step);
        for (int b = 0; b < n_ub; b++) {
            const size_t off = (size_t) b * step, cnt = std::min(step, n - off);
            cap.ub = b;
            cap.n_tokens = (int64_t) cnt;
            cap.ub_pos0 = (int64_t) off;                       // POOLED READ: this micro-batch's first position and count
            cap.ub_n = (int64_t) cnt;
            common_batch batch(ctx);
            for (size_t j = 0; j < cnt; j++) batch.add(tokens[off + j], (llama_pos) (off + j), 0, cap.all_out || off + j == n - 1);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                fprintf(stderr, "error: item %zu (%s): forward pass failed at micro-batch %d of %d\n", idx, key.c_str(), b + 1, n_ub);
                exit(1);
            }
            llama_synchronize(ctx);                            // before cap.ub moves on
        }
    }
    if (cap.off) return;                                       // the unsplit comparison pass: nothing was asked for
    if (!cap.error.empty()) {
        fprintf(stderr, "error: item %zu (%s): %s\n", idx, key.c_str(), cap.error.c_str());
        exit(1);
    }
    for (size_t i = 0; i < cap.names.size(); i++) {
        // one micro-batch: exactly one capture. Several: the latest capture must come from the FINAL micro-batch, and
        // the tensor must have been met in every micro-batch, either with columns each time (a middle layer) or with
        // columns only in the final one and zero columns (or not at all) before it (cropped to the output token).
        const bool every  = cap.seen[i] == n_ub && cap.empty[i] == 0;
        const bool final1 = cap.seen[i] == 1 && (cap.empty[i] == n_ub - 1 || cap.empty[i] == 0);
        if (!(every || final1) || cap.last_ub[i] != n_ub - 1) {
            fprintf(stderr, "error: item %zu (%s): %s captured %d times, empty %d times, latest in micro-batch %d of %d "
                            "(expected one capture per micro-batch, or one in the final micro-batch)\n",
                    idx, key.c_str(), cap.names[i].c_str(), cap.seen[i], cap.empty[i], cap.last_ub[i] + 1, n_ub);
            exit(1);
        }
        for (float v : cap.vals[i]) {
            if (!std::isfinite(v)) {
                fprintf(stderr, "error: item %zu (%s): %s has a non-finite value\n",
                        idx, key.c_str(), cap.names[i].c_str());
                exit(1);
            }
        }
    }
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // ---- own argv parsing ----
    std::string model_path, items_path, out_dir, layers_arg;
    std::string spans_path;                // POOLED READ (12-08): "" = no pooled read
    bool want_norm = false;
    long long ngl = 99, n_ctx = 4096, limit = -1, opt_ubatch = 0;
    // DIAGNOSTIC switches (11-27): the first smoke's final normed state agreed with the server's embeddings-route readings
    // only to cosine 0.9996-0.9999, and the gate used is 0.9999. These three are the context settings in which the server's
    // embeddings instance differs from this tool's defaults (common_context_params_to_llama vs
    // llama_context_default_params): embeddings on (server) / off (here); swa_full off (server) / on (library default);
    // and flash attention, "auto" in both but worth pinning. Left unset, each keeps the library default, as before.
    bool opt_embeddings = false;
    long long opt_swa_full = -1;           // -1 = library default; 0 or 1 = set
    std::string opt_flash = "";            // "" = library default; "auto" | "on" | "off"
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--norm") { want_norm = true; continue; }
        if (a == "--embeddings") { opt_embeddings = true; continue; }
        if (i + 1 >= argc) usage(argv[0]);
        const std::string v = argv[++i];
        if      (a == "--model")   model_path = v;
        else if (a == "--items")   items_path = v;
        else if (a == "--out-dir") out_dir    = v;
        else if (a == "--layers")  layers_arg = v;
        else if (a == "--ngl")   { if (!parse_int(v, ngl)) usage(argv[0]); }
        else if (a == "--ctx")   { if (!parse_int(v, n_ctx) || n_ctx < 2 || n_ctx > 1000000) usage(argv[0]); }
        else if (a == "--limit") { if (!parse_int(v, limit) || limit < 1) usage(argv[0]); }
        else if (a == "--swa-full") { if (!parse_int(v, opt_swa_full) || (opt_swa_full != 0 && opt_swa_full != 1)) usage(argv[0]); }
        else if (a == "--flash-attn") { if (v != "auto" && v != "on" && v != "off") usage(argv[0]); opt_flash = v; }
        else if (a == "--ubatch") { if (!parse_int(v, opt_ubatch) || opt_ubatch < 16 || opt_ubatch > 8192) usage(argv[0]); }
        else if (a == "--spans") { if (v.empty()) usage(argv[0]); spans_path = v; }
        else usage(argv[0]);
    }
    if (model_path.empty() || items_path.empty() || out_dir.empty() || layers_arg.empty()) usage(argv[0]);
    if (!spans_path.empty() && opt_embeddings) { fprintf(stderr, "error: --spans cannot be combined with --embeddings\n"); return 2; }

    std::vector<int> layers;
    for (const auto & f : split(layers_arg, ',')) {
        long long n;
        if (!parse_int(f, n) || n < 0 || n > 100000) { fprintf(stderr, "error: bad --layers value '%s'\n", f.c_str()); return 2; }
        if (std::find(layers.begin(), layers.end(), (int) n) != layers.end()) { fprintf(stderr, "error: duplicate layer %lld\n", n); return 2; }
        layers.push_back((int) n);
    }

    // ---- parse and validate the whole items file before loading the model ----
    std::vector<item> items;
    {
        std::ifstream in(items_path, std::ios::binary);
        if (!in) { fprintf(stderr, "error: cannot open items file %s\n", items_path.c_str()); return 2; }
        std::string line;
        long line_no = 0;
        while (std::getline(in, line)) {
            line_no++;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const auto f = split(line, ' ');
            auto bad = [&](const char * why) { fprintf(stderr, "error: items line %ld: %s\n", line_no, why); exit(2); };
            for (const auto & s : f) if (s.empty()) bad("empty field (fields must be separated by single spaces)");
            if (f.size() < 2) bad("fewer than 1 token");
            if ((long long) (f.size() - 1) >= n_ctx) bad("number of tokens >= ctx");
            item it{f[0], {}, line_no};
            for (size_t j = 1; j < f.size(); j++) {
                long long id = 0;
                if (!parse_int(f[j], id)) bad("non-integer token id");
                if (id < 0) bad("token id < 0");
                if (id > INT32_MAX) bad("token id out of range");
                it.tokens.push_back((llama_token) id);
            }
            items.push_back(std::move(it));
        }
    }
    if (items.empty()) { fprintf(stderr, "error: no items in %s\n", items_path.c_str()); return 2; }
    const size_t n_items = limit > 0 ? std::min(items.size(), (size_t) limit) : items.size();

    // ---- POOLED READ (12-08): parse and validate the whole spans file before loading the model ----
    // One line per processed item, same order: <key> <start> <end>. Blank lines are skipped, as in the items file.
    std::vector<int64_t> span_start, span_end;
    if (!spans_path.empty()) {
        std::ifstream in(spans_path, std::ios::binary);
        if (!in) { fprintf(stderr, "error: cannot open spans file %s\n", spans_path.c_str()); return 2; }
        const bool cut = n_items < items.size();               // --limit cut the run short: later lines are ignored
        std::string line;
        long line_no = 0;
        while (std::getline(in, line)) {
            line_no++;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            auto bad = [&](const std::string & why) { fprintf(stderr, "error: spans line %ld: %s\n", line_no, why.c_str()); exit(2); };
            if (span_start.size() == n_items) {
                if (cut) break;
                bad("extra line (more spans lines than items)");
            }
            const auto f = split(line, ' ');
            for (const auto & s : f) if (s.empty()) bad("empty field (fields must be separated by single spaces)");
            if (f.size() != 3) bad("expected exactly <key> <start> <end>");
            const item & it = items[span_start.size()];
            if (f[0] != it.key) bad("key '" + f[0] + "' does not match the item's key '" + it.key + "' (items line " +
                                    std::to_string(it.line_no) + ")");
            long long s = 0, e = 0;
            if (!parse_int(f[1], s) || !parse_int(f[2], e)) bad("non-integer start or end");
            if (s < 0 || s >= e || e > (long long) it.tokens.size()) {
                bad("need 0 <= start < end <= number of tokens (" + std::to_string(it.tokens.size()) + ")");
            }
            span_start.push_back((int64_t) s);
            span_end.push_back((int64_t) e);
        }
        if (span_start.size() < n_items) {
            fprintf(stderr, "error: spans file %s has %zu lines, but %zu items are processed\n",
                    spans_path.c_str(), span_start.size(), n_items);
            return 2;
        }
    }

    // ---- output names; refuse if anything already exists ----
    {
        std::error_code ec;
        if (!fs::is_directory(out_dir, ec)) { fprintf(stderr, "error: --out-dir %s is not an existing directory\n", out_dir.c_str()); return 2; }
    }
    std::vector<std::string> wanted, files;
    for (int n : layers) { wanted.push_back("l_out-" + std::to_string(n)); files.push_back("layer_" + std::to_string(n) + ".f32"); }
    // The final normed state's NAME depends on the mode (seen 11-27: with --embeddings the tool stopped at "result_norm
    // seen 0 times"): in embeddings mode with no pooling, llm_graph_context::build_pooling takes the same tensor
    // (res->t_embd) and renames it "result_embd_pooled", so "result_norm" no longer exists as a name. Same tensor, same file.
    const std::string norm_name = opt_embeddings ? "result_embd_pooled" : "result_norm";
    if (want_norm) { wanted.push_back(norm_name); files.push_back("norm.f32"); }
    std::vector<std::string> all_files = files;
    all_files.push_back("manifest.json");
    for (const auto & f : all_files) {
        if (path_taken(fs::path(out_dir) / f)) { fprintf(stderr, "error: %s already exists in %s, refusing\n", f.c_str(), out_dir.c_str()); return 2; }
    }
    std::vector<std::string> pool_files;                       // POOLED READ: one per chosen layer, only with --spans
    if (!spans_path.empty()) for (int n : layers) pool_files.push_back("pool_layer_" + std::to_string(n) + ".f32");
    for (const auto & f : pool_files) {
        if (path_taken(fs::path(out_dir) / f)) { fprintf(stderr, "error: %s already exists in %s, refusing\n", f.c_str(), out_dir.c_str()); return 2; }
    }
    { const uint32_t one = 1; uint8_t b; memcpy(&b, &one, 1); if (b != 1) { fprintf(stderr, "error: big-endian host not supported\n"); return 1; } }

    // ---- model and context (plain llama.h API: no common argument parser, so no other engine flag is accepted) ----
    // This build's GPU backend is a separate file loaded at run time (the argument parser the server uses calls
    // ggml_backend_load_all(); this tool does not use that parser, so it loads the backends itself). A run that was
    // asked for the GPU but found none must stop: readings taken on the CPU differ in the last digits from how the
    // production server runs, and a silent fallback would not show.
    // WHERE the backends are loaded from (security review 11-26 + the API review): ggml_backend_load_all() would also search
    // the CURRENT folder and a build-time folder, and the loader then loads any library named by the environment variable
    // GGML_BACKEND_PATH (ggml-backend-reg.cpp, ggml_backend_load_best / ggml_backend_load_all_from_path). So: only the
    // folder this program sits in is searched, and the program refuses to start if that variable is set. This is the one
    // environment variable the tool looks at, and only to refuse.
    if (std::getenv("GGML_BACKEND_PATH") != nullptr) {
        fprintf(stderr, "error: GGML_BACKEND_PATH is set; refusing (it would load a library from outside this folder)\n");
        return 2;
    }
    std::error_code exe_ec;
    const fs::path exe_path = fs::path(argv[0]);
    if (!exe_path.is_absolute() || !fs::is_regular_file(exe_path, exe_ec)) {
        fprintf(stderr, "error: start this program by its full path (argv[0] must be the absolute path of the program file)\n");
        return 2;
    }
    const std::string exe_dir = exe_path.parent_path().string();
    ggml_backend_load_all_from_path(exe_dir.c_str());
    llama_backend_init();
    const bool gpu_seen = llama_supports_gpu_offload();
    if (ngl > 0 && !gpu_seen) {
        fprintf(stderr, "error: --ngl %lld asked for the GPU but no GPU backend was loaded "
                        "(the tool must sit beside the engine's backend files); refusing to run on the CPU\n", ngl);
        return 1;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = (int32_t) ngl;                         // set: n_gpu_layers
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "error: failed to load model %s\n", model_path.c_str()); return 1; }

    const int n_layer = llama_model_n_layer(model);
    const int n_embd  = llama_model_n_embd(model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int n : layers) {
        if (n >= n_layer) { fprintf(stderr, "error: layer %d out of range (model has %d layers)\n", n, n_layer); return 2; }
    }
    for (const auto & it : items) {                               // vocab bound needs the model
        for (llama_token t : it.tokens) {
            if (t >= n_vocab) { fprintf(stderr, "error: items line %ld: token id %d >= vocab size %d\n", it.line_no, t, n_vocab); return 2; }
        }
    }

    capture cap;
    cap.n_embd = n_embd;
    cap.names  = wanted;
    cap.vals.assign(wanted.size(), std::vector<float>(n_embd));
    cap.seen.assign(wanted.size(), 0);
    cap.empty.assign(wanted.size(), 0);
    cap.last_ub.assign(wanted.size(), -1);
    cap.ubatch = opt_ubatch;
    cap.all_out = opt_embeddings;
    cap.pool = !spans_path.empty();                               // POOLED READ: sums only for the chosen layers
    if (cap.pool) {
        cap.pool_sum.assign(layers.size(), std::vector<double>(n_embd, 0.0));
        cap.pool_cnt.assign(layers.size(), 0);
        cap.pool_no.assign(layers.size(), 0);
    }

    // fields set: n_ctx, and WITHOUT --ubatch n_batch = n_ubatch = the longest item rounded up to 256, at least 512 (one
    // ubatch per item, so each wanted tensor is computed once; not the whole ctx, which would only size the compute
    // buffer larger),
    // embeddings off, cb_eval, cb_eval_user_data. Everything else is the library default; the ones that could matter for
    // the numbers are written into the manifest.
    size_t max_tok = 0;
    for (size_t i = 0; i < n_items; i++) max_tok = std::max(max_tok, items[i].tokens.size());
    // With --ubatch N: n_batch = n_ubatch = N exactly, and run_item makes one engine call per micro-batch.
    const uint32_t n_ub = opt_ubatch > 0 ? (uint32_t) opt_ubatch
                                         : (uint32_t) std::max<size_t>(512, ((max_tok + 255) / 256) * 256);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t) n_ctx;
    cparams.n_batch           = n_ub;
    cparams.n_ubatch          = n_ub;
    cparams.embeddings        = opt_embeddings;                 // false unless --embeddings (pooling stays unset = none)
    if (opt_swa_full >= 0) cparams.swa_full = (opt_swa_full == 1);
    else if (opt_ubatch > 0) cparams.swa_full = false;          // --ubatch: the server's kind of cache unless told otherwise
    if (opt_flash == "auto") cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (opt_flash == "on")   cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (opt_flash == "off")  cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.cb_eval           = capture_cb;
    cparams.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "error: failed to create context\n"); return 1; }

    if (opt_ubatch == 0 && (llama_n_ctx(ctx) <= max_tok || llama_n_batch(ctx) < max_tok || llama_n_ubatch(ctx) < max_tok)) {
        fprintf(stderr, "error: context gave n_ctx=%u n_batch=%u n_ubatch=%u, need > / >= %zu tokens\n",
                llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx), max_tok);
        return 1;
    }
    if (opt_ubatch > 0 && (llama_n_ctx(ctx) <= max_tok || llama_n_batch(ctx) != (uint32_t) opt_ubatch ||
                           llama_n_ubatch(ctx) != (uint32_t) opt_ubatch)) {
        fprintf(stderr, "error: context gave n_ctx=%u n_batch=%u n_ubatch=%u, need n_ctx > %zu and both batch sizes = %lld\n",
                llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx), max_tok, opt_ubatch);
        return 1;
    }

    // ---- does the hook change what the model computes? (API review, 11-26) ----
    // With the hook asking for tensors, the scheduler runs the graph in pieces that end at each wanted tensor; a backend
    // may fuse operations differently across such a cut. So: run the first item once with the hook asking for NOTHING (the
    // graph runs whole) and once with it on, and compare the model's final output (the logits at the last token, which
    // depend on every layer) bit for bit. Recorded in the manifest; a difference does not stop the run (the readings are
    // still the model's own states), but it is said loudly, and the caller's cross-check decides.
    cap.off = true;
    run_item(ctx, cap, items[0].tokens, 0, items[0].key);
    const float * lg = llama_get_logits_ith(ctx, -1);
    if (!lg) { fprintf(stderr, "error: no logits after the unsplit pass\n"); return 1; }
    const std::vector<float> logits_whole(lg, lg + n_vocab);
    cap.off = false;
    run_item(ctx, cap, items[0].tokens, 0, items[0].key);
    lg = llama_get_logits_ith(ctx, -1);
    if (!lg) { fprintf(stderr, "error: no logits after the hooked pass\n"); return 1; }
    bool hook_equal = true;
    double hook_max = 0.0;
    for (int j = 0; j < n_vocab; j++) {
        if (memcmp(&logits_whole[j], &lg[j], sizeof(float)) != 0) hook_equal = false;
        hook_max = std::max(hook_max, std::fabs((double) logits_whole[j] - (double) lg[j]));
    }
    fprintf(stderr, "tm-layer-readings: hook on vs off, last-token logits: %s (max abs diff %.9g)\n",
            hook_equal ? "bit-identical" : "DIFFERENT", hook_max);

    // ---- determinism self-check: first item twice, bit for bit; a difference STOPS the run (by design) ----
    run_item(ctx, cap, items[0].tokens, 0, items[0].key);
    const std::vector<std::vector<float>> first = cap.vals;
    // how the engine presented each wanted tensor over the first item's micro-batches (recorded in the manifest)
    const std::vector<int> first_seen = cap.seen, first_empty = cap.empty;
    run_item(ctx, cap, items[0].tokens, 0, items[0].key);
    bool det_equal = true;
    double det_max = 0.0;
    for (size_t i = 0; i < first.size(); i++) {
        for (int j = 0; j < n_embd; j++) {
            if (memcmp(&first[i][j], &cap.vals[i][j], sizeof(float)) != 0) det_equal = false;
            det_max = std::max(det_max, std::fabs((double) first[i][j] - (double) cap.vals[i][j]));
        }
    }
    fprintf(stderr, "tm-layer-readings: determinism self-check: %s (max abs diff %.9g)\n",
            det_equal ? "equal" : "NOT equal", det_max);
    if (!det_equal) {
        fprintf(stderr, "error: the same item gave different readings twice; stopping (no manifest is written)\n");
        return 1;
    }

    // ---- main loop ----
    std::vector<FILE *> fps;
    for (const auto & f : files) {
        const fs::path p = fs::path(out_dir) / f;
        if (path_taken(p)) { fprintf(stderr, "error: %s appeared meanwhile, refusing\n", f.c_str()); return 2; }
        FILE * fp = fopen(p.string().c_str(), "wb");
        if (!fp) { fprintf(stderr, "error: cannot create %s\n", p.string().c_str()); return 1; }
        fps.push_back(fp);
    }
    // POOLED READ: the pool files are created here with the others (the simpler way); a layer found not poolable has
    // its file removed after the loop (that also covers a layer that showed it only on a later item).
    std::vector<FILE *> pool_fps;
    for (const auto & f : pool_files) {
        const fs::path p = fs::path(out_dir) / f;
        if (path_taken(p)) { fprintf(stderr, "error: %s appeared meanwhile, refusing\n", f.c_str()); return 2; }
        FILE * fp = fopen(p.string().c_str(), "wb");
        if (!fp) { fprintf(stderr, "error: cannot create %s\n", p.string().c_str()); return 1; }
        pool_fps.push_back(fp);
    }
    std::vector<float> pool_mean(cap.pool ? n_embd : 0);
    cap.pool_acc = cap.pool;                                     // accumulate only in this per-item pass that writes rows
    for (size_t i = 0; i < n_items; i++) {
        if (cap.pool) { cap.pool_start = span_start[i]; cap.pool_end = span_end[i]; }
        run_item(ctx, cap, items[i].tokens, i, items[i].key);
        for (size_t k = 0; k < fps.size(); k++) {
            if (fwrite(cap.vals[k].data(), sizeof(float), n_embd, fps[k]) != (size_t) n_embd) {
                fprintf(stderr, "error: write failed for %s at item %zu\n", files[k].c_str(), i);
                return 1;
            }
        }
        if (cap.pool) {
            const int64_t want = span_end[i] - span_start[i];
            for (size_t k = 0; k < layers.size(); k++) {
                if (cap.pool_no[k]) continue;
                if (cap.pool_cnt[k] != want) {
                    fprintf(stderr, "error: item %zu (%s): pooled read of layer %d added %lld columns, expected %lld (span [%lld, %lld))\n",
                            i, items[i].key.c_str(), layers[k], (long long) cap.pool_cnt[k], (long long) want,
                            (long long) span_start[i], (long long) span_end[i]);
                    return 1;
                }
                for (int e = 0; e < n_embd; e++) pool_mean[e] = (float) (cap.pool_sum[k][e] / (double) cap.pool_cnt[k]);
                if (fwrite(pool_mean.data(), sizeof(float), n_embd, pool_fps[k]) != (size_t) n_embd) {
                    fprintf(stderr, "error: write failed for %s at item %zu\n", pool_files[k].c_str(), i);
                    return 1;
                }
            }
            for (size_t k = 0; k < layers.size(); k++) {
                std::fill(cap.pool_sum[k].begin(), cap.pool_sum[k].end(), 0.0);
                cap.pool_cnt[k] = 0;
            }
        }
        if ((i + 1) % (opt_ubatch > 0 ? 10 : 500) == 0) fprintf(stderr, "tm-layer-readings: %zu / %zu items\n", i + 1, n_items);
    }
    cap.pool_acc = false;
    for (size_t k = 0; k < fps.size(); k++) {
        if (fclose(fps[k]) != 0) { fprintf(stderr, "error: closing %s failed\n", files[k].c_str()); return 1; }
    }
    for (size_t k = 0; k < pool_fps.size(); k++) {
        if (fclose(pool_fps[k]) != 0) { fprintf(stderr, "error: closing %s failed\n", pool_files[k].c_str()); return 1; }
    }
    for (size_t k = 0; k < pool_files.size(); k++) {
        if (!cap.pool_no[k]) continue;
        std::error_code rec;
        if (!fs::remove(fs::path(out_dir) / pool_files[k], rec) || rec) {
            fprintf(stderr, "error: removing %s (layer not poolable) failed\n", pool_files[k].c_str());
            return 1;
        }
    }

    // ---- manifest (only after a complete run) ----
    std::string js = "{\n";
    js += "  \"tool\": \"tm-layer-readings\",\n";
    js += "  \"model\": " + json_str(model_path) + ",\n";
    js += "  \"n_layer\": " + std::to_string(n_layer) + ",\n";
    js += "  \"n_embd\": " + std::to_string(n_embd) + ",\n";
    js += "  \"n_vocab\": " + std::to_string(n_vocab) + ",\n";
    js += "  \"layers\": [";
    for (size_t k = 0; k < layers.size(); k++) js += (k ? ", " : "") + std::to_string(layers[k]);
    js += "],\n";
    js += std::string("  \"norm\": ") + (want_norm ? "true" : "false") + ",\n";
    js += "  \"n_items\": " + std::to_string(n_items) + ",\n";
    js += "  \"ctx\": " + std::to_string(n_ctx) + ",\n";
    js += "  \"ngl\": " + std::to_string(ngl) + ",\n";
    js += std::string("  \"gpu_backend_loaded\": ") + (gpu_seen ? "true" : "false") + ",\n";
    js += std::string("  \"ngl_covers_all_layers\": ") + (ngl >= n_layer ? "true" : "false") + ",\n";
    js += "  \"backends_loaded_from\": " + json_str(exe_dir) + ",\n";
    js += "  \"norm_tensor_name\": " + json_str(norm_name) + ",\n";
    js += std::string("  \"switches\": {\"embeddings\": ") + (cparams.embeddings ? "true" : "false") +
          ", \"swa_full\": " + (cparams.swa_full ? "true" : "false") + ", \"swa_full_given\": " + (opt_swa_full >= 0 ? "true" : "false") +
          ", \"flash_attn_given\": " + json_str(opt_flash) + "},\n";
    // micro_batch 0 = one micro-batch per item; N = fixed micro-batches of N tokens, one engine call each, the reading
    // taken from the final one (each item's count is in "items" as n_ubatches)
    js += "  \"micro_batch\": " + std::to_string(opt_ubatch) + ",\n";
    js += "  \"n_batch\": " + std::to_string(llama_n_batch(ctx)) + ",\n";
    js += "  \"n_ubatch\": " + std::to_string(llama_n_ubatch(ctx)) + ",\n";
    js += "  \"context_defaults_used\": {\"flash_attn_type\": " + std::to_string((int) cparams.flash_attn_type) +
          ", \"type_k\": " + std::to_string((int) cparams.type_k) + ", \"type_v\": " + std::to_string((int) cparams.type_v) +
          ", \"offload_kqv\": " + (cparams.offload_kqv ? "true" : "false") + "},\n";
    char hbuf[64];
    snprintf(hbuf, sizeof(hbuf), "%.9g", hook_max);
    js += std::string("  \"hook_on_vs_off_last_token_logits\": {\"bit_identical\": ") + (hook_equal ? "true" : "false") +
          ", \"max_abs_diff\": " + hbuf + "},\n";
    char dbuf[64];
    snprintf(dbuf, sizeof(dbuf), "%.9g", det_max);
    js += "  \"determinism_check\": {\"item\": " + json_str(items[0].key) + ", \"equal\": " +
          (det_equal ? "true" : "false") + ", \"max_abs_diff\": " + dbuf + ", \"n_ubatches\": " +
          std::to_string(opt_ubatch > 0 ? (items[0].tokens.size() + (size_t) opt_ubatch - 1) / (size_t) opt_ubatch : 1) + "},\n";
    js += "  \"first_item_captures\": {";
    for (size_t k = 0; k < wanted.size(); k++) {
        js += (k ? ", " : "") + json_str(wanted[k]) + ": [" + std::to_string(first_seen[k]) + ", " + std::to_string(first_empty[k]) + "]";
    }
    js += "},\n";
    js += "  \"system_info\": " + json_str(llama_print_system_info()) + ",\n";
    if (cap.pool) {                                              // POOLED READ: only with --spans
        js += "  \"spans_file\": " + json_str(spans_path) + ",\n";
        js += "  \"pool_layers\": [";
        bool any = false;
        for (size_t k = 0; k < layers.size(); k++) {
            if (cap.pool_no[k]) continue;
            js += (any ? ", " : "") + std::to_string(layers[k]);
            any = true;
        }
        js += "],\n";
        js += "  \"pool_layers_skipped\": [";
        any = false;
        for (size_t k = 0; k < layers.size(); k++) {
            if (!cap.pool_no[k]) continue;
            js += (any ? ", " : "") + std::string("{\"layer\": ") + std::to_string(layers[k]) +
                  ", \"reason\": " + json_str("tensor holds output rows only") + "}";
            any = true;
        }
        js += "],\n";
    }
    js += "  \"items\": [\n";
    for (size_t i = 0; i < n_items; i++) {
        js += "    {\"k\": " + json_str(items[i].key) + ", \"n_tokens\": " +
              std::to_string(items[i].tokens.size()) + ", \"n_ubatches\": " +
              std::to_string(opt_ubatch > 0 ? (items[i].tokens.size() + (size_t) opt_ubatch - 1) / (size_t) opt_ubatch : 1) +
              (cap.pool ? ", \"span\": [" + std::to_string(span_start[i]) + ", " + std::to_string(span_end[i]) + "]" : std::string()) +
              "}" + (i + 1 < n_items ? ",\n" : "\n");
    }
    js += "  ]\n}\n";

    const fs::path mpath = fs::path(out_dir) / "manifest.json";
    if (path_taken(mpath)) { fprintf(stderr, "error: manifest.json appeared meanwhile, refusing\n"); return 2; }
    FILE * mf = fopen(mpath.string().c_str(), "wb");
    if (!mf) { fprintf(stderr, "error: cannot create manifest.json\n"); return 1; }
    const bool ok = fwrite(js.data(), 1, js.size(), mf) == js.size();
    if (fclose(mf) != 0 || !ok) {
        std::remove(mpath.string().c_str()); // our own incomplete file; no half manifest
        fprintf(stderr, "error: writing manifest.json failed\n");
        return 1;
    }

    printf("wrote %zu items:", n_items);
    for (const auto & f : all_files) printf(" %s", f.c_str());
    for (size_t k = 0; k < pool_files.size(); k++) if (!cap.pool_no[k]) printf(" %s", pool_files[k].c_str());
    printf("\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}