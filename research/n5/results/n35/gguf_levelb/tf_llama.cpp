// N5 G631: teacher-forced logits from llama.cpp (libllama + libllama-common of the build that served the 26/32 rows),
// the GGUF counterpart of `build/carthage-native tfdump`. The server's own setup path: the arguments are parsed by
// common_params_parse as LLAMA_EXAMPLE_SERVER, server_prepare_params' n_parallel rule and server_output_limits'
// output caps are applied, then common_init_from_params loads the model and the context (with its warmup), as
// tools/server/server-context.cpp load_model does. Every decode is on sequence 0.
//
//   tf_llama OUT.f32 -m GGUF -c 24576 -np 1 -ngl 99 --n-cpu-moe 39 ...      (the server's flags, verbatim)
//
// stdin, one command per line; stdout: one JSON line per command after the line READY {...}:
//   R              clear the memory (a new sequence from position 0)
//   B0 id id ...   one llama_decode of the ids as one batch, no output row
//   B1 id id ...   the same, the logits of its last token appended to OUT.f32 (one row of n_vocab floats)
//   S id id ...    each id its own one-token llama_decode with logits, each row appended (the server's decode step)
// Untrusted input is only the GGUF, read by libllama itself; the ids are range-checked against the vocabulary.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "speculative.h"

#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static bool decode(llama_context * ctx, llama_batch & batch, const std::vector<llama_token> & ids, int & pos, bool out) {
    batch.n_tokens = 0;
    for (size_t i = 0; i < ids.size(); i++) {
        const int k = batch.n_tokens++;
        batch.token[k] = ids[i];
        batch.pos[k] = pos++;
        batch.n_seq_id[k] = 1;
        batch.seq_id[k][0] = 0;
        batch.logits[k] = (out && i + 1 == ids.size()) ? 1 : 0;
    }
    return llama_decode(ctx, batch) == 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s OUT.f32 SERVER-ARGS...\n", argv[0]);
        return 2;
    }
    const std::string out_path = argv[1];
    argv[1] = argv[0];  // the parser sees argv[0] then the server's arguments
    common_params params;
    if (!common_params_parse(argc - 1, argv + 1, params, LLAMA_EXAMPLE_SERVER)) {
        return 2;
    }
    if (params.n_parallel < 0) {  // server_prepare_params
        params.n_parallel = 4;
        params.kv_unified = true;
    }
    const auto lim = common_speculative_get_output_limits(params.n_batch, params.n_parallel,
                                                          common_speculative_n_max(&params.speculative));
    params.n_outputs_max = std::max<int32_t>(1, lim.total);  // server_output_limits / load_model
    params.n_outputs_max_per_seq = std::max<int32_t>(1, lim.per_seq);

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (model == nullptr || ctx == nullptr) {
        fprintf(stderr, "failed to load the model\n");
        return 3;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_batch = (int) llama_n_batch(ctx);
    FILE * f = fopen(out_path.c_str(), "wb");
    if (f == nullptr) {
        fprintf(stderr, "cannot open %s\n", out_path.c_str());
        return 4;
    }
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    printf("READY {\"n_vocab\": %d, \"n_ctx\": %u, \"n_batch\": %d, \"n_ubatch\": %u, \"n_threads\": %d, "
           "\"n_threads_batch\": %d, \"n_parallel\": %d, \"n_outputs_max\": %d, \"flash_attn_type\": %d, "
           "\"type_k\": %d, \"type_v\": %d, \"n_gpu_layers\": %d, \"buft_overrides\": %zu}\n",
           n_vocab, llama_n_ctx(ctx), n_batch, llama_n_ubatch(ctx), llama_n_threads(ctx), llama_n_threads_batch(ctx),
           params.n_parallel, params.n_outputs_max, (int) params.flash_attn_type, (int) params.cache_type_k,
           (int) params.cache_type_v, params.n_gpu_layers,
           params.tensor_buft_overrides.empty() ? (size_t) 0 : params.tensor_buft_overrides.size() - 1);
    fflush(stdout);

    int pos = 0;
    long long rows_total = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        std::vector<llama_token> ids;
        long long v;
        while (in >> v) {
            if (v < 0 || v >= n_vocab) {
                fprintf(stderr, "token id %lld outside the vocabulary\n", v);
                return 5;
            }
            ids.push_back((llama_token) v);
        }
        int rows = 0;
        if (cmd == "R") {
            llama_memory_clear(llama_get_memory(ctx), true);
            pos = 0;
        } else if (cmd == "B0" || cmd == "B1") {
            if (ids.empty() || (int) ids.size() > n_batch) {
                fprintf(stderr, "a batch of %zu tokens (n_batch %d)\n", ids.size(), n_batch);
                return 6;
            }
            const bool out = cmd == "B1";
            if (!decode(ctx, batch, ids, pos, out)) {
                fprintf(stderr, "llama_decode failed at position %d\n", pos);
                return 7;
            }
            if (out) {
                fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), n_vocab, f);
                rows = 1;
            }
        } else if (cmd == "S") {
            for (llama_token t : ids) {
                if (!decode(ctx, batch, {t}, pos, true)) {
                    fprintf(stderr, "llama_decode failed at position %d\n", pos);
                    return 7;
                }
                fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), n_vocab, f);
                rows++;
            }
        } else {
            fprintf(stderr, "unknown command '%s'\n", cmd.c_str());
            return 8;
        }
        rows_total += rows;
        printf("{\"cmd\": \"%s\", \"tokens\": %zu, \"rows\": %d, \"pos\": %d}\n", cmd.c_str(), ids.size(), rows, pos);
        fflush(stdout);
    }
    if (fclose(f) != 0) {
        return 9;
    }
    llama_batch_free(batch);
    fprintf(stderr, "done: %lld rows\n", rows_total);
    return 0;
}
