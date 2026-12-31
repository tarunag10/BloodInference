// Pinned llama.cpp b6500. One token per decode, synchronous, CPU only.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>
using Clock = std::chrono::steady_clock;
static int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
static std::vector<llama_token> parse(std::string s) {
    for (char &c:s) if (c=='[' || c==']' || c==',') c=' ';
    std::istringstream in(s);
    std::vector<llama_token> out;
    for (int id;in>>id;) out.push_back(id);
    return out;
}
int main(int argc, char **argv) {
    if (argc!=5) return 2;
    auto prompt=parse(argv[2]), trace=parse(argv[3]);
    int threads=std::stoi(argv[4]);
    if (threads<1 || prompt.empty() || trace.empty() || prompt.size()+trace.size()>2048) return 2;
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.use_mmap=false;
    auto *model=llama_model_load_from_file(argv[1],mp);
    if (!model) return 1;
    auto cp=llama_context_default_params();
    cp.n_ctx=2048;
    cp.n_batch=cp.n_ubatch=1;
    cp.n_threads=cp.n_threads_batch=threads;
    cp.type_k=cp.type_v=GGML_TYPE_F32;
    cp.offload_kqv=false;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx=llama_init_from_model(model,cp);
    if (!ctx) return 1;
    int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto step=[&](llama_token id) {
        if (id<0 || id>=vocab || llama_decode(ctx,llama_batch_get_one(&id,1))!=0) std::exit(3);
        llama_synchronize(ctx);
    };
    auto top=[&]() {
        auto *p=llama_get_logits_ith(ctx,-1);
        return std::max_element(p,p+vocab)-p;
    };
    step(prompt.front());
    llama_memory_clear(llama_get_memory(ctx),true);
    auto start=Clock::now();
    for (auto id:prompt) step(id);
    auto pp=elapsed(start);
    std::vector<int> tops{int(top())};
    std::cout<<"{\"prefill_ns\":"<<pp<<",\"steps_ns\":[";
    for (auto id:trace) {
        start=Clock::now();
        step(id);
        auto ns=elapsed(start);
        if(tops.size()>1) std::cout<<',';
        std::cout<<ns;
        tops.push_back(top());
    }
    std::cout<<"],\"top\":[";
    for(size_t i=0;i<tops.size();++i) std::cout<<(i?",":"")<<tops[i];
    std::cout<<"],\"bits\":[";
    auto *p=llama_get_logits_ith(ctx,-1);
    for(int i=0;i<vocab;++i) {
        uint32_t bits;
        std::memcpy(&bits,p+i,4);
        std::cout<<(i?",":"")<<bits;
    }
    std::cout<<"]}\n";
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
