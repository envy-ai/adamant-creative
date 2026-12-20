#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd) {
    // the shared expert and its scalar gate
    if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
    if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
    if (qfn_lora::active()) {
        const auto& a = qfn_lora::current->layers[v.layer()];
        lora_add(a.gate, m.mixed, m.sgate, T, m.lora_tmp, m.cs);
        lora_add(a.up, m.mixed, m.sup, T, m.lora_tmp, m.cs);
        lora_swiglu_pair(m.sgate, m.sup, m.sh_h, T * SFF, m.cs);
    } else swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
    if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
    if (qfn_lora::active())
        lora_add(qfn_lora::current->layers[v.layer()].down, m.sgate, m.shared, T, m.lora_tmp, m.cs);
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::prefill
