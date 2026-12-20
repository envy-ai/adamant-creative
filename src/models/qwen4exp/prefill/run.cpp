#include "run.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err,
                       std::span<float> rows, ReadProgress* progress) {
    err.clear();
    if (impl_->loan_head && !impl_->loan_head->prepare_loan(err)) return false;
    struct Restore {
        core::NativeHead* head;
        ~Restore() { if (head) head->restore_loan(); }
    } restore{impl_->loan_head};
    Run run(*this, tokens, n, pos0, err, rows, progress);
    return run.execute();
}

bool Prefill::read_final_residuals(std::span<const int64_t> tokens, std::span<float> rows, std::string& err) {
    auto& m = *impl_;
    const auto& g = *m.g;
    if (stage_lb_ != 0 || stage_le_ != g.n_layers || next_ != nullptr || tokens.empty() ||
        rows.size() != (size_t) (g.n_layers - 1) * (size_t) (g.hc * g.n_embd)) {
        err = "prefill: invalid control-vector capture";
        return false;
    }
    core::session_zero(*m.ss, g, nullptr, m.cs);
    const bool ok = run_impl(tokens.data(), (int64_t) tokens.size(), 0, err, rows);
    // On error the stream can still have copies queued into the caller's rows.
    if (!ok) cudaStreamSynchronize((cudaStream_t) m.cs);
    return ok;
}

bool Prefill::Run::execute() {
    if (qfn_lora::active()) {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        const auto& mp = mmq_plan();
        // This adapter format targets Flash-Next's native MoE. The batched
        // path needs each expert on the primary GPU in its full MMQ buffers.
        if (!m.lora_tmp || !m.lora_ids || LB != 0 || LE != 48 || g.n_layers != 48 ||
            N != 2560 || FF != 640 || NE != 512 || K != 10 || g.dense() ||
            m.pp || m.ring_peer || m.remote_cache || m.remote_dev != -1 || !lay.native ||
            !mp.any || mp.fallback) {
            err = "prefill LoRA requires the single-GPU native Flash-Next MMQ layout";
            return false;
        }
        for (int64_t l = LB; l < LE; ++l) {
            if (lay.fmt[(size_t) l].tail != 0) {
                err = "prefill LoRA does not support expert tail scaling";
                return false;
            }
        }
        if (ple_on && !ple_batch) {
            err = "prefill LoRA requires the batched PLE projections";
            return false;
        }
    }
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    owner.rows_in_place_ = false;
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    for (int64_t c0 = 0; c0 < n;) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        {
            Chunk chunk(*this, c0);
            const int64_t next = c0 + chunk.T;
            if (m.paired && chunk.stream_all && next < n && chunk_len(next) >= stream_all_min() &&
                first_stage && !owner.next_ && !rows_in_place && residual_rows.empty() &&
                owner.pair_boundary && owner.pair_boundary(pos0 + next)) {
                Chunk second(*this, next);
                if (!chunk.execute_pair(second)) return false;
                c0 = next + second.T;
            } else {
                c0 = next;
                if (!chunk.execute()) return false;
                const int flow = chunk.finish();
                if (flow < 0) return false;
                if (flow > 0) break;
            }
        }
        if (progress && c0 < n) {
            // Publish the PLE window before any checkpoint of this completed group.
            ss.ple_prev[0] = prev[0];
            ss.ple_prev[1] = prev[1];
            const GroupAction action = progress->after_group(pos0 + c0, err);
            if (action == GroupAction::error) return false;
            if (action == GroupAction::pause) {
                progress->paused_at = pos0 + c0;
                if (m.hist_on && !rows_in_place) m.hist_tokens -= n - c0;
                break;
            }
        }
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

bool Prefill::Run::Chunk::execute_pair(Chunk& next) {
    hold_layer = true;
    next.issuer_owner = this;
    owner.stats_.chunks += 2;
    basalt::log::info("basalt serve", "paired prompt: %lld + %lld tokens at %lld",
                      (long long) T, (long long) next.T, (long long) p0);
    m.pair_steps_host.resize(m.steps_host.size());
    m.pair_tok_host.resize(m.tok_host.size());
    auto second = [&](auto fn) {
        std::swap(m.R, m.pair_R);
        std::swap(m.steps_dev, m.pair_steps);
        m.steps_host.swap(m.pair_steps_host);
        m.tok_host.swap(m.pair_tok_host);
        const bool ok = fn();
        m.tok_host.swap(m.pair_tok_host);
        m.steps_host.swap(m.pair_steps_host);
        std::swap(m.steps_dev, m.pair_steps);
        std::swap(m.R, m.pair_R);
        return ok;
    };
    if (!inputs() || !second([&] { return next.inputs(); }) || !start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    for (int64_t l = LB; l < LE; ++l) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        if (owner.on_layer) owner.on_layer(l, g.n_layers, T + next.T, p0);
        if (!layer(l) || !second([&] { return next.layer(l); })) return false;
    }
    if (finish() != 0) return false;
    return second([&] { return next.finish() == 0; });
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    const bool capture = !run.residual_rows.empty() && c0 + T == run.n;
    for (int64_t l = LB; l < LE; ++l) {
        if (!layer(l)) return false;
        if (capture && l > 0) {
            const size_t width = (size_t) (g.hc * g.n_embd);
            const auto result = cudaMemcpyAsync(run.residual_rows.data() + (size_t) (l - 1) * width,
                                                m.R + (size_t) (T - 1) * width,
                                                width * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
            if (result != cudaSuccess) {
                err = std::string("prefill: copying layer residual: ") + cudaGetErrorString(result);
                return false;
            }
        }
    }
    return true;
}

}  // namespace basalt::prefill
