#include "basalt/models/qwen4exp/shared_names.hpp"
#include "control_vectors.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/tokenizer.hpp"
#include "basalt/program/pretok_qwen35.hpp"
#include "models/qwen4exp/adapter.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace basalt::models::qwen4exp::cli {

bool read_control_prompts(const Options& o, const basalt::core::ModelFile& model, ControlPrompts& groups,
                          std::string& err) {
    std::vector<uint8_t> vocab, merges, types, config;
    if (!basalt::core::read_range(model.range("tokenizer/vocab.json"), vocab, err) ||
        !basalt::core::read_range(model.range("tokenizer/merges.txt"), merges, err) ||
        !basalt::core::read_range(model.range("tokenizer/token_type.json"), types, err) ||
        !basalt::core::read_range(model.range("tokenizer/tokenizer.json"), config, err)) return false;
    basalt::core::Json tokenizer_config;
    if (!basalt::core::parse_json(reinterpret_cast<const char*>(config.data()), config.size(), tokenizer_config, err))
        return false;
    const auto* pre = tokenizer_config.get("pre");
    if (pre == nullptr || !pre->is_string() || (pre->s != "qwen35" && pre->s != "qwen4")) {
        err = "unsupported prompt tokenizer";
        return false;
    }
    const auto view = [](const std::vector<uint8_t>& bytes) {
        return bytes.empty() ? std::string_view{}
                             : std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    basalt::program::Tokenizer tok;
    tok.set_pretokenize(program::tokenizer::pretok_qwen35);
    tok.set_ignore_merges(pre->s == "qwen4");
    if (!tok.load(view(vocab), view(merges), view(types), err)) return false;

    const ControlVectorFiles& files = *o.cvec_extract;
    const std::array<const std::string*, 2> paths{&files.positive, &files.negative};
    for (size_t i = 0; i < paths.size(); ++i) {
        const std::string& path = *paths[i];
        std::vector<uint8_t> bytes;
        if (!basalt::core::read_range(basalt::core::FileRange(path), bytes, err)) return false;
        std::string_view input = view(bytes);
        if (input.starts_with("\xef\xbb\xbf")) input.remove_prefix(3);
        size_t line_no = 0;
        while (!input.empty()) {
            ++line_no;
            const size_t end = input.find('\n');
            std::string_view line = input.substr(0, end);
            input.remove_prefix(end == std::string_view::npos ? input.size() : end + 1);
            if (line.ends_with('\r')) line.remove_suffix(1);
            if (line.find_first_not_of(" \t\r") == std::string_view::npos) continue;
            std::vector<int32_t> ids;
            if (line.find('\0') != std::string_view::npos) {
                err = "NUL byte in prompt";
            } else if (tok.encode(line, false, {}, ids, err)) {
                if (ids.empty()) err = "prompt encodes to no tokens";
                else if (o.max_context <= 0 || ids.size() > (uint64_t) o.max_context)
                    err = "prompt of " + std::to_string(ids.size()) + " tokens exceeds --max-context";
                else {
                    groups[i].emplace_back(ids.begin(), ids.end());
                    continue;
                }
            }
            err = path + ":" + std::to_string(line_no) + ": " + err;
            return false;
        }
        if (groups[i].empty()) {
            err = path + ": no prompts";
            return false;
        }
    }
    return true;
}

bool write_control_vector(const std::string& path, int64_t width, std::span<const float> directions, std::string& err) {
    static_assert(std::endian::native == std::endian::little);
    if (width <= 0 || directions.empty() || directions.size() % (size_t) width != 0) {
        err = "invalid control-vector dimensions";
        return false;
    }
    constexpr uint64_t alignment = 32;
    const auto aligned = [](uint64_t size) { return (size + alignment - 1) / alignment * alignment; };
    const size_t layers = directions.size() / (size_t) width;
    const uint64_t bytes_per_layer = (uint64_t) width * sizeof(float);
    std::vector<uint8_t> data;
    const auto put = [&](const void* p, size_t size) {
        const auto* begin = static_cast<const uint8_t*>(p);
        data.insert(data.end(), begin, begin + size);
    };
    const auto u32 = [&](uint32_t value) { put(&value, sizeof(value)); };
    const auto u64 = [&](uint64_t value) { put(&value, sizeof(value)); };
    const auto str = [&](std::string_view value) { u64(value.size()); put(value.data(), value.size()); };
    u32(0x46554747u);
    u32(3);
    u64(layers);
    u64(2);
    const auto metadata = [&](std::string_view key, std::string_view value) {
        str(key);
        u32((uint32_t) basalt::MetaType::STRING);
        str(value);
    };
    metadata("general.architecture", "controlvector");
    metadata("controlvector.model_hint", "qwen4exp");
    for (size_t i = 0; i < layers; ++i) {
        str("direction." + std::to_string(i + 1));
        u32(1);
        u64((uint64_t) width);
        u32(0);
        u64(i * aligned(bytes_per_layer));
    }
    data.resize(aligned(data.size()), 0);
    for (size_t i = 0; i < layers; ++i) {
        put(directions.data() + i * (size_t) width, bytes_per_layer);
        data.resize(aligned(data.size()), 0);
    }
    std::FILE* file = basalt::platform::open_file_utf8(path, "wbx");
    if (file == nullptr) {
        err = path + ": cannot create output (use a new path)";
        return false;
    }
    const bool wrote = std::fwrite(data.data(), 1, data.size(), file) == data.size();
    const bool closed = std::fclose(file) == 0;
    if (!wrote || !closed) {
        basalt::platform::remove_file(path);
        err = path + ": cannot write control vector";
        return false;
    }
    return true;
}

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports.
bool load_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const basalt::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                basalt::log::warn("basalt generate", "%s was made for '%s', not qwen4exp", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!basalt::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, N, g.hc, err, o.cvec_decode_only)) return false;
    summary = std::string(o.cvec_mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "") +
              (o.cvec_decode_only ? ":decode-only" : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    basalt::log::info("basalt generate", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
