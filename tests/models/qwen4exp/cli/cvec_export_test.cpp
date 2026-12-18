#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include "models/qwen4exp/cli/control_vectors.hpp"

#include <array>
#include <cstdio>
#include <cstring>

int main() {
    using basalt::models::qwen4exp::cli::write_control_vector;
    const std::string path = basalt::platform::temp_dir() + "/basalt-cvec-" +
                             std::to_string(basalt::platform::process_id()) + ".gguf";
    const std::array<float, 10> directions{0.125f, 1.f, -2.f, 3.f, 0.f, -1.f, 0.5f, 4.f, -3.f, 5.f};
    std::string err;
    if (!write_control_vector(path, 5, directions, err)) {
        std::printf("%s\n", err.c_str());
        return 1;
    }
    bool valid = !write_control_vector(path, 10, directions, err);
    {
        const basalt::GgufFile file(path);
        const auto* arch = file.get("general.architecture");
        const auto* hint = file.get("controlvector.model_hint");
        valid = valid && arch && arch->s == "controlvector" && hint && hint->s == "qwen4exp" &&
                file.tensors().size() == 2;
        for (size_t i = 0; i < 2; ++i) {
            const auto* tensor = file.find("direction." + std::to_string(i + 1));
            valid = valid && tensor && tensor->type == 0 && tensor->shape == std::vector<uint64_t>{5} &&
                    std::memcmp(file.tensor_data(*tensor), directions.data() + i * 5, 5 * sizeof(float)) == 0;
        }
    }
    basalt::platform::remove_file(path);
    if (!valid) std::puts("invalid exported control vector");
    return valid ? 0 : 1;
}
