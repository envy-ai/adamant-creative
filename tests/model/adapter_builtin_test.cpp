// tests/model/adapter_builtin_test.cpp - the program's own registration: the real adapter, once, and its load contract.
// Linking the models needs the CUDA runtime, so this runs where that is installed; no GPU work.
#include "basalt/model/adapter.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <memory>

int main() {
    using namespace basalt;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    models::register_builtin_models();
    models::register_builtin_models();
    check(model::find_adapter("qwen4exp") != nullptr, "the qwen4exp adapter is registered");
    check(model::find_adapter("mistral5") != nullptr, "the mistral5 adapter is registered");
    const auto* ds = model::find_adapter("deepseek41");
    check(ds && std::string(ds->pretokenizer().name) == "joyai-llm", "deepseek41 registers its pretokenizer");
    if (ds) {
        program::CommonOptions o;
        int i = 0, code = 0;
        char flag[] = "--expert-spill-cache", dir[] = "spill";
        char* argv[] = {flag, dir};
        model::FlagArgs args(2, argv, i);
        check(!o.no_expert_learning && o.expert_spill_cache.empty(), "expert learning defaults on and spill copies off");
        check(ds->parse_flag(flag, args, o, code) && o.expert_spill_cache == dir, "deepseek41 accepts a spill cache");
        check(ds->parse_flag("--no-expert-learning", args, o, code) && o.no_expert_learning, "deepseek41 learning opt-out");
    }
    if (const auto* nano = model::find_adapter("mistral5")) {
        for (int slots : {0, 1, 6}) {
            program::CommonOptions o;
            o.serve = true;
            o.prompt_cache = slots;
            check(!nano->finish_flags(o) && o.prompt_cache == slots, "mistral5 honors the prompt checkpoint budget");
        }
    }
    const size_t expected = model::find_adapter("qwen35moe") ? 4 : 3;
    check(model::adapter_names().size() == expected, "registering twice keeps one adapter per name");
    if (const model::ModelAdapter* qw = model::find_adapter("qwen4exp")) {
        std::unique_ptr<model::LoadedModel> loaded;
        check(qw->load({}, loaded).status == model::Status::NotImplemented, "qwen4exp has no shared-server load: it runs its own start");
    }
    return failures ? 1 : 0;
}
