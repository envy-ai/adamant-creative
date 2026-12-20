// include/basalt/core/diag.hpp - the engine's diagnostic switches, set from the command line before any work starts.
#pragma once

#include <cstdlib>
#include <map>
#include <string>

namespace basalt::core {

struct Diag {
    bool profile = false;      ///< --profile: per-stage GPU stamps of the verify window (turns PDL off; not for A/B)
    bool wait_stats = false;   ///< --wait-stats: the MoE tail's wait counters, one report per 200 windows
    bool decode_timing = false;   ///< --decode-timing: the per-request decode timing line
    std::string draft_log;     ///< --draft-log FILE: one line per verify window (width, accepted, ms)
    bool zero_doorbell = false;   ///< --force-zero-doorbell: every window on the zero-doorbell graph (a scheduling test)
    std::map<std::string, double> exp;   ///< --exp NAME=V: short-lived experiment gates, removed when they resolve
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

inline bool parse_experiments(const std::string& list) {
    for (size_t at = 0; at < list.size();) {
        size_t end = list.find(',', at);
        if (end == std::string::npos) end = list.size();
        const std::string kv = list.substr(at, end - at);
        at = end + 1;
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0) return false;
        diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
    }
    return true;
}

// The value of experiment gate `name` (--exp name=V), or `def` when it was not given.
inline double exp_flag(const char* name, double def = 0.0) {
    const auto& m = diagnostics().exp;
    const auto it = m.find(name);
    return it == m.end() ? def : it->second;
}

}  // namespace basalt::core
