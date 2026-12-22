#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

inline int64_t message_checkpoint_boundary(const std::vector<int64_t>& ids, int64_t resume,
        int64_t turn_at, int64_t turn_token, int64_t min_prefix = 8192, int64_t max_tail = 1024) {
    if (resume < 0 || turn_token < 0 || turn_at <= resume || turn_at >= int64_t(ids.size()) ||
        ids[std::size_t(turn_at)] != turn_token || min_prefix < 0 || max_tail <= 0) return -1;
    for (int64_t i = turn_at - 1; i > resume; --i) {
        if (turn_at - i > max_tail) return -1;
        if (ids[std::size_t(i)] == turn_token) return i >= min_prefix ? i : -1;
    }
    return -1;
}

/// Where a new chat's shared start ends: the first turn whose role is not the first turn's, so after every leading
/// system turn (Qwen4 writes two: the effort line with the tools, then the system prompt, #361).  -1 when that is under
/// `min_tokens` or not before `last_turn`.
inline int64_t root_checkpoint_boundary(const std::vector<int64_t>& ids, int64_t last_turn, int64_t turn_token,
                                        int64_t min_tokens) {
    if (turn_token < 0 || min_tokens <= 0 || last_turn >= (int64_t) ids.size()) return -1;
    for (int64_t i = 1; i < last_turn; ++i)
        if (ids[(size_t) i] == turn_token && ids[(size_t) i + 1] != ids[1]) return i >= min_tokens ? i : -1;
    return -1;
}

} // namespace strata::program
