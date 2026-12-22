#include "strata/program/message_boundary.hpp"

#include <cstdio>

int main() {
    using strata::program::message_checkpoint_boundary;
    constexpr int64_t token = 248045;
    std::vector<int64_t> ids(33100, 7);
    ids[0] = ids[12] = ids[32800] = ids[33000] = token;
    int checks = 0;
    auto check = [&](int64_t resume, int64_t turn, int64_t expected) {
        ++checks;
        return message_checkpoint_boundary(ids, resume, turn, token) == expected;
    };
    if (!check(0, 33000, 32800) || !check(22016, 33000, 32800) ||
        !check(32800, 33000, -1) || !check(33000, 33000, -1) ||
        !check(-1, 33000, -1) || !check(0, -1, -1) ||
        !check(0, 33100, -1) || !check(0, 32999, -1) ||
        !check(0, 12, -1) || !check(0, 32800, -1)) return 1;
    for (int tail : {1, 63, 64, 512, 1024, 1025, 2048}) {
        std::vector<int64_t> fixture(8192 + tail + 1, 9);
        fixture[8192] = fixture[8192 + tail] = token;
        if (message_checkpoint_boundary(fixture, 0, 8192 + tail, token) !=
            (tail <= 1024 ? 8192 : -1)) return 1;
        ++checks;
    }
    if (message_checkpoint_boundary({}, 0, 0, token) != -1 ||
        message_checkpoint_boundary(ids, 0, 33000, -1) != -1 ||
        message_checkpoint_boundary(ids, 0, 33000, token, 8192, 0) != -1 ||
        message_checkpoint_boundary(ids, 0, 33000, token, -1) != -1) return 1;
    checks += 4;
    using strata::program::root_checkpoint_boundary;
    constexpr int64_t system = 1, user = 2, assistant = 3;
    auto prompt = [&](std::vector<std::pair<int64_t, int>> turns) {   // (role, the turn's tokens)
        std::vector<int64_t> p;
        for (const auto& [role, n] : turns) {
            p.push_back(token);
            p.push_back(role);
            p.insert(p.end(), (size_t) n - 2, 9);
        }
        return p;
    };
    auto root = [&](const std::vector<int64_t>& p) {
        return root_checkpoint_boundary(p, (int64_t) p.size() - 3, token, 2048);
    };
    if (root(prompt({{system, 5000}, {user, 9}, {assistant, 3}})) != 5000 ||
        root(prompt({{system, 13}, {system, 5000}, {user, 9}, {assistant, 3}})) != 5013 ||     // Qwen4, no tools
        root(prompt({{system, 4000}, {system, 5000}, {user, 9}, {assistant, 3}})) != 9000 ||   // Qwen4, with tools
        root(prompt({{system, 13}, {system, 100}, {user, 9000}, {assistant, 3}})) != -1 ||
        root(prompt({{user, 3000}, {assistant, 9}, {user, 9}, {assistant, 3}})) != 3000 ||
        root(prompt({{user, 3000}, {assistant, 3}})) != -1 || root({}) != -1) {
        std::printf("root_checkpoint_boundary: wrong\n");
        return 1;
    }
    checks += 7;
    std::printf("message_boundary_test OK (%d checks)\n", checks);
}
