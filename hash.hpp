#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>

struct PairHash {
    size_t operator()(const std::pair<int, int>& p) const {
        uint64_t key = (static_cast<uint64_t>(p.first) << 32) | static_cast<uint32_t>(p.second);
        return std::hash<uint64_t>{}(key);
    }
};
