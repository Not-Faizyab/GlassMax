#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace glassmax {

struct SoftClause {
    uint64_t weight;
    std::vector<int> lits;
};

struct WCNF {
    int orig_vars = 0;
    uint64_t base_cost = 0;
    bool unsat_hard = false;

    std::vector<int> hard_lits;
    std::vector<uint32_t> hard_offsets{0};
    std::vector<SoftClause> soft_clauses;

    size_t num_hard() const { return hard_offsets.size() - 1; }

    void add_hard(const std::vector<int>& cl) {
        hard_lits.insert(hard_lits.end(), cl.begin(), cl.end());
        hard_offsets.push_back(static_cast<uint32_t>(hard_lits.size()));
    }

    bool verify_and_eval(const std::vector<int8_t>& model, uint64_t& out_cost) const {
        if (unsat_hard) return false;
        auto lit_true = [&](int lit) -> bool {
            int v = std::abs(lit);
            int8_t val = (v < static_cast<int>(model.size())) ? model[v] : 0;
            return (lit > 0) ? (val == 1) : (val == 0);
        };
        size_t nh = num_hard();
        for (size_t i = 0; i < nh; ++i) {
            bool sat = false;
            for (uint32_t idx = hard_offsets[i]; idx < hard_offsets[i + 1]; ++idx) {
                if (lit_true(hard_lits[idx])) { sat = true; break; }
            }
            if (!sat) return false;
        }
        uint64_t cost = base_cost;
        for (const auto& sc : soft_clauses) {
            bool sat = false;
            for (int l : sc.lits) {
                if (lit_true(l)) { sat = true; break; }
            }
            if (!sat) cost += sc.weight;
        }
        out_cost = cost;
        return true;
    }
};

inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline WCNF parse_wcnf(const std::string& path, bool (*stop_fn)() = nullptr) {
    FILE* fp = nullptr;
    bool is_pipe = false;

    if (ends_with(path, ".gz")) {
        std::string cmd = "gzip -dc \"" + path + "\"";
        fp = popen(cmd.c_str(), "r");
        is_pipe = true;
    } else if (ends_with(path, ".xz")) {
        std::string cmd = "xz -dc \"" + path + "\"";
        fp = popen(cmd.c_str(), "r");
        is_pipe = true;
    } else if (ends_with(path, ".bz2")) {
        std::string cmd = "bzip2 -dc \"" + path + "\"";
        fp = popen(cmd.c_str(), "r");
        is_pipe = true;
    } else {
        fp = std::fopen(path.c_str(), "rb");
    }

    if (!fp) {
        throw std::runtime_error("Failed to open WCNF file: " + path + " (" + std::strerror(errno) + ")");
    }

    WCNF wcnf;
    bool legacy_mode = false;
    uint64_t top_weight = 0;

    char* line_buf = nullptr;
    size_t cap = 0;
    ssize_t len = 0;
    std::vector<int> lits;
    size_t line_cnt = 0;

    while ((len = getline(&line_buf, &cap, fp)) != -1) {
        if (stop_fn && (++line_cnt & 16383U) == 0 && stop_fn()) break;
        const char* p = line_buf;
        while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (*p == '\0' || *p == 'c') continue;

        if (*p == 'p') {
            legacy_mode = true;
            char fmt[16] = {};
            int nvars = 0, nclauses = 0;
            unsigned long long top = 0;
            int matched = std::sscanf(p, "p %15s %d %d %llu", fmt, &nvars, &nclauses, &top);
            if (matched >= 2) wcnf.orig_vars = std::max(wcnf.orig_vars, nvars);
            if (matched == 4) top_weight = static_cast<uint64_t>(top);
            continue;
        }

        bool is_hard = false;
        uint64_t weight = 0;

        if (*p == 'h' && (std::isspace(static_cast<unsigned char>(p[1])) || p[1] == '\0')) {
            is_hard = true;
            ++p;
        } else {
            char* endptr = nullptr;
            unsigned long long w = std::strtoull(p, &endptr, 10);
            if (endptr == p) continue;
            p = endptr;
            if (legacy_mode && top_weight > 0 && static_cast<uint64_t>(w) >= top_weight) {
                is_hard = true;
            } else {
                weight = static_cast<uint64_t>(w);
            }
        }

        lits.clear();
        while (*p) {
            while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
            if (*p == '\0') break;
            char* endptr = nullptr;
            long val = std::strtol(p, &endptr, 10);
            if (endptr == p) break;
            p = endptr;
            if (val == 0) break;
            int lit = static_cast<int>(val);
            int var = std::abs(lit);
            if (var > wcnf.orig_vars) wcnf.orig_vars = var;
            lits.push_back(lit);
        }

        std::sort(lits.begin(), lits.end());
        lits.erase(std::unique(lits.begin(), lits.end()), lits.end());
        bool tautology = false;
        for (size_t i = 0; i < lits.size(); ++i) {
            if (std::binary_search(lits.begin(), lits.end(), -lits[i])) {
                tautology = true;
                break;
            }
        }
        if (tautology) continue;

        if (is_hard) {
            if (lits.empty()) {
                wcnf.unsat_hard = true;
            } else {
                wcnf.add_hard(lits);
            }
        } else {
            if (weight == 0) continue;
            if (lits.empty()) {
                wcnf.base_cost += weight;
            } else {
                wcnf.soft_clauses.push_back({weight, lits});
            }
        }
    }

    std::free(line_buf);
    if (is_pipe) pclose(fp);
    else std::fclose(fp);

    return wcnf;
}

}  // namespace glassmax
