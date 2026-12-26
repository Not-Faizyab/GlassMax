#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace glassmax {

struct ParseStoppedException : public std::runtime_error {
    ParseStoppedException() : std::runtime_error("Interrupted while parsing WCNF") {}
};

inline std::string u128_to_str(__uint128_t x) {
    if (x == 0) return "0";
    char buf[48];
    int pos = 48;
    while (x > 0) {
        buf[--pos] = static_cast<char>('0' + static_cast<int>(x % 10));
        x /= 10;
    }
    return std::string(buf + pos, 48 - pos);
}

inline __uint128_t u128_gcd(__uint128_t a, __uint128_t b) {
    while (b != 0) {
        __uint128_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline size_t current_rss_mb() {
    FILE* fp = std::fopen("/proc/self/statm", "rb");
    if (!fp) return 0;
    unsigned long size_pages = 0, res_pages = 0;
    int rc = std::fscanf(fp, "%lu %lu", &size_pages, &res_pages);
    std::fclose(fp);
    if (rc != 2) return 0;
    long page_sz = ::sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) page_sz = 4096;
    return static_cast<size_t>((static_cast<uint64_t>(res_pages) * static_cast<uint64_t>(page_sz)) >> 20);
}

inline size_t address_space_mb() {
    FILE* fp = std::fopen("/proc/self/statm", "rb");
    if (!fp) return 0;
    unsigned long pages = 0;
    const int rc = std::fscanf(fp, "%lu", &pages);
    std::fclose(fp);
    const long page = ::sysconf(_SC_PAGESIZE);
    return rc == 1 ? static_cast<size_t>((static_cast<uint64_t>(pages) * static_cast<uint64_t>(page > 0 ? page : 4096)) >> 20) : 0;
}

inline bool read_cgroup_mem_mb(size_t& cg_limit_mb, size_t& cg_cur_mb) {
    cg_limit_mb = 0;
    cg_cur_mb = 0;
    char cg_rel[512] = "";
    if (FILE* fcg = std::fopen("/proc/self/cgroup", "rb")) {
        char line[600];
        while (std::fgets(line, sizeof(line), fcg)) {
            if (std::strncmp(line, "0::", 3) == 0) {
                size_t len = std::strlen(line + 3);
                while (len > 0 && (line[3 + len - 1] == '\n' || line[3 + len - 1] == '\r')) --len;
                size_t start = (len > 0 && line[3] == '/') ? 1 : 0;
                if (len > start && len - start < sizeof(cg_rel)) {
                    std::memcpy(cg_rel, line + 3 + start, len - start);
                    cg_rel[len - start] = '\0';
                }
                break;
            }
        }
        std::fclose(fcg);
    }

    auto read_u64_file = [](const char* path, uint64_t& out) -> bool {
        FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;
        char buf[64];
        bool ok = false;
        if (std::fgets(buf, sizeof(buf), fp)) {
            char* endp = nullptr;
            unsigned long long v = std::strtoull(buf, &endp, 10);
            if (endp != buf) {
                out = static_cast<uint64_t>(v);
                ok = true;
            }
        }
        std::fclose(fp);
        return ok;
    };

    char dir[640];
    if (cg_rel[0] != '\0') {
        std::snprintf(dir, sizeof(dir), "/sys/fs/cgroup/%s", cg_rel);
    } else {
        std::snprintf(dir, sizeof(dir), "/sys/fs/cgroup");
    }
    bool found = false;
    while (true) {
        char pmax[700], pcur[700];
        std::snprintf(pmax, sizeof(pmax), "%s/memory.max", dir);
        std::snprintf(pcur, sizeof(pcur), "%s/memory.current", dir);
        uint64_t lim_b = 0;
        if (read_u64_file(pmax, lim_b) && lim_b > 0) {
            size_t mb = static_cast<size_t>(lim_b >> 20);
            if (cg_limit_mb == 0 || mb < cg_limit_mb) cg_limit_mb = mb;
            found = true;
        }
        if (cg_cur_mb == 0) {
            uint64_t cur_b = 0;
            if (read_u64_file(pcur, cur_b)) {
                cg_cur_mb = static_cast<size_t>(cur_b >> 20);
                found = true;
            }
        }
        if (std::strcmp(dir, "/sys/fs/cgroup") == 0 || std::strcmp(dir, "/") == 0) break;
        char* slash = std::strrchr(dir, '/');
        if (!slash || slash == dir) break;
        *slash = '\0';
    }
    return found;
}

inline void system_ram_mb(size_t& total_mb, size_t& avail_mb, size_t rss = current_rss_mb()) {
    total_mb = 0;
    avail_mb = 0;
    FILE* fp = std::fopen("/proc/meminfo", "rb");
    if (fp) {
        char buf[256];
        while (std::fgets(buf, sizeof(buf), fp)) {
            unsigned long kb = 0;
            if (std::sscanf(buf, "MemTotal: %lu kB", &kb) == 1) {
                total_mb = static_cast<size_t>(kb >> 10);
            } else if (std::sscanf(buf, "MemAvailable: %lu kB", &kb) == 1) {
                avail_mb = static_cast<size_t>(kb >> 10);
            }
            if (total_mb > 0 && avail_mb > 0) break;
        }
        std::fclose(fp);
    }

    size_t cg_lim_mb = 0, cg_cur_mb = 0;
    if (read_cgroup_mem_mb(cg_lim_mb, cg_cur_mb) && cg_lim_mb > 0) {
        if (total_mb == 0 || cg_lim_mb < total_mb) total_mb = cg_lim_mb;
        size_t cg_avail = (cg_lim_mb > cg_cur_mb) ? (cg_lim_mb - cg_cur_mb) : 0;
        size_t proc_avail = (cg_lim_mb > rss) ? (cg_lim_mb - rss) : 0;
        size_t tight_cg_avail = std::min(cg_avail, proc_avail);
        if (avail_mb == 0 || tight_cg_avail < avail_mb) avail_mb = tight_cg_avail;
    }

    // A limit on the address space ends the next allocation, whatever the machine has left.
    struct rlimit space{};
    if (::getrlimit(RLIMIT_AS, &space) == 0 && space.rlim_cur != RLIM_INFINITY) {
        const size_t limit_mb = static_cast<size_t>(space.rlim_cur >> 20), used_mb = address_space_mb();
        const size_t left_mb = limit_mb > used_mb ? limit_mb - used_mb : 0;
        if (total_mb == 0 || limit_mb < total_mb) total_mb = limit_mb;
        if (avail_mb == 0 || left_mb < avail_mb) avail_mb = left_mb;
    }

    if (const char* env_lim = std::getenv("GLASSMAX_TEST_MEM_LIMIT_MB")) {
        char* endp = nullptr;
        unsigned long test_mb = std::strtoul(env_lim, &endp, 10);
        if (endp != env_lim && test_mb > 0) {
            size_t tmb = static_cast<size_t>(test_mb);
            if (total_mb == 0 || tmb < total_mb) total_mb = tmb;
            size_t test_avail = (tmb > rss) ? (tmb - rss) : 0;
            if (avail_mb == 0 || test_avail < avail_mb) avail_mb = test_avail;
        }
    }
}

inline bool rss_budget_ok(size_t est_extra_mb, size_t min_headroom_mb = 1024) {
    const size_t rss = current_rss_mb();
    size_t total_mb = 0, avail_mb = 0;
    system_ram_mb(total_mb, avail_mb, rss);
    if (total_mb > 0) {
        const size_t pct_cap = (total_mb * 38ULL) / 100ULL;
        const size_t flex_floor = std::min<size_t>(2048ULL, total_mb / 2ULL);
        const size_t max_safe = (total_mb > 512ULL) ? (total_mb - 256ULL) : ((total_mb * 85ULL) / 100ULL);
        const size_t proc_cap = std::min<size_t>(max_safe, std::max<size_t>(flex_floor, pct_cap));
        if (rss > proc_cap || est_extra_mb > proc_cap - rss) return false;
    }
    const size_t eff_headroom = (total_mb > 0 && total_mb < 6144ULL)
                                    ? std::min<size_t>(min_headroom_mb, std::max<size_t>(32ULL, total_mb / 6ULL))
                                    : min_headroom_mb;
    if ((avail_mb > 0 || total_mb > 0) &&
        (avail_mb < eff_headroom || est_extra_mb > avail_mb - eff_headroom)) return false;
    return true;
}

struct WCNF {
    static constexpr __uint128_t MAX_TOTAL_COST = (static_cast<__uint128_t>(1) << 126);

    int orig_vars = 0;
    __uint128_t base_cost = 0;
    __uint128_t total_soft_bound = 0;
    bool unsat_hard = false;

    std::vector<int32_t> hard_lits;
    std::vector<uint64_t> hard_offsets{0};

    std::vector<int32_t> soft_lits;
    std::vector<uint64_t> soft_offsets{0};
    std::vector<uint64_t> soft_weights;

    size_t num_hard() const { return hard_offsets.size() - 1; }
    size_t num_soft() const { return soft_weights.size(); }

    void add_hard(const std::vector<int>& cl) {
        hard_lits.insert(hard_lits.end(), cl.begin(), cl.end());
        hard_offsets.push_back(static_cast<uint64_t>(hard_lits.size()));
    }

    void add_soft(uint64_t weight, const std::vector<int>& cl) {
        if (total_soft_bound > MAX_TOTAL_COST || weight > MAX_TOTAL_COST - total_soft_bound) {
            throw std::runtime_error("Total WCNF weight exceeds representable 126-bit range");
        }
        soft_lits.insert(soft_lits.end(), cl.begin(), cl.end());
        soft_offsets.push_back(static_cast<uint64_t>(soft_lits.size()));
        soft_weights.push_back(weight);
        total_soft_bound += static_cast<__uint128_t>(weight);
    }

    static bool lit_true(const std::vector<int8_t>& model, int32_t lit) {
        const size_t v = static_cast<size_t>(std::abs(lit));
        const int8_t val = (v < model.size()) ? model[v] : 0;
        return (lit > 0) ? (val == 1) : (val == 0);
    }

    // Objective value alone. Says nothing about the hard clauses.
    bool eval_cost(const std::vector<int8_t>& model, __uint128_t& out_cost) const {
        __uint128_t cost = base_cost;
        const size_t ns = num_soft();
        for (size_t i = 0; i < ns; ++i) {
            bool sat = false;
            const uint64_t beg = soft_offsets[i], end = soft_offsets[i + 1];
            for (uint64_t idx = beg; idx < end; ++idx) {
                if (lit_true(model, soft_lits[idx])) { sat = true; break; }
            }
            if (!sat) {
                __uint128_t w = static_cast<__uint128_t>(soft_weights[i]);
                if (cost > MAX_TOTAL_COST - w) return false;
                cost += w;
            }
        }
        out_cost = cost;
        return true;
    }

    bool verify_and_eval(const std::vector<int8_t>& model, __uint128_t& out_cost) const {
        if (unsat_hard) return false;
        const size_t nh = num_hard();
        for (size_t i = 0; i < nh; ++i) {
            bool sat = false;
            const uint64_t beg = hard_offsets[i], end = hard_offsets[i + 1];
            for (uint64_t idx = beg; idx < end; ++idx) {
                if (lit_true(model, hard_lits[idx])) { sat = true; break; }
            }
            if (!sat) return false;
        }
        return eval_cost(model, out_cost);
    }

    bool verify_and_eval(const std::vector<int8_t>& model, uint64_t& out_cost) const {
        __uint128_t c128 = 0;
        if (!verify_and_eval(model, c128)) return false;
        if (c128 > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) return false;
        out_cost = static_cast<uint64_t>(c128);
        return true;
    }
};

inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline WCNF parse_wcnf(const std::string& path, bool (*stop_fn)() = nullptr) {
    FILE* fp = nullptr;
    pid_t child_pid = -1;

    auto cleanup_stream = [&](bool force_kill_child) {
        if (fp) {
            std::fclose(fp);
            fp = nullptr;
        }
        if (child_pid > 0) {
            if (force_kill_child) {
                ::kill(child_pid, SIGTERM);
            }
            int st = 0;
            while (::waitpid(child_pid, &st, 0) < 0) {
                if (errno != EINTR) break;
            }
            child_pid = -1;
        }
    };

    const char* decomp = nullptr;
    if (ends_with(path, ".gz")) decomp = "gzip";
    else if (ends_with(path, ".xz")) decomp = "xz";
    else if (ends_with(path, ".bz2")) decomp = "bzip2";

    if (decomp != nullptr) {
        int pfd[2];
        if (::pipe(pfd) != 0) {
            throw std::runtime_error("Failed to create pipe for WCNF file: " + path + " (" + std::strerror(errno) + ")");
        }
        child_pid = ::fork();
        if (child_pid < 0) {
            int err = errno;
            ::close(pfd[0]);
            ::close(pfd[1]);
            throw std::runtime_error("Failed to fork decompressor for WCNF file: " + path + " (" + std::strerror(err) + ")");
        }
        if (child_pid == 0) {
            ::close(pfd[0]);
            if (::dup2(pfd[1], STDOUT_FILENO) < 0) _exit(127);
            ::close(pfd[1]);
            const char* argv[] = {decomp, "-dc", "--", path.c_str(), nullptr};
            ::execvp(decomp, const_cast<char* const*>(argv));
            _exit(127);
        }
        ::close(pfd[1]);
        fp = ::fdopen(pfd[0], "rb");
        if (!fp) {
            int err = errno;
            ::close(pfd[0]);
            cleanup_stream(true);
            throw std::runtime_error("Failed to fdopen decompressor pipe for: " + path + " (" + std::strerror(err) + ")");
        }
    } else {
        fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            throw std::runtime_error("Failed to open WCNF file: " + path + " (" + std::strerror(errno) + ")");
        }
    }

    auto parse_u128_strict = [](const char*& p, __uint128_t& out) -> bool {
        while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (*p < '0' || *p > '9') return false;
        __uint128_t acc = 0;
        while (*p >= '0' && *p <= '9') {
            uint64_t d = static_cast<uint64_t>(*p - '0');
            if (acc > (WCNF::MAX_TOTAL_COST - d) / 10U) return false;
            acc = acc * 10U + d;
            ++p;
        }
        if (*p != '\0' && !std::isspace(static_cast<unsigned char>(*p))) return false;
        out = acc;
        return true;
    };

    auto parse_i32_strict = [](const char*& p, int& out) -> bool {
        while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
        bool neg = false;
        if (*p == '-') {
            neg = true;
            ++p;
        }
        if (*p < '0' || *p > '9') return false;
        uint64_t mag = 0;
        const uint64_t max_mag = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
        while (*p >= '0' && *p <= '9') {
            uint64_t d = static_cast<uint64_t>(*p - '0');
            if (mag > (max_mag - d) / 10ULL) return false;
            mag = mag * 10ULL + d;
            ++p;
        }
        if (*p != '\0' && !std::isspace(static_cast<unsigned char>(*p))) return false;
        if (neg && mag == 0) return false;
        out = neg ? -static_cast<int>(mag) : static_cast<int>(mag);
        return true;
    };

    WCNF wcnf;
    bool legacy_mode = false;
    bool saw_header = false;
    bool saw_clause = false;
    int declared_vars = 0;
    uint64_t declared_clauses = 0;
    bool has_top = false;
    __uint128_t top_weight = 0;
    uint64_t parsed_clauses = 0;

    char* line_buf = nullptr;
    size_t cap = 0;
    ssize_t len = 0;
    std::vector<int> lits;
    size_t line_cnt = 0;

    auto abort_with = [&](const std::string& msg) -> void {
        std::free(line_buf);
        line_buf = nullptr;
        cleanup_stream(true);
        throw std::runtime_error(msg);
    };

    while ((len = ::getline(&line_buf, &cap, fp)) != -1) {
        if (stop_fn && (++line_cnt & 16383U) == 0 && stop_fn()) {
            std::free(line_buf);
            cleanup_stream(true);
            throw ParseStoppedException();
        }
        for (ssize_t i = 0; i < len; ++i) {
            if (line_buf[i] == '\0') abort_with("Embedded NUL byte in WCNF input");
        }
        const char* p = line_buf;
        while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (*p == '\0' || *p == 'c') continue;

        if (*p == 'p') {
            if (saw_header || saw_clause) abort_with("Unexpected WCNF header line after prior header/clauses");
            ++p;
            if (!std::isspace(static_cast<unsigned char>(*p))) abort_with("Malformed WCNF header line");
            while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
            const char* fbeg = p;
            while (*p && !std::isspace(static_cast<unsigned char>(*p))) ++p;
            std::string fmt(fbeg, p);
            if (fmt != "wcnf") abort_with("Unsupported WCNF header format: " + fmt);
            __uint128_t nv = 0, nc = 0;
            if (!parse_u128_strict(p, nv) || nv > static_cast<__uint128_t>(std::numeric_limits<int32_t>::max())) {
                abort_with("Invalid variable count in WCNF header");
            }
            if (!parse_u128_strict(p, nc) || nc > static_cast<__uint128_t>(1ULL << 50)) {
                abort_with("Invalid clause count in WCNF header");
            }
            while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
            if (*p != '\0') {
                __uint128_t tw = 0;
                if (!parse_u128_strict(p, tw) || tw == 0) {
                    abort_with("Invalid top weight in WCNF header");
                }
                has_top = true;
                top_weight = tw;
                while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
                if (*p != '\0') abort_with("Trailing tokens in WCNF header");
            }
            saw_header = true;
            legacy_mode = true;
            declared_vars = static_cast<int>(nv);
            declared_clauses = static_cast<uint64_t>(nc);
            wcnf.orig_vars = std::max(wcnf.orig_vars, declared_vars);
            continue;
        }

        saw_clause = true;
        bool is_hard = false;
        __uint128_t weight128 = 0;

        if (*p == 'h') {
            if (legacy_mode) abort_with("Unexpected 'h' clause in legacy 'p wcnf' file");
            if (p[1] != '\0' && !std::isspace(static_cast<unsigned char>(p[1]))) {
                abort_with("Malformed hard clause prefix");
            }
            is_hard = true;
            ++p;
        } else {
            if (!parse_u128_strict(p, weight128)) {
                abort_with("Malformed clause weight token");
            }
            if (legacy_mode && has_top && weight128 >= top_weight) {
                is_hard = true;
            }
        }

        lits.clear();
        bool saw_zero = false;
        while (true) {
            while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
            if (*p == '\0') break;
            int val = 0;
            if (!parse_i32_strict(p, val)) {
                abort_with("Malformed literal token in WCNF clause");
            }
            if (val == 0) {
                saw_zero = true;
                break;
            }
            int var = std::abs(val);
            if (legacy_mode && var > declared_vars) {
                abort_with("Literal variable exceeds declared WCNF header nvars");
            }
            if (var > wcnf.orig_vars) wcnf.orig_vars = var;
            lits.push_back(val);
        }
        if (!saw_zero) abort_with("Clause missing terminating 0");
        while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (*p != '\0') abort_with("Trailing tokens after clause terminator 0");
        ++parsed_clauses;

        if (lits.size() > 1) {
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
        }

        if (is_hard) {
            if (lits.empty()) {
                wcnf.unsat_hard = true;
            } else {
                wcnf.add_hard(lits);
            }
        } else {
            if (weight128 == 0) continue;
            if (lits.empty()) {
                if (wcnf.total_soft_bound > WCNF::MAX_TOTAL_COST ||
                    weight128 > WCNF::MAX_TOTAL_COST - wcnf.total_soft_bound) {
                    abort_with("Base cost exceeds representable 126-bit range");
                }
                wcnf.base_cost += weight128;
                wcnf.total_soft_bound += weight128;
            } else {
                if (weight128 > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) {
                    abort_with("Individual non-empty soft clause weight exceeds 64-bit limit");
                }
                if (wcnf.total_soft_bound > WCNF::MAX_TOTAL_COST ||
                    weight128 > WCNF::MAX_TOTAL_COST - wcnf.total_soft_bound) {
                    abort_with("Total soft clause weight exceeds representable 126-bit range");
                }
                wcnf.add_soft(static_cast<uint64_t>(weight128), lits);
            }
        }
    }

    const bool io_err = (std::ferror(fp) != 0);
    std::free(line_buf);
    line_buf = nullptr;

    std::fclose(fp);
    fp = nullptr;
    if (child_pid > 0) {
        int st = 0;
        while (::waitpid(child_pid, &st, 0) < 0) {
            if (errno != EINTR) break;
        }
        child_pid = -1;
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
            throw std::runtime_error("Decompressor failed on WCNF file: " + path);
        }
    }
    if (io_err) {
        throw std::runtime_error("I/O error while reading WCNF file: " + path);
    }
    if (stop_fn && stop_fn()) {
        throw ParseStoppedException();
    }
    if (legacy_mode && parsed_clauses != declared_clauses) {
        throw std::runtime_error("WCNF clause count mismatch with p wcnf header");
    }

    auto shrink_excess = [](auto& vec) {
        if (vec.capacity() > vec.size() + (vec.size() >> 3) + 1024ULL) {
            vec.shrink_to_fit();
        }
    };
    shrink_excess(wcnf.hard_lits);
    shrink_excess(wcnf.hard_offsets);
    shrink_excess(wcnf.soft_lits);
    shrink_excess(wcnf.soft_offsets);
    shrink_excess(wcnf.soft_weights);

    return wcnf;
}

}  // namespace glassmax
