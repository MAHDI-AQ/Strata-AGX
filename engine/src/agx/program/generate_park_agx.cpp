// src/agx/program/generate_park_agx.cpp - `CONV_DROP` / `SLOT_DROP` stdin IPC & `!DELTA_V2` TBW pre-check.

#include "strata/agx/core_hooks.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::agx {

namespace {

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string sanitize_one_line(std::string s) {
    for (char& c : s) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    return s;
}

}  // namespace

bool serve_try_handle_drop_cmd_agx(const std::string& line, const ParkDropCallbacks& cbs) {
    if (line.rfind("CONV_DROP ", 0) == 0 || line == "CONV_DROP") {
        const std::string key = (line.size() > 10) ? trim_copy(line.substr(10)) : std::string();
        if (key.empty()) {
            std::printf("ERR CONV_DROP missing_key\n");
            std::fflush(stdout);
            return true;
        }
        std::string detail;
        if (!cbs.drop_conversation) {
            std::printf("ERR CONV_DROP unsupported\n");
            std::fflush(stdout);
            return true;
        }
        const bool ok = cbs.drop_conversation(key, detail);
        detail = sanitize_one_line(detail);
        if (ok) {
            std::printf("OK CONV_DROP %s %s\n", key.c_str(), detail.empty() ? "dropped" : detail.c_str());
        } else {
            std::printf("ERR CONV_DROP %s %s\n", key.c_str(), detail.empty() ? "failed" : detail.c_str());
        }
        std::fflush(stdout);
        return true;
    }

    if (line.rfind("SLOT_DROP ", 0) == 0 || line == "SLOT_DROP") {
        const std::string arg = (line.size() > 10) ? trim_copy(line.substr(10)) : std::string();
        if (arg.empty()) {
            std::printf("ERR SLOT_DROP missing_slot\n");
            std::fflush(stdout);
            return true;
        }
        char* endp = nullptr;
        const long slot_l = std::strtol(arg.c_str(), &endp, 10);
        if (endp == arg.c_str() || *endp != '\0' || slot_l < 0 || slot_l > 1024) {
            std::printf("ERR SLOT_DROP invalid_slot %s\n", arg.c_str());
            std::fflush(stdout);
            return true;
        }
        std::string detail;
        if (!cbs.drop_slot) {
            std::printf("ERR SLOT_DROP unsupported\n");
            std::fflush(stdout);
            return true;
        }
        const bool ok = cbs.drop_slot(static_cast<int>(slot_l), detail);
        detail = sanitize_one_line(detail);
        if (ok) {
            std::printf("OK SLOT_DROP %ld%s%s\n", slot_l, detail.empty() ? "" : " ", detail.c_str());
        } else {
            std::printf("ERR SLOT_DROP %ld %s\n", slot_l, detail.empty() ? "failed" : detail.c_str());
        }
        std::fflush(stdout);
        return true;
    }

    if (line == "NVME_FLUSH_ALL") {
        std::string detail;
        bool ok = true;
        if (cbs.flush_all) {
            ok = cbs.flush_all(detail);
        } else {
            const size_t n = conv_nvme_flush_all_agx();
            detail = "flushed=" + std::to_string(n);
        }
        detail = sanitize_one_line(detail);
        if (ok) {
            std::printf("NVME_FLUSH_ALL OK %s\n", detail.empty() ? "flushed=0" : detail.c_str());
        } else {
            std::printf("NVME_FLUSH_ALL ERR %s\n", detail.empty() ? "failed" : detail.c_str());
        }
        std::fflush(stdout);
        return true;
    }

    if (line == "NVME_CACHE_STATUS") {
        std::string detail;
        if (cbs.nvme_cache_status) {
            (void) cbs.nvme_cache_status(detail);
        } else {
            detail = conv_nvme_cache_status_agx();
        }
        detail = sanitize_one_line(detail);
        std::printf("NVME_CACHE_STATUS %s\n", detail.c_str());
        std::fflush(stdout);
        return true;
    }

    return false;
}

}  // namespace strata::agx
