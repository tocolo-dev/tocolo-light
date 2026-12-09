#ifndef LEXCOUNT_HPP
#define LEXCOUNT_HPP

#include "../include/lexcount.h"
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lexcount {

class Error : public std::runtime_error {
public:
    explicit Error(const std::string& msg) : std::runtime_error(msg) {}
};

namespace detail {

struct FreeGuard {
    char* ptr;
    ~FreeGuard() noexcept {
        if (ptr) {
            lexcount_v2_free(ptr);
        }
    }
};

inline void check_nul(std::string_view s, const char* name) {
    if (s.find('\0') != std::string_view::npos) {
        throw Error(std::string(name) + " must not contain NUL bytes");
    }
}

inline std::string take_owned(char* raw) {
    if (!raw) {
        throw Error("lexcount returned null response");
    }
    FreeGuard guard{raw};
    return std::string(raw);
}

inline void check_status(char* err) {
    if (err) {
        std::string msg = take_owned(err);
        throw Error(msg);
    }
}

inline std::string take_json_or_throw(char* raw) {
    std::string out = take_owned(raw);
    if (out.rfind("{\"error\":", 0) == 0) {
        throw Error(out);
    }
    return out;
}

struct CounterDeleter {
    void operator()(LexcountCounter* p) const noexcept { lexcount_v2_close(p); }
};

struct PoolDeleter {
    void operator()(LexcountPool* p) const noexcept { lexcount_v2_pool_close(p); }
};

struct StreamDeleter {
    void operator()(LexcountStream* p) const noexcept { lexcount_v2_stream_close(p); }
};

} // namespace detail

inline uint32_t abi_version() noexcept { return lexcount_v2_abi_version(); }

inline std::string models_json() { return detail::take_json_or_throw(lexcount_v2_models()); }

inline std::string artifacts_json() { return detail::take_json_or_throw(lexcount_v2_artifacts()); }

inline std::string model_info_json(const std::string& id) {
    detail::check_nul(id, "model");
    return detail::take_json_or_throw(lexcount_v2_model_info(id.c_str()));
}

inline std::string compare_json(const std::string& options_json) {
    detail::check_nul(options_json, "options_json");
    return detail::take_json_or_throw(lexcount_v2_compare(options_json.c_str()));
}

class StreamCounter {
public:
    explicit StreamCounter(LexcountStream* raw) noexcept : handle_(raw) {}
    StreamCounter(StreamCounter&&) noexcept = default;
    StreamCounter& operator=(StreamCounter&&) noexcept = default;
    StreamCounter(const StreamCounter&) = delete;
    StreamCounter& operator=(const StreamCounter&) = delete;

    uint64_t push(std::string_view delta) {
        uint64_t out = 0;
        const auto* ptr = delta.empty() ? nullptr : reinterpret_cast<const uint8_t*>(delta.data());
        detail::check_status(lexcount_v2_stream_push(live(), ptr, delta.size(), &out));
        return out;
    }

    uint64_t tokens() const {
        uint64_t out = 0;
        detail::check_status(lexcount_v2_stream_tokens(live(), &out));
        return out;
    }

    std::string stats_json() const {
        return detail::take_json_or_throw(lexcount_v2_stream_stats(live()));
    }

    std::string cost_json(const char* prices_json = nullptr) const {
        return detail::take_json_or_throw(lexcount_v2_stream_cost(live(), prices_json));
    }

    std::string finish_json() {
        return detail::take_json_or_throw(lexcount_v2_stream_finish(live()));
    }

    void close() noexcept { handle_.reset(); }

private:
    LexcountStream* live() const {
        if (!handle_) {
            throw Error("closed stream");
        }
        return handle_.get();
    }

    std::unique_ptr<LexcountStream, detail::StreamDeleter> handle_;
};

class Counter {
public:
    static Counter open(const std::string& model, const char* cache = nullptr, bool exact_text = false) {
        detail::check_nul(model, "model");
        LexcountCounter* raw = nullptr;
        detail::check_status(lexcount_v2_open(model.c_str(), cache, exact_text ? 1 : 0, &raw));
        return Counter(raw);
    }

    static Counter from_artifact_bytes(
        const std::string& model,
        const uint8_t* data,
        size_t len,
        bool exact_text = false
    ) {
        detail::check_nul(model, "model");
        LexcountCounter* raw = nullptr;
        detail::check_status(
            lexcount_v2_open_artifact(model.c_str(), data, len, exact_text ? 1 : 0, &raw)
        );
        return Counter(raw);
    }

    static Counter from_tokenizer_bytes(
        const std::string& name,
        const std::string& format,
        const uint8_t* data,
        size_t len,
        const char* pattern = nullptr
    ) {
        detail::check_nul(name, "name");
        detail::check_nul(format, "format");
        LexcountCounter* raw = nullptr;
        detail::check_status(lexcount_v2_open_tokenizer_bytes(
            name.c_str(), format.c_str(), pattern, data, len, &raw
        ));
        return Counter(raw);
    }

    static Counter from_tokenizer_file(
        const std::string& name,
        const std::string& format,
        const std::string& path,
        const char* pattern = nullptr
    ) {
        detail::check_nul(name, "name");
        detail::check_nul(format, "format");
        detail::check_nul(path, "path");
        LexcountCounter* raw = nullptr;
        detail::check_status(lexcount_v2_open_tokenizer_file(
            name.c_str(), format.c_str(), pattern, path.c_str(), &raw
        ));
        return Counter(raw);
    }

    explicit Counter(LexcountCounter* raw) noexcept : handle_(raw) {}
    Counter(Counter&&) noexcept = default;
    Counter& operator=(Counter&&) noexcept = default;
    Counter(const Counter&) = delete;
    Counter& operator=(const Counter&) = delete;

    std::string info_json() const {
        return detail::take_json_or_throw(lexcount_v2_counter_info(live()));
    }

    uint64_t text_tokens(std::string_view text) const {
        uint64_t out = 0;
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        detail::check_status(lexcount_v2_text_tokens(live(), ptr, text.size(), &out));
        return out;
    }

    std::string text_json(std::string_view text) const {
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        return detail::take_json_or_throw(lexcount_v2_text(live(), ptr, text.size()));
    }

    std::vector<uint64_t> text_batch(const std::vector<std::string>& texts) const {
        auto* handle = live();
        if (texts.empty()) {
            return {};
        }
        size_t total_len = 0;
        for (const auto& s : texts) {
            total_len += s.size();
        }
        std::vector<uint8_t> buf;
        buf.reserve(total_len);
        std::vector<size_t> ends;
        ends.reserve(texts.size());
        for (const auto& s : texts) {
            buf.insert(buf.end(), s.begin(), s.end());
            ends.push_back(buf.size());
        }
        std::vector<uint64_t> out(texts.size(), 0);
        const uint8_t* data_ptr = buf.empty() ? nullptr : buf.data();
        detail::check_status(
            lexcount_v2_text_batch(handle, data_ptr, buf.size(), ends.data(), ends.size(), out.data())
        );
        return out;
    }

    std::string count_json(const std::string& request_json) const {
        detail::check_nul(request_json, "request_json");
        return detail::take_json_or_throw(lexcount_v2_count(live(), request_json.c_str()));
    }

    std::string media_json(const uint8_t* data, size_t len, const std::string& options_json) const {
        detail::check_nul(options_json, "options_json");
        return detail::take_json_or_throw(
            lexcount_v2_media(live(), data, len, options_json.c_str())
        );
    }

    StreamCounter stream() const {
        LexcountStream* raw = nullptr;
        detail::check_status(lexcount_v2_stream_new(live(), &raw));
        return StreamCounter(raw);
    }

    void close() noexcept { handle_.reset(); }

private:
    LexcountCounter* live() const {
        if (!handle_) {
            throw Error("closed counter");
        }
        return handle_.get();
    }

    std::unique_ptr<LexcountCounter, detail::CounterDeleter> handle_;
};

class CounterPool {
public:
    static CounterPool open(const std::string& cache) {
        detail::check_nul(cache, "cache");
        LexcountPool* raw = nullptr;
        detail::check_status(lexcount_v2_pool_new(cache.c_str(), &raw));
        return CounterPool(raw);
    }

    explicit CounterPool(LexcountPool* raw) noexcept : handle_(raw) {}
    CounterPool(CounterPool&&) noexcept = default;
    CounterPool& operator=(CounterPool&&) noexcept = default;
    CounterPool(const CounterPool&) = delete;
    CounterPool& operator=(const CounterPool&) = delete;

    Counter open_counter(const std::string& model, bool exact_text = false) const {
        detail::check_nul(model, "model");
        LexcountCounter* raw = nullptr;
        detail::check_status(lexcount_v2_pool_open(live(), model.c_str(), exact_text ? 1 : 0, &raw));
        return Counter(raw);
    }

    std::string compare_json(const std::string& options_json) const {
        detail::check_nul(options_json, "options_json");
        return detail::take_json_or_throw(lexcount_v2_pool_compare(live(), options_json.c_str()));
    }

    void close() noexcept { handle_.reset(); }

private:
    LexcountPool* live() const {
        if (!handle_) {
            throw Error("closed pool");
        }
        return handle_.get();
    }

    std::unique_ptr<LexcountPool, detail::PoolDeleter> handle_;
};

} // namespace lexcount

#endif
