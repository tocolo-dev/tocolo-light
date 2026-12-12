#ifndef TOCOLO_HPP
#define TOCOLO_HPP

#if defined(__has_include)
#if __has_include("tocolo.h")
#include "tocolo.h"
#elif __has_include(<tocolo/tocolo.h>)
#include <tocolo/tocolo.h>
#else
#include "../include/tocolo.h"
#endif
#else
#include "../include/tocolo.h"
#endif
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

// Let compilers diagnose views borrowed from temporary strings.
#if defined(__has_cpp_attribute)
#if __has_cpp_attribute(clang::lifetimebound)
#define TOCOLO_LIFETIME_BOUND [[clang::lifetimebound]]
#elif __has_cpp_attribute(msvc::lifetimebound)
#define TOCOLO_LIFETIME_BOUND [[msvc::lifetimebound]]
#endif
#endif
#ifndef TOCOLO_LIFETIME_BOUND
#define TOCOLO_LIFETIME_BOUND
#endif

namespace tocolo {

class Error : public std::runtime_error {
public:
    explicit Error(const std::string& msg) : std::runtime_error(msg) {}
};

namespace detail {

struct FreeGuard {
    char* ptr;
    ~FreeGuard() noexcept {
        if (ptr) {
            tocolo_v2_free(ptr);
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
        throw Error("tocolo returned null response");
    }
    FreeGuard guard{raw};
    return std::string(raw);
}

inline void ensure_abi() {
    uint32_t ver = tocolo_v2_abi_version();
    if (ver != 2) {
        throw Error("incompatible Tocolo native library ABI version " + std::to_string(ver) + " (expected 2)");
    }
}

inline bool parse_hex4(std::string_view s, size_t pos, uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (size_t j = 0; j < 4; ++j) {
        char c = s[pos + j];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

inline void append_utf8(std::string& dst, uint32_t cp) {
    if (cp <= 0x7F) {
        dst.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        dst.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        dst.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        dst.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        dst.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

inline std::string extract_error_message(const std::string& raw) {
    constexpr std::string_view prefix = "{\"error\":\"";
    if (raw.size() < prefix.size() + 2 || raw.compare(0, prefix.size(), prefix) != 0) {
        return raw;
    }
    std::string decoded;
    decoded.reserve(raw.size() - prefix.size());
    for (size_t i = prefix.size(); i < raw.size(); ++i) {
        char ch = raw[i];
        if (ch == '\\' && i + 1 < raw.size()) {
            char esc = raw[++i];
            switch (esc) {
                case '"': decoded.push_back('"'); break;
                case '\\': decoded.push_back('\\'); break;
                case '/': decoded.push_back('/'); break;
                case 'b': decoded.push_back('\b'); break;
                case 'f': decoded.push_back('\f'); break;
                case 'n': decoded.push_back('\n'); break;
                case 'r': decoded.push_back('\r'); break;
                case 't': decoded.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(raw, i + 1, cp)) return raw;
                    i += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        uint32_t low = 0;
                        if (i + 2 < raw.size() && raw[i + 1] == '\\' && raw[i + 2] == 'u'
                            && parse_hex4(raw, i + 3, low) && low >= 0xDC00 && low <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            i += 6;
                        } else {
                            cp = 0xFFFD;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFD;
                    }
                    append_utf8(decoded, cp);
                    break;
                }
                default: decoded.push_back(esc); break;
            }
        } else if (ch == '"') {
            return decoded;
        } else {
            decoded.push_back(ch);
        }
    }
    return raw;
}

inline void check_status(char* err) {
    if (err) {
        std::string msg = take_owned(err);
        throw Error(extract_error_message(msg));
    }
}

inline std::string take_json_or_throw(char* raw) {
    std::string out = take_owned(raw);
    if (out.rfind("{\"error\":", 0) == 0) {
        throw Error(extract_error_message(out));
    }
    return out;
}

struct U64ArrayGuard {
    uint64_t* ptr;
    ~U64ArrayGuard() noexcept {
        if (ptr) {
            tocolo_v2_free_u64_array(ptr);
        }
    }
};

struct CounterDeleter {
    void operator()(TocoloCounter* p) const noexcept { tocolo_v2_close(p); }
};

struct PoolDeleter {
    void operator()(TocoloPool* p) const noexcept { tocolo_v2_pool_close(p); }
};

struct StreamDeleter {
    void operator()(TocoloStream* p) const noexcept { tocolo_v2_stream_close(p); }
};

} // namespace detail

inline uint32_t abi_version() noexcept { return tocolo_v2_abi_version(); }

inline std::string models_json() {
    detail::ensure_abi();
    return detail::take_json_or_throw(tocolo_v2_models());
}

inline std::string artifacts_json() {
    detail::ensure_abi();
    return detail::take_json_or_throw(tocolo_v2_artifacts());
}

inline std::string model_info_json(const std::string& id) {
    detail::ensure_abi();
    detail::check_nul(id, "model");
    return detail::take_json_or_throw(tocolo_v2_model_info(id.c_str()));
}

struct TokenSpan {
    uint64_t start;
    uint64_t end;
};

struct ChunkMeta {
    uint64_t start_byte;
    uint64_t end_byte;
    uint64_t tokens;
};

struct StreamCounters {
    uint64_t total_bytes;
    uint64_t chunk_count;
};

enum class SpecialTokens : uint8_t {
    Default = 0,
    OrdinaryOnly = 1,
    AllowAll = 2,
};

enum class ChunkBoundary : uint8_t {
    Token = 0,
    Line = 1,
    Paragraph = 2,
    Sentence = 3,
};

inline std::string compare_json(const std::string& options_json) {
    detail::ensure_abi();
    detail::check_nul(options_json, "options_json");
    return detail::take_json_or_throw(tocolo_v2_compare(options_json.c_str()));
}

inline std::string compare_text_json(std::string_view text, const std::string& options_json) {
    detail::ensure_abi();
    detail::check_nul(options_json, "options_json");
    const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
    return detail::take_json_or_throw(
        tocolo_v2_compare_text(ptr, text.size(), options_json.c_str())
    );
}

class StreamCounter {
public:
    explicit StreamCounter(TocoloStream* raw) noexcept : handle_(raw) {}
    StreamCounter(StreamCounter&&) noexcept = default;
    StreamCounter& operator=(StreamCounter&&) noexcept = default;
    StreamCounter(const StreamCounter&) = delete;
    StreamCounter& operator=(const StreamCounter&) = delete;

    uint64_t push(std::string_view delta) {
        uint64_t out = 0;
        const auto* ptr = delta.empty() ? nullptr : reinterpret_cast<const uint8_t*>(delta.data());
        detail::check_status(tocolo_v2_stream_push(live(), ptr, delta.size(), &out));
        return out;
    }

    uint64_t push_bytes(const uint8_t* data, size_t len) {
        uint64_t out = 0;
        const auto* ptr = len == 0 ? nullptr : data;
        detail::check_status(tocolo_v2_stream_push_bytes(live(), ptr, len, &out));
        return out;
    }

    void feed(std::string_view delta) {
        const auto* ptr = delta.empty() ? nullptr : reinterpret_cast<const uint8_t*>(delta.data());
        detail::check_status(tocolo_v2_stream_feed(live(), ptr, delta.size()));
    }

    void feed_bytes(const uint8_t* data, size_t len) {
        const auto* ptr = len == 0 ? nullptr : data;
        detail::check_status(tocolo_v2_stream_feed_bytes(live(), ptr, len));
    }

    void reset() {
        detail::check_status(tocolo_v2_stream_reset(live()));
    }

    uint64_t tokens() const {
        uint64_t out = 0;
        detail::check_status(tocolo_v2_stream_tokens(live(), &out));
        return out;
    }

    StreamCounters counters() const {
        StreamCounters out{0, 0};
        detail::check_status(
            tocolo_v2_stream_counters(live(), &out.total_bytes, &out.chunk_count)
        );
        return out;
    }

    std::string stats_json() const {
        return detail::take_json_or_throw(tocolo_v2_stream_stats(live()));
    }

    std::string cost_json(const char* prices_json = nullptr) const {
        return detail::take_json_or_throw(tocolo_v2_stream_cost(live(), prices_json));
    }

    std::string cost_with_input_json(uint64_t input_tokens, const char* prices_json = nullptr) const {
        return detail::take_json_or_throw(
            tocolo_v2_stream_cost_with_input(live(), input_tokens, prices_json)
        );
    }

    std::string finish_json() {
        return detail::take_json_or_throw(tocolo_v2_stream_finish(live()));
    }

    bool is_open() const noexcept { return static_cast<bool>(handle_); }

    void close() noexcept { handle_.reset(); }

private:
    TocoloStream* live() const {
        if (!handle_) {
            throw Error("closed stream");
        }
        return handle_.get();
    }

    std::unique_ptr<TocoloStream, detail::StreamDeleter> handle_;
};

class Counter {
public:
    static Counter open(const std::string& model, const char* cache = nullptr, bool exact_text = false) {
        detail::ensure_abi();
        detail::check_nul(model, "model");
        TocoloCounter* raw = nullptr;
        detail::check_status(tocolo_v2_open(model.c_str(), cache, exact_text ? 1 : 0, &raw));
        if (!raw) throw Error("tocolo returned null counter");
        return Counter(raw);
    }

    static Counter from_artifact_bytes(
        const std::string& model,
        const uint8_t* data,
        size_t len,
        bool exact_text = false
    ) {
        detail::ensure_abi();
        detail::check_nul(model, "model");
        TocoloCounter* raw = nullptr;
        const uint8_t* ptr = len == 0 ? nullptr : data;
        detail::check_status(
            tocolo_v2_open_artifact(model.c_str(), ptr, len, exact_text ? 1 : 0, &raw)
        );
        if (!raw) throw Error("tocolo returned null counter");
        return Counter(raw);
    }

    static Counter from_tokenizer_bytes(
        const std::string& name,
        const std::string& format,
        const uint8_t* data,
        size_t len,
        const char* pattern = nullptr
    ) {
        detail::ensure_abi();
        detail::check_nul(name, "name");
        detail::check_nul(format, "format");
        TocoloCounter* raw = nullptr;
        const uint8_t* ptr = len == 0 ? nullptr : data;
        detail::check_status(tocolo_v2_open_tokenizer_bytes(
            name.c_str(), format.c_str(), pattern, ptr, len, &raw
        ));
        if (!raw) throw Error("tocolo returned null counter");
        return Counter(raw);
    }

    static Counter from_tokenizer_file(
        const std::string& name,
        const std::string& format,
        const std::string& path,
        const char* pattern = nullptr
    ) {
        detail::ensure_abi();
        detail::check_nul(name, "name");
        detail::check_nul(format, "format");
        detail::check_nul(path, "path");
        TocoloCounter* raw = nullptr;
        detail::check_status(tocolo_v2_open_tokenizer_file(
            name.c_str(), format.c_str(), pattern, path.c_str(), &raw
        ));
        if (!raw) throw Error("tocolo returned null counter");
        return Counter(raw);
    }

    explicit Counter(TocoloCounter* raw) noexcept : handle_(raw) {}
    Counter(Counter&&) noexcept = default;
    Counter& operator=(Counter&&) noexcept = default;
    Counter(const Counter&) = delete;
    Counter& operator=(const Counter&) = delete;

    std::string info_json() const {
        return detail::take_json_or_throw(tocolo_v2_counter_info(live()));
    }

    uint64_t text_tokens(std::string_view text) const {
        uint64_t out = 0;
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        detail::check_status(tocolo_v2_text_tokens(live(), ptr, text.size(), &out));
        return out;
    }

    uint64_t text_tokens_with_special(
        std::string_view text,
        SpecialTokens mode = SpecialTokens::Default
    ) const {
        uint64_t out = 0;
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        detail::check_status(tocolo_v2_text_tokens_with_special(
            live(), ptr, text.size(), static_cast<uint8_t>(mode), &out
        ));
        return out;
    }

    bool fits(std::string_view text, uint64_t budget) const {
        uint8_t out = 0;
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        detail::check_status(tocolo_v2_fits(live(), ptr, text.size(), budget, &out));
        return out != 0;
    }

    // Keep the input string alive and unmodified while using the returned view.
    std::string_view truncate(std::string_view text TOCOLO_LIFETIME_BOUND, uint64_t budget) const {
        size_t byte_len = 0;
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        detail::check_status(
            tocolo_v2_truncate_byte_len(live(), ptr, text.size(), budget, &byte_len)
        );
        return text.substr(0, byte_len);
    }

    std::vector<TokenSpan> token_spans(std::string_view text) const {
        uint64_t* raw = nullptr;
        size_t count = 0;
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        char* err = tocolo_v2_token_spans(live(), ptr, text.size(), &raw, &count);
        detail::U64ArrayGuard guard{raw};
        detail::check_status(err);
        std::vector<TokenSpan> out;
        out.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            out.push_back(TokenSpan{raw[i * 2], raw[i * 2 + 1]});
        }
        return out;
    }

    // Each view borrows the original input string, even after the counter closes.
    std::vector<std::string_view> chunks(
        std::string_view text TOCOLO_LIFETIME_BOUND,
        uint64_t budget
    ) const {
        uint64_t* raw = nullptr;
        size_t count = 0;
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        char* err = tocolo_v2_chunks_ends(live(), ptr, text.size(), budget, &raw, &count);
        detail::U64ArrayGuard guard{raw};
        detail::check_status(err);
        std::vector<std::string_view> out;
        out.reserve(count);
        size_t prev = 0;
        for (size_t i = 0; i < count; ++i) {
            size_t end = static_cast<size_t>(raw[i]);
            out.push_back(text.substr(prev, end - prev));
            prev = end;
        }
        return out;
    }

    std::vector<ChunkMeta> chunk_with(
        std::string_view text,
        uint64_t max_tokens,
        uint64_t overlap_tokens = 0,
        ChunkBoundary boundary = ChunkBoundary::Token
    ) const {
        uint64_t* raw = nullptr;
        size_t count = 0;
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        char* err = tocolo_v2_chunk_with_meta(
            live(),
            ptr,
            text.size(),
            max_tokens,
            overlap_tokens,
            static_cast<uint8_t>(boundary),
            &raw,
            &count
        );
        detail::U64ArrayGuard guard{raw};
        detail::check_status(err);
        std::vector<ChunkMeta> out;
        out.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            out.push_back(ChunkMeta{raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]});
        }
        return out;
    }

    std::string text_json(std::string_view text) const {
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        return detail::take_json_or_throw(tocolo_v2_text(live(), ptr, text.size()));
    }

    // Reuse work across edits. Pass an empty string to clear the bounded document cache.
    std::string recount_json(std::string_view text) const {
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        return detail::take_json_or_throw(tocolo_v2_recount(live(), ptr, text.size()));
    }

    // Count a query and one document before truncation or padding.
    std::string rerank_pair_json(std::string_view query, std::string_view document) const {
        const auto* q = reinterpret_cast<const uint8_t*>(query.data());
        const auto* d = reinterpret_cast<const uint8_t*>(document.data());
        return detail::take_json_or_throw(tocolo_v2_rerank_pair(live(), q, query.size(), d, document.size()));
    }

    std::string estimate_sampled_json(std::string_view text, const char* options_json = nullptr) const {
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        return detail::take_json_or_throw(
            tocolo_v2_estimate_sampled(live(), ptr, text.size(), options_json)
        );
    }

    std::string check_context_sampled_json(
        std::string_view text,
        uint64_t reserved_output = 0,
        bool provisional = false,
        const char* options_json = nullptr
    ) const {
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        return detail::take_json_or_throw(tocolo_v2_check_context_sampled(
            live(), ptr, text.size(), reserved_output, provisional ? 1 : 0, options_json
        ));
    }

    // A JSON pointer in the third slot must not silently convert to true.
    // Constrain the overload so an integer 0 still selects the boolean form.
    template <typename T, std::enable_if_t<std::is_convertible_v<T, const char*>, int> = 0>
    std::string check_context_sampled_json(
        std::string_view text, uint64_t reserved_output, T options_json
    ) const {
        return check_context_sampled_json(text, reserved_output, false, options_json);
    }

    std::vector<uint64_t> text_batch(const std::vector<std::string>& texts) const {
        auto* handle = live();
        if (texts.empty()) {
            return {};
        }
        size_t total_len = 0;
        for (const auto& s : texts) {
            if (s.size() > std::numeric_limits<size_t>::max() - total_len) {
                throw Error("text_batch total size overflow");
            }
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
            tocolo_v2_text_batch(handle, data_ptr, buf.size(), ends.data(), ends.size(), out.data())
        );
        return out;
    }

    std::string count_json(const std::string& request_json) const {
        detail::check_nul(request_json, "request_json");
        return detail::take_json_or_throw(tocolo_v2_count(live(), request_json.c_str()));
    }

    std::string media_json(const uint8_t* data, size_t len, const std::string& options_json) const {
        detail::check_nul(options_json, "options_json");
        const uint8_t* ptr = len == 0 ? nullptr : data;
        return detail::take_json_or_throw(
            tocolo_v2_media(live(), ptr, len, options_json.c_str())
        );
    }

    StreamCounter stream() const {
        TocoloStream* raw = nullptr;
        detail::check_status(tocolo_v2_stream_new(live(), &raw));
        if (!raw) throw Error("tocolo returned null stream");
        return StreamCounter(raw);
    }

    bool is_open() const noexcept { return static_cast<bool>(handle_); }

    void close() noexcept { handle_.reset(); }

private:
    TocoloCounter* live() const {
        if (!handle_) {
            throw Error("closed counter");
        }
        return handle_.get();
    }

    std::unique_ptr<TocoloCounter, detail::CounterDeleter> handle_;
};

class CounterPool {
public:
    static CounterPool open(const std::string& cache) {
        detail::ensure_abi();
        detail::check_nul(cache, "cache");
        TocoloPool* raw = nullptr;
        detail::check_status(tocolo_v2_pool_new(cache.c_str(), &raw));
        if (!raw) throw Error("tocolo returned null pool");
        return CounterPool(raw);
    }

    explicit CounterPool(TocoloPool* raw) noexcept : handle_(raw) {}
    CounterPool(CounterPool&&) noexcept = default;
    CounterPool& operator=(CounterPool&&) noexcept = default;
    CounterPool(const CounterPool&) = delete;
    CounterPool& operator=(const CounterPool&) = delete;

    Counter open_counter(const std::string& model, bool exact_text = false) const {
        detail::check_nul(model, "model");
        TocoloCounter* raw = nullptr;
        detail::check_status(tocolo_v2_pool_open(live(), model.c_str(), exact_text ? 1 : 0, &raw));
        if (!raw) throw Error("tocolo returned null counter");
        return Counter(raw);
    }

    size_t len() const {
        size_t out = 0;
        detail::check_status(tocolo_v2_pool_len(live(), &out));
        return out;
    }

    bool is_empty() const { return len() == 0; }

    bool is_open() const noexcept { return static_cast<bool>(handle_); }

    void preload_json(const std::string& models_json, bool exact_text = false) const {
        detail::check_nul(models_json, "models_json");
        detail::check_status(
            tocolo_v2_pool_preload(live(), models_json.c_str(), exact_text ? 1 : 0)
        );
    }

    bool evict(const std::string& model) const {
        detail::check_nul(model, "model");
        uint8_t evicted = 0;
        detail::check_status(tocolo_v2_pool_evict(live(), model.c_str(), &evicted));
        return evicted != 0;
    }

    void clear() const {
        detail::check_status(tocolo_v2_pool_clear(live()));
    }

    std::string compare_json(const std::string& options_json) const {
        detail::check_nul(options_json, "options_json");
        return detail::take_json_or_throw(tocolo_v2_pool_compare(live(), options_json.c_str()));
    }

    std::string compare_text_json(std::string_view text, const std::string& options_json) const {
        detail::check_nul(options_json, "options_json");
        const auto* ptr = text.empty() ? nullptr : reinterpret_cast<const uint8_t*>(text.data());
        return detail::take_json_or_throw(
            tocolo_v2_pool_compare_text(live(), ptr, text.size(), options_json.c_str())
        );
    }

    void close() noexcept { handle_.reset(); }

private:
    TocoloPool* live() const {
        if (!handle_) {
            throw Error("closed pool");
        }
        return handle_.get();
    }

    std::unique_ptr<TocoloPool, detail::PoolDeleter> handle_;
};

} // namespace tocolo

#undef TOCOLO_LIFETIME_BOUND
#endif
