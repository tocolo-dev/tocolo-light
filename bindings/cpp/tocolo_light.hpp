#pragma once
#include "tocolo_light.h"
#include <stdexcept>
#include <string_view>

namespace tocolo_light {
enum class Mode { balanced = 0, fast = 1, full = 2, tiny = 3, selective = 4 };

struct Estimate {
    uint64_t tokens;
    uint64_t sampled_bytes;
    size_t total_bytes;
    std::string_view family;
    Mode mode;
    static constexpr std::string_view quality = "estimate";
    static constexpr std::string_view method = TOCOLO_LIGHT_V3_METHOD;
    bool sampled() const noexcept { return sampled_bytes < total_bytes; }
};

class Stream;
class Fragment;

class Estimator {
    int32_t id_;
    Mode mode_;
    Estimator(int32_t id, Mode mode) : id_(id), mode_(mode) {}
public:
    explicit Estimator(std::string_view model = "universal", Mode mode = Mode::selective)
        : id_(tocolo_light_v3_resolve(reinterpret_cast<const uint8_t *>(model.data()), model.size())),
          mode_(mode) {
        if (id_ < 0) throw std::invalid_argument("Invalid Tocolo Light model or family");
        if (mode < Mode::balanced || mode > Mode::selective)
            throw std::invalid_argument("Invalid Tocolo Light mode");
    }
    static Estimator for_model(std::string_view model, Mode mode = Mode::selective) {
        if (mode < Mode::balanced || mode > Mode::selective)
            throw std::invalid_argument("Invalid Tocolo Light mode");
        int32_t id = tocolo_light_v3_resolve_loose(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid UTF-8 model name");
        return Estimator(id, mode);
    }
    std::string_view family() const noexcept { return tocolo_light_v3_profile_name(id_); }
    Mode mode() const noexcept { return mode_; }
    Estimate estimate(std::string_view text) const {
        tocolo_light_result result{};
        int32_t status = tocolo_light_v3_estimate(id_, static_cast<int32_t>(mode_),
            reinterpret_cast<const uint8_t *>(text.data()), text.size(), &result);
        if (status < 0) throw std::invalid_argument("Invalid UTF-8 text");
        return {result.tokens, result.sampled_bytes, text.size(), family(), mode_};
    }
    uint64_t tokens(std::string_view text) const { return estimate(text).tokens; }
    bool fits(std::string_view text, uint64_t max_tokens) const {
        return text.size() <= max_tokens || tokens(text) <= max_tokens;
    }
    size_t prefix_within_tokens(std::string_view text, uint64_t max_tokens) const {
        uint64_t cut = 0;
        int32_t status = tocolo_light_v3_prefix_within_tokens(id_,
            reinterpret_cast<const uint8_t *>(text.data()), text.size(), max_tokens, &cut);
        if (status < 0) throw std::invalid_argument("Invalid UTF-8 text");
        return static_cast<size_t>(cut);
    }
    std::string_view truncate(std::string_view text, uint64_t max_tokens) const {
        return text.substr(0, prefix_within_tokens(text, max_tokens));
    }
    Stream stream() const;
    Stream resume(std::string_view prefix, uint64_t known_tokens) const;
    Fragment prepare(std::string_view text) const;
};

class Stream {
    tocolo_light_v3_stream raw_{};
    explicit Stream(tocolo_light_v3_stream raw) : raw_(raw) {}
    friend class Estimator;
public:
    explicit Stream(std::string_view model = "universal") {
        int32_t id = tocolo_light_v3_resolve(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0 || tocolo_light_v3_stream_init(id, &raw_) != 0)
            throw std::invalid_argument("Invalid Tocolo Light model or family");
    }
    static Stream for_model(std::string_view model) {
        tocolo_light_v3_stream raw{};
        int32_t id = tocolo_light_v3_resolve_loose(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0 || tocolo_light_v3_stream_init(id, &raw) != 0)
            throw std::invalid_argument("Invalid UTF-8 model name");
        return Stream(raw);
    }
    static Stream resume(std::string_view model, std::string_view prefix,
                         uint64_t known_tokens) {
        tocolo_light_v3_stream raw{};
        int32_t id = tocolo_light_v3_resolve(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid Tocolo Light model or family");
        int32_t status = tocolo_light_v3_stream_resume(
            id, reinterpret_cast<const uint8_t *>(prefix.data()), prefix.size(),
            known_tokens, &raw);
        if (status == TOCOLO_LIGHT_INVALID_UTF8)
            throw std::invalid_argument("Invalid UTF-8 prefix");
        if (status != 0)
            throw std::invalid_argument("Invalid prefix token count");
        return Stream(raw);
    }
    static Stream resume_for_model(std::string_view model, std::string_view prefix,
                                   uint64_t known_tokens) {
        tocolo_light_v3_stream raw{};
        int32_t id = tocolo_light_v3_resolve_loose(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid UTF-8 model name");
        int32_t status = tocolo_light_v3_stream_resume(
            id, reinterpret_cast<const uint8_t *>(prefix.data()), prefix.size(),
            known_tokens, &raw);
        if (status == TOCOLO_LIGHT_INVALID_UTF8)
            throw std::invalid_argument("Invalid UTF-8 prefix");
        if (status != 0)
            throw std::invalid_argument("Invalid prefix token count");
        return Stream(raw);
    }
    uint64_t push(std::string_view chunk) {
        uint64_t tok = 0;
        if (tocolo_light_v3_stream_push(&raw_, reinterpret_cast<const uint8_t *>(chunk.data()),
                                        chunk.size(), &tok) != 0)
            throw std::invalid_argument("Invalid UTF-8 chunk");
        return tok;
    }
    uint64_t tokens() const {
        uint64_t tok = 0;
        if (tocolo_light_v3_stream_tokens(&raw_, &tok) != 0)
            throw std::invalid_argument("Invalid stream state");
        return tok;
    }
};

class Fragment {
    tocolo_light_v3_fragment raw_{};
    explicit Fragment(tocolo_light_v3_fragment raw) : raw_(raw) {}
    friend class Estimator;
public:
    Fragment(std::string_view model, std::string_view text) {
        int32_t id = tocolo_light_v3_resolve(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid Tocolo Light model or family");
        if (tocolo_light_v3_fragment_prepare(id, reinterpret_cast<const uint8_t *>(text.data()),
                                             text.size(), &raw_) != 0)
            throw std::invalid_argument("Invalid UTF-8 text");
    }
    static Fragment for_model(std::string_view model, std::string_view text) {
        tocolo_light_v3_fragment raw{};
        int32_t id = tocolo_light_v3_resolve_loose(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid UTF-8 model name");
        if (tocolo_light_v3_fragment_prepare(id, reinterpret_cast<const uint8_t *>(text.data()),
                                             text.size(), &raw) != 0)
            throw std::invalid_argument("Invalid UTF-8 text");
        return Fragment(raw);
    }
    Fragment join(const Fragment &other) const {
        tocolo_light_v3_fragment out{};
        if (tocolo_light_v3_fragment_join(&raw_, &other.raw_, &out) != 0)
            throw std::invalid_argument("Cannot join fragments from different families");
        return Fragment(out);
    }
    uint64_t tokens() const {
        uint64_t tok = 0;
        if (tocolo_light_v3_fragment_tokens(&raw_, &tok) != 0)
            throw std::invalid_argument("Invalid fragment state");
        return tok;
    }
    uint64_t averaged_tokens() const {
        uint64_t tok = 0;
        if (tocolo_light_v3_fragment_averaged_tokens(&raw_, &tok) != 0)
            throw std::invalid_argument("Invalid fragment state");
        return tok;
    }
};

inline Stream Estimator::stream() const {
    tocolo_light_v3_stream raw{};
    if (tocolo_light_v3_stream_init(id_, &raw) != 0)
        throw std::invalid_argument("Invalid Tocolo Light model or family");
    return Stream(raw);
}

inline Stream Estimator::resume(std::string_view prefix, uint64_t known_tokens) const {
    tocolo_light_v3_stream raw{};
    int32_t status = tocolo_light_v3_stream_resume(
        id_, reinterpret_cast<const uint8_t *>(prefix.data()), prefix.size(), known_tokens, &raw);
    if (status == TOCOLO_LIGHT_INVALID_UTF8)
        throw std::invalid_argument("Invalid UTF-8 prefix");
    if (status != 0)
        throw std::invalid_argument("Invalid prefix token count");
    return Stream(raw);
}

inline Fragment Estimator::prepare(std::string_view text) const {
    tocolo_light_v3_fragment raw{};
    if (tocolo_light_v3_fragment_prepare(id_, reinterpret_cast<const uint8_t *>(text.data()),
                                         text.size(), &raw) != 0)
        throw std::invalid_argument("Invalid UTF-8 text");
    return Fragment(raw);
}

/* Legacy first-generation (tocolo-light-v1) wrappers. */
enum class V1Mode { balanced = 0, fast = 1, full = 2, tiny = 3 };

struct V1Estimate {
    uint64_t tokens;
    uint64_t sampled_bytes;
    size_t total_bytes;
    std::string_view family;
    V1Mode mode;
    static constexpr std::string_view quality = "estimate";
    static constexpr std::string_view method = TOCOLO_LIGHT_METHOD;
    bool sampled() const noexcept { return sampled_bytes < total_bytes; }
};

class V1Estimator {
    int32_t id_;
    V1Mode mode_;
public:
    explicit V1Estimator(std::string_view model = "o200k", V1Mode mode = V1Mode::balanced)
        : id_(tocolo_light_v1_resolve(reinterpret_cast<const uint8_t *>(model.data()), model.size())),
          mode_(mode) {
        if (id_ < 0) throw std::invalid_argument("Invalid Tocolo Light model or family");
        if (mode < V1Mode::balanced || mode > V1Mode::tiny)
            throw std::invalid_argument("Invalid Tocolo Light v1 mode");
    }
    std::string_view family() const noexcept { return tocolo_light_v1_family_name(id_); }
    V1Mode mode() const noexcept { return mode_; }
    V1Estimate estimate(std::string_view text) const {
        tocolo_light_result result{};
        int32_t status = tocolo_light_v1_estimate(id_, static_cast<int32_t>(mode_),
            reinterpret_cast<const uint8_t *>(text.data()), text.size(), &result);
        if (status < 0) throw std::invalid_argument("Invalid UTF-8 text");
        return {result.tokens, result.sampled_bytes, text.size(), family(), mode_};
    }
    uint64_t tokens(std::string_view text) const { return estimate(text).tokens; }
};
} // namespace tocolo_light
