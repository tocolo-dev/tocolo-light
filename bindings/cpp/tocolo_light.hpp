#pragma once
#include "tocolo_light.h"
#include <stdexcept>
#include <string_view>

namespace tocolo_light {
enum class Mode { balanced = 0, fast = 1, full = 2, tiny = 3 };

struct Estimate {
    uint64_t tokens;
    uint64_t sampled_bytes;
    size_t total_bytes;
    std::string_view family;
    Mode mode;
    static constexpr std::string_view quality = "estimate";
    static constexpr std::string_view method = TOCOLO_LIGHT_METHOD;
    bool sampled() const noexcept { return sampled_bytes < total_bytes; }
};

class Estimator {
    int32_t id_;
    Mode mode_;
public:
    explicit Estimator(std::string_view model = "o200k", Mode mode = Mode::balanced)
        : id_(tocolo_light_v1_resolve(reinterpret_cast<const uint8_t *>(model.data()), model.size())),
          mode_(mode) {
        if (id_ < 0) throw std::invalid_argument("Invalid Tocolo Light model or family");
        if (mode < Mode::balanced || mode > Mode::tiny)
            throw std::invalid_argument("Invalid Tocolo Light mode");
    }
    std::string_view family() const noexcept { return tocolo_light_v1_family_name(id_); }
    Mode mode() const noexcept { return mode_; }
    Estimate estimate(std::string_view text) const {
        tocolo_light_result result{};
        int32_t status = tocolo_light_v1_estimate(id_, static_cast<int32_t>(mode_),
            reinterpret_cast<const uint8_t *>(text.data()), text.size(), &result);
        if (status < 0) throw std::invalid_argument("Invalid UTF-8 text");
        return {result.tokens, result.sampled_bytes, text.size(), family(), mode_};
    }
    uint64_t tokens(std::string_view text) const { return estimate(text).tokens; }
};

enum class V3Mode { balanced = 0, fast = 1, full = 2, tiny = 3, selective = 4 };

struct V3Estimate {
    uint64_t tokens;
    uint64_t sampled_bytes;
    size_t total_bytes;
    std::string_view family;
    V3Mode mode;
    static constexpr std::string_view quality = "estimate";
    static constexpr std::string_view method = TOCOLO_LIGHT_V3_METHOD;
    bool sampled() const noexcept { return sampled_bytes < total_bytes; }
};

class V3Stream;
class V3Fragment;

class V3Estimator {
    int32_t id_;
    V3Mode mode_;
    V3Estimator(int32_t id, V3Mode mode) : id_(id), mode_(mode) {}
public:
    explicit V3Estimator(std::string_view model = "universal", V3Mode mode = V3Mode::selective)
        : id_(tocolo_light_v3_resolve(reinterpret_cast<const uint8_t *>(model.data()), model.size())),
          mode_(mode) {
        if (id_ < 0) throw std::invalid_argument("Invalid Tocolo Light model or family");
        if (mode < V3Mode::balanced || mode > V3Mode::selective)
            throw std::invalid_argument("Invalid Tocolo Light v3 mode");
    }
    static V3Estimator for_model(std::string_view model, V3Mode mode = V3Mode::selective) {
        if (mode < V3Mode::balanced || mode > V3Mode::selective)
            throw std::invalid_argument("Invalid Tocolo Light v3 mode");
        int32_t id = tocolo_light_v3_resolve_loose(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid UTF-8 model name");
        return V3Estimator(id, mode);
    }
    std::string_view family() const noexcept { return tocolo_light_v3_profile_name(id_); }
    V3Mode mode() const noexcept { return mode_; }
    V3Estimate estimate(std::string_view text) const {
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
    V3Stream stream() const;
    V3Stream resume(std::string_view prefix, uint64_t known_tokens) const;
    V3Fragment prepare(std::string_view text) const;
};

class V3Stream {
    tocolo_light_v3_stream raw_{};
    explicit V3Stream(tocolo_light_v3_stream raw) : raw_(raw) {}
    friend class V3Estimator;
public:
    explicit V3Stream(std::string_view model = "universal") {
        int32_t id = tocolo_light_v3_resolve(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0 || tocolo_light_v3_stream_init(id, &raw_) != 0)
            throw std::invalid_argument("Invalid Tocolo Light model or family");
    }
    static V3Stream for_model(std::string_view model) {
        tocolo_light_v3_stream raw{};
        int32_t id = tocolo_light_v3_resolve_loose(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0 || tocolo_light_v3_stream_init(id, &raw) != 0)
            throw std::invalid_argument("Invalid UTF-8 model name");
        return V3Stream(raw);
    }
    static V3Stream resume(std::string_view model, std::string_view prefix,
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
        return V3Stream(raw);
    }
    static V3Stream resume_for_model(std::string_view model, std::string_view prefix,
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
        return V3Stream(raw);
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

class V3Fragment {
    tocolo_light_v3_fragment raw_{};
    explicit V3Fragment(tocolo_light_v3_fragment raw) : raw_(raw) {}
    friend class V3Estimator;
public:
    V3Fragment(std::string_view model, std::string_view text) {
        int32_t id = tocolo_light_v3_resolve(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid Tocolo Light model or family");
        if (tocolo_light_v3_fragment_prepare(id, reinterpret_cast<const uint8_t *>(text.data()),
                                             text.size(), &raw_) != 0)
            throw std::invalid_argument("Invalid UTF-8 text");
    }
    static V3Fragment for_model(std::string_view model, std::string_view text) {
        tocolo_light_v3_fragment raw{};
        int32_t id = tocolo_light_v3_resolve_loose(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid UTF-8 model name");
        if (tocolo_light_v3_fragment_prepare(id, reinterpret_cast<const uint8_t *>(text.data()),
                                             text.size(), &raw) != 0)
            throw std::invalid_argument("Invalid UTF-8 text");
        return V3Fragment(raw);
    }
    V3Fragment join(const V3Fragment &other) const {
        tocolo_light_v3_fragment out{};
        if (tocolo_light_v3_fragment_join(&raw_, &other.raw_, &out) != 0)
            throw std::invalid_argument("Cannot join fragments from different families");
        return V3Fragment(out);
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

inline V3Stream V3Estimator::stream() const {
    tocolo_light_v3_stream raw{};
    if (tocolo_light_v3_stream_init(id_, &raw) != 0)
        throw std::invalid_argument("Invalid Tocolo Light model or family");
    return V3Stream(raw);
}

inline V3Stream V3Estimator::resume(std::string_view prefix, uint64_t known_tokens) const {
    tocolo_light_v3_stream raw{};
    int32_t status = tocolo_light_v3_stream_resume(
        id_, reinterpret_cast<const uint8_t *>(prefix.data()), prefix.size(), known_tokens, &raw);
    if (status == TOCOLO_LIGHT_INVALID_UTF8)
        throw std::invalid_argument("Invalid UTF-8 prefix");
    if (status != 0)
        throw std::invalid_argument("Invalid prefix token count");
    return V3Stream(raw);
}

inline V3Fragment V3Estimator::prepare(std::string_view text) const {
    tocolo_light_v3_fragment raw{};
    if (tocolo_light_v3_fragment_prepare(id_, reinterpret_cast<const uint8_t *>(text.data()),
                                         text.size(), &raw) != 0)
        throw std::invalid_argument("Invalid UTF-8 text");
    return V3Fragment(raw);
}
} // namespace tocolo_light
