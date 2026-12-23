#pragma once
#include "tocolo_light.h"
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tocolo_light {
namespace detail {
template<typename Iter, typename = void>
struct is_forward_iter : std::false_type {};
template<typename Iter>
struct is_forward_iter<Iter, std::void_t<typename std::iterator_traits<Iter>::iterator_category>>
    : std::is_base_of<std::forward_iterator_tag, typename std::iterator_traits<Iter>::iterator_category> {};
template<typename Range>
constexpr bool is_stable_lvalue_range() noexcept {
    using std::begin;
    using Iter = decltype(begin(std::declval<const Range &>()));
    using Ref = decltype(*begin(std::declval<const Range &>()));
    return std::is_lvalue_reference_v<Ref> && is_forward_iter<Iter>::value;
}
inline uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
    return b > kMax - a ? kMax : a + b;
}
inline void check_abi() {
    static const bool kAbiChecked = []() {
        if (tocolo_light_v1_abi_version() != 1)
            throw std::runtime_error("Incompatible Tocolo Light ABI");
        return true;
    }();
    (void)kAbiChecked;
}
} // namespace detail
enum class Mode { balanced = 0, fast = 1, full = 2, tiny = 3, selective = 4 };

enum class SplitBoundary { char_boundary = 0, word = 1, line = 2, paragraph = 3 };

struct TokenRange {
    uint64_t low;
    uint64_t median;
    uint64_t high;
};

inline TokenRange tokens_range(std::string_view text, Mode mode = Mode::selective) {
    detail::check_abi();
    tocolo_light_token_range out{};
    int32_t status = tocolo_light_v3_tokens_range(
        static_cast<int32_t>(mode), reinterpret_cast<const uint8_t *>(text.data()), text.size(), &out);
    if (status < 0) throw std::invalid_argument("Invalid UTF-8 text or mode");
    return {out.low, out.median, out.high};
}

template<typename Texts>
inline std::vector<TokenRange> tokens_range_batch(
    const Texts &texts, Mode mode = Mode::selective) {
    detail::check_abi();
    if (mode < Mode::balanced || mode > Mode::selective)
        throw std::invalid_argument("Invalid Tocolo Light mode");
    std::vector<TokenRange> out;
    constexpr size_t kTile = 256;
    const uint8_t *ptrs[kTile];
    size_t lens[kTile];
    tocolo_light_token_range raw[kTile];
    size_t n = 0;
    auto flush = [&]() {
        if (n == 0) return;
        int32_t status = tocolo_light_v3_tokens_range_batch(
            static_cast<int32_t>(mode), ptrs, lens, n, raw);
        if (status < 0) throw std::invalid_argument("Invalid UTF-8 text or mode");
        for (size_t i = 0; i < n; ++i)
            out.push_back({raw[i].low, raw[i].median, raw[i].high});
        n = 0;
    };
    for (const auto &t : texts) {
        if constexpr (!detail::is_stable_lvalue_range<Texts>()) {
            flush();
            out.push_back(tokens_range(std::string_view(t), mode));
        } else {
            std::string_view sv(t);
            ptrs[n] = reinterpret_cast<const uint8_t *>(sv.data());
            lens[n] = sv.size();
            if (++n == kTile) flush();
        }
    }
    flush();
    return out;
}

struct ChatOverhead {
    uint32_t per_message;
    uint32_t per_name;
    uint32_t reply_primer;
};

struct ToolOverhead {
    uint32_t base;
    uint32_t per_tool;
};

// Tool and Message borrow all fields. Keep their backing strings alive.
struct Tool {
    std::string_view name;
    std::string_view description = {};
    std::string_view parameters_json = {};
};

struct FitPlan {
    size_t kept_leading;
    size_t drop_start;
    size_t drop_end;
    size_t dropped_count;
    size_t kept_count;
    uint64_t total_tokens;
};

struct Message {
    std::string_view role;
    std::string_view content;
    std::string_view name = {};
};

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
        : id_((detail::check_abi(), tocolo_light_v3_resolve(reinterpret_cast<const uint8_t *>(model.data()), model.size()))),
          mode_(mode) {
        if (id_ < 0) throw std::invalid_argument("Invalid Tocolo Light model or family");
        if (mode < Mode::balanced || mode > Mode::selective)
            throw std::invalid_argument("Invalid Tocolo Light mode");
    }
    static Estimator for_model(std::string_view model, Mode mode = Mode::selective) {
        detail::check_abi();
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
        return tokens(text) <= max_tokens;
    }
    size_t prefix_within_tokens(std::string_view text, uint64_t max_tokens,
                                SplitBoundary boundary = SplitBoundary::char_boundary) const {
        uint64_t cut = 0;
        int32_t status = boundary == SplitBoundary::char_boundary
            ? tocolo_light_v3_prefix_within_tokens(id_,
                reinterpret_cast<const uint8_t *>(text.data()), text.size(), max_tokens, &cut)
            : tocolo_light_v3_prefix_within_tokens_at(id_,
                reinterpret_cast<const uint8_t *>(text.data()), text.size(), max_tokens,
                static_cast<int32_t>(boundary), &cut);
        if (status < 0) throw std::invalid_argument("Invalid UTF-8 text or split boundary");
        return static_cast<size_t>(cut);
    }
    // Both APIs borrow the buffer. Reject temporary owning strings while
    // preserving zero-copy views, string literals and all named strings.
    template<typename Traits, typename Alloc>
    std::string_view truncate(const std::basic_string<char, Traits, Alloc> &&,
                              uint64_t, SplitBoundary = SplitBoundary::char_boundary) const = delete;
    template<typename Traits, typename Alloc>
    std::vector<std::string_view> chunks(
        const std::basic_string<char, Traits, Alloc> &&, uint64_t,
        SplitBoundary = SplitBoundary::char_boundary, uint64_t = 0) const = delete;
    std::string_view truncate(std::string_view text, uint64_t max_tokens,
                              SplitBoundary boundary = SplitBoundary::char_boundary) const {
        return text.substr(0, prefix_within_tokens(text, max_tokens, boundary));
    }
    std::vector<std::string_view> chunks(
        std::string_view text, uint64_t max_tokens,
        SplitBoundary boundary = SplitBoundary::char_boundary,
        uint64_t overlap_tokens = 0) const {
        const int32_t bcode = static_cast<int32_t>(boundary);
        if (bcode < TOCOLO_LIGHT_SPLIT_CHAR || bcode > TOCOLO_LIGHT_SPLIT_PARAGRAPH)
            throw std::invalid_argument("Invalid split boundary");
        std::vector<std::string_view> out;
        if (text.empty()) return out;
        const uint8_t *base = reinterpret_cast<const uint8_t *>(text.data());
        if (max_tokens == 0) {
            uint64_t raw_cut = 0;
            if (tocolo_light_v3_prefix_within_tokens_at(id_, base, text.size(), 0, bcode, &raw_cut) < 0)
                throw std::invalid_argument("Invalid UTF-8 text or split boundary");
            return out;
        }
        uint64_t eff_overlap = overlap_tokens < max_tokens ? overlap_tokens : max_tokens - 1;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t rem_len = text.size() - pos;
            uint64_t raw_cut = 0;
            // First chunk validates the entire buffer once; subsequent chunks stay O(N).
            int32_t status = pos == 0
                ? tocolo_light_v3_prefix_within_tokens_at(id_, base, rem_len, max_tokens, bcode, &raw_cut)
                : tocolo_light_v3_prefix_within_tokens_at_valid_utf8(id_, base + pos, rem_len, max_tokens, bcode, &raw_cut);
            if (status < 0) throw std::invalid_argument("Invalid UTF-8 text or split boundary");
            size_t cut = static_cast<size_t>(raw_cut);
            if (cut == 0) {
                uint8_t lead = base[pos];
                size_t w = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4));
                cut = w > rem_len ? rem_len : w;
            }
            out.push_back(text.substr(pos, cut));
            if (pos + cut >= text.size()) break;
            size_t step = cut;
            if (eff_overlap > 0) {
                uint64_t adv = 0;
                int32_t st2 = tocolo_light_v3_overlap_start_valid_utf8(
                    id_, base + pos, cut, eff_overlap, bcode, &adv);
                if (st2 < 0) throw std::invalid_argument("Invalid UTF-8 text or split boundary");
                step = static_cast<size_t>(adv);
                if (step == 0) {
                    uint8_t lead = base[pos];
                    size_t w = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4));
                    step = w > cut ? cut : w;
                }
                if (step > cut) step = cut;
            }
            pos += step;
        }
        return out;
    }
    template<typename Texts>
    std::vector<uint64_t> tokens_batch(const Texts &texts) const {
        std::vector<uint64_t> out;
        constexpr size_t kTile = 256;
        const uint8_t *ptrs[kTile];
        size_t lens[kTile];
        uint64_t counts[kTile];
        size_t n = 0;
        auto flush = [&]() {
            if (n == 0) return;
            int32_t status = tocolo_light_v3_tokens_batch(
                id_, static_cast<int32_t>(mode_), ptrs, lens, n, counts);
            if (status < 0) throw std::invalid_argument("Invalid UTF-8 text");
            out.insert(out.end(), counts, counts + n);
            n = 0;
        };
        for (const auto &t : texts) {
            if constexpr (!detail::is_stable_lvalue_range<Texts>()) {
                flush();
                out.push_back(tokens(std::string_view(t)));
            } else {
                std::string_view sv(t);
                ptrs[n] = reinterpret_cast<const uint8_t *>(sv.data());
                lens[n] = sv.size();
                if (++n == kTile) flush();
            }
        }
        flush();
        return out;
    }
    ChatOverhead chat_overhead() const {
        tocolo_light_chat_overhead oh{};
        if (tocolo_light_v3_chat_overhead(id_, &oh) != 0)
            throw std::invalid_argument("Invalid Tocolo Light profile");
        return {oh.per_message, oh.per_name, oh.reply_primer};
    }
    template<typename Messages>
    uint64_t chat_tokens(const Messages &messages) const {
        ChatOverhead oh = chat_overhead();
        uint64_t total = 0;
        size_t count = 0;
        // Small stack role cache (zero heap allocs) + L2-tiled batch for contents/names.
        std::string_view cache_roles[8];
        uint64_t cache_toks[8];
        size_t cache_len = 0;
        auto role_tokens = [&](std::string_view r) -> uint64_t {
            for (size_t i = 0; i < cache_len; ++i) {
                if (cache_roles[i] == r) return cache_toks[i];
            }
            uint64_t t = tokens(r);
            if (cache_len < 8) {
                cache_roles[cache_len] = r;
                cache_toks[cache_len] = t;
                ++cache_len;
            }
            return t;
        };
        constexpr size_t kTile = 256;
        const uint8_t *ptrs[kTile];
        size_t lens[kTile];
        uint64_t counts[kTile];
        size_t n = 0;
        auto flush = [&]() {
            if (n == 0) return;
            int32_t status = tocolo_light_v3_tokens_batch(
                id_, static_cast<int32_t>(mode_), ptrs, lens, n, counts);
            if (status < 0) throw std::invalid_argument("Invalid UTF-8 text");
            for (size_t i = 0; i < n; ++i) total = detail::sat_add(total, counts[i]);
            n = 0;
        };
        auto push_part = [&](std::string_view sv) {
            ptrs[n] = reinterpret_cast<const uint8_t *>(sv.data());
            lens[n] = sv.size();
            if (++n == kTile) flush();
        };
        for (const auto &msg : messages) {
            ++count;
            if constexpr (!detail::is_stable_lvalue_range<Messages>()) {
                flush();
                total = detail::sat_add(total, detail::sat_add(oh.per_message, detail::sat_add(tokens(msg.role), tokens(msg.content))));
                if (!msg.name.empty()) total = detail::sat_add(total, detail::sat_add(oh.per_name, tokens(msg.name)));
            } else {
                total = detail::sat_add(total, detail::sat_add(oh.per_message, role_tokens(msg.role)));
                push_part(msg.content);
                if (!msg.name.empty()) {
                    total = detail::sat_add(total, oh.per_name);
                    push_part(msg.name);
                }
            }
        }
        flush();
        if (count > 0) total = detail::sat_add(total, oh.reply_primer);
        return total;
    }
    ToolOverhead tool_overhead() const {
        tocolo_light_tool_overhead oh{};
        if (tocolo_light_v3_tool_overhead(id_, &oh) != 0)
            throw std::invalid_argument("Invalid Tocolo Light profile");
        return {oh.base, oh.per_tool};
    }
    template<typename Tools>
    uint64_t tools_tokens(const Tools &tools) const {
        ToolOverhead oh = tool_overhead();
        uint64_t total = 0;
        size_t count = 0;
        constexpr size_t kTile = 256;
        const uint8_t *ptrs[kTile];
        size_t lens[kTile];
        uint64_t out[kTile];
        size_t n = 0;
        auto flush = [&]() {
            if (n == 0) return;
            int32_t status = tocolo_light_v3_tokens_batch(
                id_, static_cast<int32_t>(mode_), ptrs, lens, n, out);
            if (status < 0) throw std::invalid_argument("Invalid UTF-8 tool field");
            for (size_t i = 0; i < n; ++i) total = detail::sat_add(total, out[i]);
            n = 0;
        };
        auto push_part = [&](std::string_view sv) {
            if (sv.empty()) return;
            ptrs[n] = reinterpret_cast<const uint8_t *>(sv.data());
            lens[n] = sv.size();
            if (++n == kTile) flush();
        };
        for (const auto &t : tools) {
            ++count;
            total = detail::sat_add(total, oh.per_tool);
            if constexpr (!detail::is_stable_lvalue_range<Tools>()) {
                flush();
                total = detail::sat_add(total, detail::sat_add(tokens(t.name), detail::sat_add(tokens(t.description), tokens(t.parameters_json))));
            } else {
                push_part(t.name);
                push_part(t.description);
                push_part(t.parameters_json);
            }
        }
        flush();
        if (count > 0) total = detail::sat_add(total, oh.base);
        return total;
    }
    FitPlan fit_messages(const std::vector<Message> &messages, uint64_t max_tokens,
                         size_t keep_leading = 1) const {
        size_t n = messages.size();
        if (n == 0) return {0, 0, 0, 0, 0, 0};
        ChatOverhead oh = chat_overhead();
        std::string_view role_keys[4];
        uint64_t role_vals[4];
        size_t role_count = 0;
        auto role_tokens = [&](std::string_view role) -> uint64_t {
            for (size_t i = 0; i < role_count; ++i)
                if (role_keys[i] == role) return role_vals[i];
            uint64_t t = tokens(role);
            if (role_count < 4) {
                role_keys[role_count] = role;
                role_vals[role_count++] = t;
            }
            return t;
        };
        auto msg_cost = [&](const Message &m) -> uint64_t {
            uint64_t c = detail::sat_add(detail::sat_add(oh.per_message, role_tokens(m.role)), tokens(m.content));
            if (!m.name.empty()) c = detail::sat_add(c, detail::sat_add(oh.per_name, tokens(m.name)));
            return c;
        };
        size_t pinned = keep_leading < n ? keep_leading : n;
        uint64_t primer = oh.reply_primer;
        uint64_t total = 0;
        size_t kept_leading = 0;
        for (size_t i = 0; i < pinned; ++i) {
            uint64_t cost = msg_cost(messages[i]);
            uint64_t base = kept_leading == 0 ? primer : total;
            if (base > max_tokens || cost > max_tokens - base) break;
            total = base + cost;
            ++kept_leading;
        }
        size_t drop_end = n;
        if (kept_leading == pinned) {
            for (size_t idx = n; idx > pinned;) {
                --idx;
                uint64_t cost = msg_cost(messages[idx]);
                uint64_t base = total == 0 ? primer : total;
                if (base > max_tokens || cost > max_tokens - base) break;
                total = base + cost;
                drop_end = idx;
            }
        }
        size_t drop_start = kept_leading;
        size_t dropped = drop_end - drop_start;
        return {kept_leading, drop_start, drop_end, dropped, n - dropped, total};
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
        detail::check_abi();
        int32_t id = tocolo_light_v3_resolve(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0 || tocolo_light_v3_stream_init(id, &raw_) != 0)
            throw std::invalid_argument("Invalid Tocolo Light model or family");
    }
    static Stream for_model(std::string_view model) {
        detail::check_abi();
        tocolo_light_v3_stream raw{};
        int32_t id = tocolo_light_v3_resolve_loose(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0 || tocolo_light_v3_stream_init(id, &raw) != 0)
            throw std::invalid_argument("Invalid UTF-8 model name");
        return Stream(raw);
    }
    static Stream resume(std::string_view model, std::string_view prefix,
                         uint64_t known_tokens) {
        detail::check_abi();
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
        detail::check_abi();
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
        int32_t status = tocolo_light_v3_stream_push(
            &raw_, reinterpret_cast<const uint8_t *>(chunk.data()), chunk.size(), &tok);
        if (status == TOCOLO_LIGHT_INVALID_UTF8)
            throw std::invalid_argument("Invalid UTF-8 chunk");
        if (status != 0)
            throw std::overflow_error("Stream overflow or invalid state");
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
    int32_t id_{0};
    Fragment(tocolo_light_v3_fragment raw, int32_t id) : raw_(raw), id_(id) {}
    friend class Estimator;
public:
    Fragment(std::string_view model, std::string_view text) {
        detail::check_abi();
        int32_t id = tocolo_light_v3_resolve(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid Tocolo Light model or family");
        if (tocolo_light_v3_fragment_prepare(id, reinterpret_cast<const uint8_t *>(text.data()),
                                             text.size(), &raw_) != 0)
            throw std::invalid_argument("Invalid UTF-8 text");
        id_ = id;
    }
    static Fragment for_model(std::string_view model, std::string_view text) {
        detail::check_abi();
        tocolo_light_v3_fragment raw{};
        int32_t id = tocolo_light_v3_resolve_loose(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        if (id < 0) throw std::invalid_argument("Invalid UTF-8 model name");
        if (tocolo_light_v3_fragment_prepare(id, reinterpret_cast<const uint8_t *>(text.data()),
                                             text.size(), &raw) != 0)
            throw std::invalid_argument("Invalid UTF-8 text");
        return Fragment(raw, id);
    }
    Fragment join(const Fragment &other) const {
        tocolo_light_v3_fragment out{};
        int32_t status = tocolo_light_v3_fragment_join(&raw_, &other.raw_, &out);
        if (status == TOCOLO_LIGHT_UNKNOWN_FAMILY)
            throw std::invalid_argument("Cannot join fragments from different families");
        if (status != 0)
            throw std::overflow_error("Fragment length overflow or invalid state");
        return Fragment(out, id_);
    }
    uint64_t splice(std::string_view insert, const Fragment &suffix) const {
        if (id_ != suffix.id_)
            throw std::invalid_argument("Cannot join fragments from different families");
        tocolo_light_v3_fragment mid{};
        if (tocolo_light_v3_fragment_prepare(id_, reinterpret_cast<const uint8_t *>(insert.data()),
                                             insert.size(), &mid) != 0)
            throw std::invalid_argument("Invalid UTF-8 text");
        return join(Fragment(mid, id_)).join(suffix).tokens();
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
    return Fragment(raw, id_);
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
        : id_((detail::check_abi(), tocolo_light_v1_resolve(reinterpret_cast<const uint8_t *>(model.data()), model.size()))),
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

enum class Detail { auto_detail = 0, low = 1, medium = 2, high = 3, original = 4 };

struct MediaCounts {
    uint64_t image;
    uint64_t audio;
    uint64_t video;
    bool clipped_audio;
    uint64_t total() const noexcept { return detail::sat_add(detail::sat_add(image, audio), video); }
};

class MediaEstimator {
    int32_t id_;
    static MediaCounts check(int32_t status, const tocolo_light_media_counts &raw) {
        if (status == TOCOLO_LIGHT_MEDIA_OVERFLOW)
            throw std::overflow_error("Media token count overflow");
        if (status != 0)
            throw std::invalid_argument("Unsupported or invalid media request");
        return {raw.image, raw.audio, raw.video, raw.clipped_audio != 0};
    }
public:
    explicit MediaEstimator(std::string_view model)
        : id_((detail::check_abi(), tocolo_light_media_resolve(reinterpret_cast<const uint8_t *>(model.data()), model.size()))) {
        if (id_ < 0) throw std::invalid_argument("Unsupported media model");
    }
    std::string_view profile() const noexcept { return tocolo_light_media_profile_name(id_); }
    MediaCounts image(uint32_t width, uint32_t height, Detail detail = Detail::auto_detail) const {
        tocolo_light_media_counts out{};
        return check(tocolo_light_media_image(id_, width, height, static_cast<int32_t>(detail), &out), out);
    }
    MediaCounts audio(uint64_t frames, uint32_t rate) const {
        tocolo_light_media_counts out{};
        return check(tocolo_light_media_audio(id_, frames, rate, &out), out);
    }
    MediaCounts video(uint32_t width, uint32_t height, uint64_t millis,
                      Detail detail = Detail::auto_detail, bool soundtrack = false) const {
        tocolo_light_media_counts out{};
        return check(tocolo_light_media_video(id_, width, height, static_cast<int32_t>(detail),
                                              millis, soundtrack ? 1 : 0, &out), out);
    }
};
} // namespace tocolo_light
