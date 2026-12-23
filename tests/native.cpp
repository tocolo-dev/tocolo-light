#include "tocolo_light.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using namespace tocolo_light;

// A temporary string's storage would be destroyed before the caller can
// use a returned view. Check each method independently in C++17.
template<typename T, typename = void> struct can_truncate : std::false_type {};
template<typename T> struct can_truncate<T, std::void_t<decltype(
    std::declval<const Estimator &>().truncate(std::declval<T>(), 3))>> : std::true_type {};
template<typename T, typename = void> struct can_chunk : std::false_type {};
template<typename T> struct can_chunk<T, std::void_t<decltype(
    std::declval<const Estimator &>().chunks(std::declval<T>(), 3))>> : std::true_type {};
static_assert(!can_truncate<std::string>::value && !can_chunk<std::string>::value);
static_assert(!can_truncate<const std::string>::value && !can_chunk<const std::string>::value);
static_assert(can_truncate<std::string &>::value && can_chunk<const std::string &>::value);
static_assert(can_truncate<std::string_view>::value && can_chunk<std::string_view>::value);
static_assert(can_truncate<const char *>::value && can_chunk<const char *>::value);

template<typename F> void invalid(F fn) {
    try {
        fn();
        assert(false);
    } catch (const std::invalid_argument &) {}
}

static std::string input_text(const std::string &hex, size_t repeat) {
    std::string part, text;
    if (hex != "-") {
        for (size_t i = 0; i < hex.size(); i += 2)
            part.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
    }
    for (size_t i = 0; i < repeat; ++i) text += part;
    return text;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    std::ifstream data(argv[1]);
    size_t rows = 0, repeat = 0, tokens = 0, sampled = 0, total = 0;
    std::string model, mode, hex, family;
    while (data >> model >> mode >> hex >> repeat >> family >> tokens >> sampled >> total) {
        auto text = input_text(hex, repeat);
        const auto selected = mode == "fast" ? V1Mode::fast :
                              mode == "full" ? V1Mode::full :
                              mode == "tiny" ? V1Mode::tiny : V1Mode::balanced;
        V1Estimator counter(model, selected);
        auto value = counter.estimate(text);
        assert(value.family == family && value.mode == selected);
        assert(value.quality == "estimate" && value.method == "tocolo-light-v1");
        assert(value.tokens == tokens && counter.tokens(text) == tokens);
        assert(value.sampled_bytes == sampled && value.total_bytes == total);
        assert(value.sampled() == (sampled < total));

        // Exercise the trusted C ABI separately on known-valid fixture bytes.
        const auto id = tocolo_light_v1_resolve(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        tocolo_light_result trusted{};
        assert(tocolo_light_v1_estimate_valid_utf8(id, static_cast<int32_t>(selected),
            reinterpret_cast<const uint8_t *>(text.data()), text.size(), &trusted) == 0);
        assert(trusted.tokens == tokens && trusted.sampled_bytes == sampled);
        ++rows;
    }
    assert(data.eof() && rows >= 64);
    std::ifstream current(std::filesystem::path(argv[1]).parent_path() / "contract-v3.tsv");
    size_t vectors = 0, full_count, low, median, high, limit, cut, chat;
    while (current >> model >> mode >> hex >> repeat >> family >> tokens >> sampled >> total
                   >> full_count >> low >> median >> high >> limit >> cut >> chat) {
        const auto text = input_text(hex, repeat);
        const auto selected = mode == "fast" ? Mode::fast : mode == "tiny" ? Mode::tiny :
            mode == "balanced" ? Mode::balanced : mode == "full" ? Mode::full : Mode::selective;
        Estimator counter(model, selected);
        auto value = counter.estimate(text);
        assert(value.family == family && value.mode == selected && value.tokens == tokens);
        assert(value.sampled_bytes == sampled && value.total_bytes == total);
        assert(value.quality == "estimate" && value.method == "tocolo-light-v3");
        const auto id = tocolo_light_v3_resolve(
            reinterpret_cast<const uint8_t *>(model.data()), model.size());
        tocolo_light_result trusted{};
        assert(tocolo_light_v3_estimate_valid_utf8(id, static_cast<int32_t>(selected),
            reinterpret_cast<const uint8_t *>(text.data()), text.size(), &trusted) == 0);
        assert(trusted.tokens == tokens && trusted.sampled_bytes == sampled);
        assert(counter.tokens_batch(std::vector<std::string_view>{text}).at(0) == tokens);
        assert(counter.stream().push(text) == full_count && counter.prepare(text).tokens() == full_count);
        auto spread = tokens_range(text, selected);
        assert(spread.low == low && spread.median == median && spread.high == high);
        assert(counter.prefix_within_tokens(text, limit) == cut);
        assert(counter.chat_tokens(std::vector<Message>{{"user", text}}) == chat);
        ++vectors;
    }
    assert(current.eof() && vectors == 100);
    invalid([] { V1Estimator("unknown"); });
    invalid([] { V1Estimator("o200k", static_cast<V1Mode>(4)); });
    invalid([] { V1Estimator().tokens("\xff"); });
    invalid([] { Estimator("unknown"); });
    invalid([] { Estimator("o200k", static_cast<Mode>(5)); });
    invalid([] { Estimator().tokens("\xff"); });
    // Exercise default promoted Estimator universal default, shorthands, and loose for_model.
    Estimator univ;
    assert(univ.family() == "universal" && univ.mode() == Mode::selective);
    assert(univ.estimate("hello world").method == "tocolo-light-v3");
    assert(univ.tokens("hello world") >= 2);
    assert(Estimator("gpt").family() == "o200k");
    assert(Estimator("claude").family() == "claude-modern");
    assert(Estimator::for_model("gpt-6-2027").family() == "o200k");
    assert(Estimator::for_model("future-unknown").family() == "universal");
    Stream ust;
    assert(ust.push("hello world") >= 2);
    Stream rst = univ.resume("hello ", univ.prepare("hello ").tokens());
    uint64_t resumed = rst.push("world");
    assert(resumed + 1 >= ust.tokens() && ust.tokens() + 1 >= resumed);
    invalid([&] { univ.resume("hello", 0); });
    Fragment ufa("universal", "hello ");
    Fragment ufb("auto", "world");
    auto ujoined = ufa.join(ufb);
    assert(ujoined.tokens() == ust.tokens());
    assert(ujoined.averaged_tokens() >= 2 && ujoined.averaged_tokens() <= 11);
    Message msgs[] = {{"system", "Be concise."}, {"user", "hello world", "alice"}};
    assert(Estimator("gpt-4o").chat_tokens(msgs) ==
           10 + Estimator("gpt-4o").tokens("system") + Estimator("gpt-4o").tokens("Be concise.") +
           Estimator("gpt-4o").tokens("user") + Estimator("gpt-4o").tokens("hello world") +
           Estimator("gpt-4o").tokens("alice"));
    MediaEstimator m_gpt("gpt-6-astra");
    assert(m_gpt.profile() == "gpt-6" && m_gpt.image(2048, 2048, Detail::high).image == 3000);
    MediaEstimator m_gpt4o("gpt-4o");
    assert(m_gpt4o.profile() == "gpt-4o" && m_gpt4o.image(1024, 1024, Detail::high).image == 765);
    auto toh = Estimator("gpt-4o").tool_overhead();
    assert(toh.base == 12 && toh.per_tool == 8);
    Tool tools[] = {{"get_weather", "Get weather", "{\"type\":\"object\"}"}};
    assert(Estimator("gpt-4o").tools_tokens(tools) > 20);
    std::vector<Message> fit_msgs = {
        {"system", "Be concise."},
        {"user", "Old message one with extra words."},
        {"assistant", "Old reply one with extra words."},
        {"user", "Latest question."},
    };
    Message kept_pair[] = {fit_msgs[0], fit_msgs[3]};
    auto fp = Estimator("gpt-4o").fit_messages(fit_msgs, Estimator("gpt-4o").chat_tokens(kept_pair) + 1, 1);
    assert(fp.kept_leading == 1 && fp.dropped_count == 2 && fp.kept_count == 2);
    MediaEstimator m_gem("google/gemini-3-flash-preview");
    auto vid = m_gem.video(320, 176, 10000, Detail::auto_detail, true);
    assert(vid.video == 660 && vid.audio == 250 && vid.total() == 910);
    invalid([] { MediaEstimator("o200k"); });
    auto tr = tokens_range("hello world 中文🚀");
    assert(tr.low > 0 && tr.low <= tr.median && tr.median <= tr.high);
    auto cks = Estimator("gpt-4o").chunks("one two three four five six seven eight nine ten", 4, SplitBoundary::word);
    assert(cks.size() >= 2);
    auto ov_cks = Estimator("gpt-4o").chunks("one two three four five six seven eight nine ten", 4, SplitBoundary::word, 2);
    assert(ov_cks.size() > cks.size());
    std::string_view batch_in[] = {"hello world", "fn main() {}", ""};
    auto batch_out = Estimator("gpt-4o").tokens_batch(batch_in);
    assert(batch_out.size() == 3 && batch_out[0] == 2 && batch_out[2] == 0);
    std::vector<std::string> many_batch;
    for (int i = 0; i < 300; ++i)
        many_batch.push_back(i % 2 == 0 ? "short #" + std::to_string(i) : std::string(400, 'a') + std::to_string(i));
    auto many_out = Estimator("gpt-4o").tokens_batch(many_batch);
    assert(many_out.size() == many_batch.size());
    for (size_t i = 0; i < many_batch.size(); ++i)
        assert(many_out[i] == Estimator("gpt-4o").tokens(many_batch[i]));
    invalid([&] {
        std::string_view bad[] = {"ok", "\xff"};
        (void)Estimator("gpt-4o").tokens_batch(bad);
    });
    auto rbatch = tokens_range_batch(many_batch);
    assert(rbatch.size() == many_batch.size());
    for (size_t i = 0; i < many_batch.size(); ++i) {
        auto single = tokens_range(many_batch[i]);
        assert(rbatch[i].low == single.low && rbatch[i].median == single.median && rbatch[i].high == single.high);
    }
    invalid([&] {
        std::string_view bad[] = {"ok", "\xff"};
        (void)tokens_range_batch(bad);
    });
    invalid([&] { (void)Estimator("gpt-4o").fits("\xff\xfe", 100); });
    invalid([&] { (void)Estimator("gpt-4o").chunks("\xff\xfe", 0); });
    invalid([&] { (void)Estimator("gpt-4o").chunks("hello", 0, static_cast<SplitBoundary>(99)); });
    auto pfx_word = Estimator("gpt-4o").prefix_within_tokens("alpha beta gamma delta", 3, SplitBoundary::word);
    assert(pfx_word > 0 && pfx_word == Estimator("gpt-4o").truncate("alpha beta gamma delta", 3, SplitBoundary::word).size());
    auto fp_a = Estimator("gpt-4o").prepare("System prompt.\n");
    auto fp_c = Estimator("gpt-4o").prepare("\nSuffix.");
    assert(fp_a.splice("User turn.", fp_c) == Estimator("gpt-4o", Mode::full).tokens("System prompt.\nUser turn.\nSuffix."));
    // Wave 16: CRLF paragraph chunks, tight emoji budget, and media overflow
    std::string_view crlf = "First paragraph with several words here.\r\n\r\nSecond paragraph also has some text.\r\n\r\nThird paragraph ends here.";
    auto crlf_cks = Estimator("gpt-4o").chunks(crlf, 12, SplitBoundary::paragraph);
    assert(crlf_cks.size() == 3);
    auto emoji_cks = Estimator("gpt-4o").chunks("🚀😀🎉中文", 1, SplitBoundary::char_boundary);
    assert(emoji_cks.size() == 4);
    try {
        (void)m_gem.audio(UINT64_MAX, 1);
        assert(false && "expected overflow_error");
    } catch (const std::overflow_error &) {
    }
    // Wave 22: Fragment::join overflow throws overflow_error; cross-family splice throws invalid_argument
    try {
        Fragment big = Estimator("gpt-4o").prepare("a ");
        for (int i = 0; i < 70; ++i) big = big.join(big);
        assert(false && "expected Fragment::join overflow_error");
    } catch (const std::overflow_error &) {
    }
    invalid([&] {
        Fragment other = Estimator("claude-modern").prepare("hi");
        (void)fp_a.splice("mid", other);
    });
    // Single-pass input iterator returning lvalue const std::string& whose buffer mutates per increment
    {
        struct InputRange {
            std::istringstream &iss;
            std::istream_iterator<std::string> begin() const { return std::istream_iterator<std::string>(iss); }
            std::istream_iterator<std::string> end() const { return std::istream_iterator<std::string>(); }
        };
        std::istringstream iss1("alpha supercalifragilisticexpialidocious beta_long_token_1234567890 gamma");
        auto in_toks = Estimator("gpt-4o").tokens_batch(InputRange{iss1});
        assert(in_toks.size() == 4);
        assert(in_toks[0] == Estimator("gpt-4o").tokens("alpha"));
        assert(in_toks[1] == Estimator("gpt-4o").tokens("supercalifragilisticexpialidocious"));
        assert(in_toks[2] == Estimator("gpt-4o").tokens("beta_long_token_1234567890"));
        assert(in_toks[3] == Estimator("gpt-4o").tokens("gamma"));
        std::istringstream iss2("alpha supercalifragilisticexpialidocious gamma");
        auto in_rng = tokens_range_batch(InputRange{iss2});
        assert(in_rng.size() == 3 && in_rng[1].median == tokens_range("supercalifragilisticexpialidocious").median);
    }
    std::cout << "C and C++ OK · " << rows << " v1 and " << vectors << " v3 vectors + unified/chat/media checks\n";
}
