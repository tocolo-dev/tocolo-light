#include "tocolo.hpp"
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

int main() {
    assert(tocolo::abi_version() == 2);
    if (const char* cache = std::getenv("TOCOLO_TEST_CACHE"); cache && *cache) {
        auto pair = tocolo::Counter::open("nlpai-lab/KURE-Reranker-nano", cache, true);
        auto result = pair.rerank_pair_json("서울 맛집", "한강 근처 식당을 알려 드릴게요.");
        assert(result.find("\"tokens\":12") != std::string::npos);
        assert(result == pair.count_json(R"({"op":"rerank_pair","query":"서울 맛집","document":"한강 근처 식당을 알려 드릴게요."})"));
    }
    auto models = tocolo::models_json();
    assert(models.find("gpt-4o") != std::string::npos);

    auto info = tocolo::model_info_json("gpt-4o");
    assert(info.find("o200k_base") != std::string::npos);

    auto c = tocolo::Counter::open("gpt-4o", nullptr, true);
    assert(c.text_tokens("hello world") == 2);
    assert(c.text_tokens("") == 0);

    for (const auto& doc : std::vector<std::string>{"hi", std::string("hi\0", 3) + "😀", "hi", ""}) {
        assert(c.recount_json(doc) == c.text_json(doc));
    }
    auto batch = c.text_batch({"", "hello world", "こんにちは"});
    assert(batch.size() == 3);
    assert(batch[0] == 0);
    assert(batch[1] == 2);
    assert(batch[2] > 0);

    assert(c.count_json(R"({"op":"fits","text":"hello world","budget":2})") == "true");
    assert(c.count_json(R"({"op":"fits","text":"hello world","budget":1})") == "false");
    assert(c.count_json(R"({"op":"token_spans","text":"hello world"})") == "[[0,5],[5,11]]");

    auto prof = c.count_json(
        R"({"op":"profile_request","request":{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}})"
    );
    assert(prof.find("\"sections\"") != std::string::npos);

    auto cmp = tocolo::compare_json(
        R"({"models":["gpt-4o","claude-opus-5-5"],"text":"hello world","sort_by_cost":true})"
    );
    assert(cmp.find("gpt-4o") != std::string::npos);

    auto s = c.stream();
    assert(s.push("hello") == 1);
    assert(s.push(" world") == 2);
    assert(s.tokens() == 2);
    assert(s.cost_with_input_json(1000).find("\"total_usd\"") != std::string::npos);
    assert(s.finish_json().find("\"tokens\":2") != std::string::npos);
    bool caught_double_finish = false;
    try {
        (void)s.finish_json();
    } catch (const tocolo::Error& e) {
        caught_double_finish = std::string(e.what()).find("already finished") != std::string::npos;
    }
    assert(caught_double_finish);
    s.reset();
    assert(s.tokens() == 0);
    const uint8_t emoji[] = {0xF0, 0x9F, 0x9A, 0x80};
    (void)s.push_bytes(emoji, 2);
    assert(s.push_bytes(emoji + 2, 2) >= 1);

    auto pool = tocolo::CounterPool::open(".");
    pool.preload_json(R"(["gpt-4o"])", true);
    assert(pool.len() == 0); // built-in models don't occupy external cache slots
    assert(!pool.evict("gpt-4o"));
    pool.clear();
    auto pc = pool.open_counter("gpt-4o", true);
    assert(pc.text_tokens("hello world") == 2);
    assert(pc.text_batch({}).empty());

    // Moved-from Counter must reject even empty text_batch calls.
    auto moved_target = std::move(pc);
    assert(moved_target.text_tokens("hello world") == 2);
    bool caught_closed = false;
    try {
        (void)pc.text_batch({});
    } catch (const tocolo::Error&) {
        caught_closed = true;
    }
    assert(caught_closed);

    // Embedded NUL bytes in C-string metadata parameters must be rejected.
    bool caught_nul = false;
    try {
        std::string bad_model("gpt-4o\0extra", 12);
        (void)tocolo::model_info_json(bad_model);
    } catch (const tocolo::Error&) {
        caught_nul = true;
    }
    assert(caught_nul);

    // Unknown model errors should extract the clean message (not raw JSON envelope).
    bool caught_unknown = false;
    try {
        (void)tocolo::model_info_json("nonexistent-cpp-model");
    } catch (const tocolo::Error& e) {
        std::string msg = e.what();
        assert(msg.find("{\"error\":") == std::string::npos);
        assert(!msg.empty());
        caught_unknown = true;
    }
    assert(caught_unknown);

    // Control characters escaped as \u0001 in error JSON must decode cleanly, and empty cache in compare must succeed.
    bool caught_ctrl = false;
    try {
        (void)tocolo::model_info_json(std::string("bad\x01model"));
    } catch (const tocolo::Error& e) {
        std::string msg = e.what();
        assert(msg.find('\x01') != std::string::npos);
        assert(msg.find("\\u0001") == std::string::npos);
        caught_ctrl = true;
    }
    assert(caught_ctrl);

    auto cmp_empty_cache = tocolo::compare_json(
        R"({"models":["gpt-4o"],"text":"hello world","cache":""})"
    );
    assert(cmp_empty_cache.find("\"tokens\":2") != std::string::npos);

    // Direct UTF-8 sampling, lazy stream feed, and model_info capabilities checks.
    auto direct_samp = c.estimate_sampled_json("hello world");
    assert(direct_samp.find("\"tokens\":2") != std::string::npos);
    auto direct_ctx = c.check_context_sampled_json("hello world", 0, false);
    assert(direct_ctx.find("\"provisional\":false") != std::string::npos);
    // Passing the JSON pointer as the third argument must not implicitly opt
    // into provisional mode and drop the caller's context window.
    const std::string limits = R"({"limits":{"context_window":1}})";
    auto strict_ctx = c.check_context_sampled_json("hello world", 0, false, limits.c_str());
    assert(strict_ctx.find("\"fits\":false") != std::string::npos);
    assert(c.check_context_sampled_json("hello world", 0, limits.c_str()) == strict_ctx);
    assert(c.check_context_sampled_json("hello world", 0, R"({"limits":{"context_window":1}})") == strict_ctx);
    assert(c.check_context_sampled_json("hello world", 0, 0) == direct_ctx);
    auto info_caps = tocolo::model_info_json("gpt-4o");
    assert(info_caps.find("\"capabilities\"") != std::string::npos);
    auto lazy_s = c.stream();
    lazy_s.feed("hello");
    const uint8_t sp_world[] = {' ', 'w', 'o', 'r', 'l', 'd'};
    lazy_s.feed_bytes(sp_world, sizeof(sp_world));
    assert(lazy_s.tokens() == 2);
    assert(lazy_s.stats_json().find("\"unit\":\"tokens\"") != std::string::npos);
    assert(lazy_s.finish_json().find("\"tokens\":2") != std::string::npos);
    lazy_s.close();

    // Wave 4 binary FFI fast-path tests.
    assert(c.fits("hello world", 2));
    assert(!c.fits("hello world", 1));
    assert(c.fits("", 0));
    assert(c.truncate("hello world", 1) == "hello");
    assert(c.truncate("hello world", 100) == "hello world");
    assert(c.truncate("", 5).empty());
    assert(c.text_tokens_with_special("hello <|endoftext|> world", tocolo::SpecialTokens::AllowAll) == 4);
    assert(c.text_tokens_with_special("hello <|endoftext|> world", tocolo::SpecialTokens::OrdinaryOnly) > 4);
    auto cpp_spans = c.token_spans("hello world");
    assert(cpp_spans.size() == 2 && cpp_spans[0].start == 0 && cpp_spans[0].end == 5 && cpp_spans[1].start == 5 && cpp_spans[1].end == 11);
    assert(c.token_spans("").empty());
    const std::string source = "hello world";
    assert(c.truncate(source, 1).data() == source.data());
    auto cpp_chunks = c.chunks(source, 1);
    assert(cpp_chunks.size() == 2 && cpp_chunks[0] == "hello" && cpp_chunks[1] == " world");
    assert(cpp_chunks[0].data() == source.data() && cpp_chunks[1].data() == source.data() + 5);
    assert(c.chunks("", 5).empty());
    auto cpp_chunk_meta = c.chunk_with("one two three four five six", 3, 1, tocolo::ChunkBoundary::Sentence);
    assert(cpp_chunk_meta.size() >= 2 && cpp_chunk_meta[0].tokens <= 3 && cpp_chunk_meta[0].start_byte == 0);
    auto cnt_s = c.stream();
    auto sc0 = cnt_s.counters();
    assert(sc0.total_bytes == 0 && sc0.chunk_count == 0);
    cnt_s.feed("hello");
    cnt_s.feed(" world");
    auto sc1 = cnt_s.counters();
    assert(sc1.total_bytes == 11 && sc1.chunk_count == 2);
    cnt_s.close();
    auto cmp_txt = tocolo::compare_text_json("hello world", R"({"models":["gpt-4o","claude-opus-5-5"],"sort_by_cost":true})");
    assert(cmp_txt.find("gpt-4o") != std::string::npos);
    auto pcmp_txt = pool.compare_text_json("hello world", R"({"models":["gpt-4o","claude-opus-5-5"],"sort_by_cost":true})");
    assert(pcmp_txt.find("gpt-4o") != std::string::npos);

    // Deep Audit Wave 4 regressions: is_open(), CounterPool::is_empty(), zero-length null normalization.
    assert(c.is_open());
    assert(s.is_open());
    assert(pool.is_open());
    assert(pool.is_empty());
    s.close();
    assert(!s.is_open());
    c.close();
    assert(!c.is_open());
    pool.close();
    assert(!pool.is_open());
    assert(!pc.is_open());

    std::cout << "C++17 native binding passed\n";
    return 0;
}
