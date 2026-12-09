#include "../bindings/cpp/lexcount.hpp"
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main() {
    assert(lexcount::abi_version() == 2);
    auto models = lexcount::models_json();
    assert(models.find("gpt-4o") != std::string::npos);

    auto info = lexcount::model_info_json("gpt-4o");
    assert(info.find("o200k_base") != std::string::npos);

    auto c = lexcount::Counter::open("gpt-4o", nullptr, true);
    assert(c.text_tokens("hello world") == 2);
    assert(c.text_tokens("") == 0);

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

    auto cmp = lexcount::compare_json(
        R"({"models":["gpt-4o","claude-opus-5-5"],"text":"hello world","sort_by_cost":true})"
    );
    assert(cmp.find("gpt-4o") != std::string::npos);

    auto s = c.stream();
    assert(s.push("hello") == 1);
    assert(s.push(" world") == 2);
    assert(s.tokens() == 2);
    assert(s.finish_json().find("\"tokens\":2") != std::string::npos);

    auto pool = lexcount::CounterPool::open(".");
    auto pc = pool.open_counter("gpt-4o", true);
    assert(pc.text_tokens("hello world") == 2);
    assert(pc.text_batch({}).empty());

    // Moved-from Counter must reject even empty text_batch calls.
    auto moved_target = std::move(pc);
    assert(moved_target.text_tokens("hello world") == 2);
    bool caught_closed = false;
    try {
        (void)pc.text_batch({});
    } catch (const lexcount::Error&) {
        caught_closed = true;
    }
    assert(caught_closed);

    // Embedded NUL bytes in C-string metadata parameters must be rejected.
    bool caught_nul = false;
    try {
        std::string bad_model("gpt-4o\0extra", 12);
        (void)lexcount::model_info_json(bad_model);
    } catch (const lexcount::Error&) {
        caught_nul = true;
    }
    assert(caught_nul);

    std::cout << "C++17 native binding passed\n";
    return 0;
}
