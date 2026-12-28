#ifdef NDEBUG
#undef NDEBUG
#endif

#include "grammar-draft.h"
#include "json-schema-to-grammar.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

static void test_automaton() {
    // valid nested object
    {
        common_json_grammar g;
        assert(g.push("{\"a\": {\"b\": [1, 2.5e3, true, null, \"x\\u0041\"]}, \"c\": -0.5}"));
        assert(g.complete());
        assert(g.stack_depth() == 0);
        assert(g.top_level_keys() == std::vector<std::string>({"a", "c"}));
    }
    // trailing comma rejected
    {
        common_json_grammar g;
        assert(!g.push("{\"a\": 1,}"));
    }
    // root array rejected when root_object_only, accepted otherwise
    {
        common_json_grammar g;
        assert(!g.push("[1, 2]"));
        common_json_grammar g2(/* root_object_only = */ false);
        assert(g2.push("[1, {\"a\": false}]"));
        assert(g2.complete());
    }
    // malformed literal rejected
    {
        common_json_grammar g;
        assert(!g.push("{\"a\": truX}"));
        common_json_grammar g2;
        assert(!g2.push("{\"a\": nul}"));
    }
    // partial literal -> forced suffix
    {
        common_json_grammar g;
        assert(g.push("{\"flag\": f"));
        assert(g.forced_suffix() == "alse");
        assert(g.accepts("alse}"));
        assert(!g.accepts("alsx"));
        // accepts() must not mutate
        assert(g.forced_suffix() == "alse");
        assert(g.push("alse}"));
        assert(g.complete());
    }
    // numbers: leading zero / bare fraction rejected, delimiters finalize
    {
        common_json_grammar g;
        assert(!g.push("{\"a\": 01}"));
        common_json_grammar g2;
        assert(!g2.push("{\"a\": 1.}"));
        common_json_grammar g3;
        assert(g3.push("{\"a\": 12"));
        assert(g3.state() == COMMON_JSON_GRAMMAR_IN_NUMBER);
        assert(g3.push("}"));
        assert(g3.complete());
    }
    // strings: escapes, raw control byte rejected, key decoding
    {
        common_json_grammar g;
        assert(g.push("{\"a\\\"b\": \"x\\n\\u00e9\"}"));
        assert(g.complete());
        assert(g.top_level_keys() == std::vector<std::string>({"a\"b"}));
        common_json_grammar g2;
        assert(!g2.push("{\"a\": \"x\ny\"}"));
        common_json_grammar g3;
        assert(!g3.push("{\"a\": \"x\\q\"}"));
    }
    // mismatched close rejected; depth cap enforced
    {
        common_json_grammar g;
        assert(!g.push("{\"a\": [1}]"));
        common_json_grammar g2;
        std::string deep = "{\"a\": ";
        for (int i = 0; i < 70; ++i) deep += "[";
        assert(!g2.push(deep));
    }
    // empty containers
    {
        common_json_grammar g;
        assert(g.push("{\"a\": [], \"b\": {}}"));
        assert(g.complete());
    }
    printf("test_automaton: ok\n");
}

static bool chain(const std::string & history,
                  const std::vector<std::string> & keys,
                  int32_t n_required,
                  bool close,
                  common_grammar_draft_chain & out,
                  bool allow_opening = true) {
    return common_grammar_draft_chain_for(history, keys, n_required, close, out, allow_opening);
}

static void test_chain() {
    const std::vector<std::string> keys = {"answer", "score"};
    common_grammar_draft_chain out;

    // opening: empty history + keys
    assert(chain("", keys, 2, true, out));
    assert(out.text == "{\"answer\": " && !out.forced);

    // opening after a generation prompt / code fence
    assert(chain("Respond with JSON.\n", keys, 2, true, out));
    assert(out.text == "{\"answer\": ");
    assert(chain("```json\n", keys, 2, true, out));
    assert(out.text == "{\"answer\": ");

    // opening suppressed when generation is past the start (reasoning etc.)
    assert(!chain("Let me think about this problem first", keys, 2, true, out,
                  /* allow_opening = */ false));

    // brace already emitted without a boundary: only the key is missing
    assert(chain("assistant{", keys, 2, true, out));
    assert(out.text == "\"answer\": ");

    // right after '{' at a boundary
    assert(chain("\n{", keys, 2, true, out));
    assert(out.text == "\"answer\": ");

    // next key after ',': derived from emitted keys (anti-shadowing case:
    // a static ", -> next" trigger rule could only ever name one key)
    assert(chain("{\"answer\": \"x\",", keys, 2, true, out));
    assert(out.text == " \"score\": " && !out.forced);
    assert(chain("{\"score\": 3,", keys, 2, true, out));
    assert(out.text == " \"answer\": ");

    // forced literal, marked forced
    assert(chain("{\"flag\": f", keys, 2, true, out));
    assert(out.text == "alse" && out.forced);
    assert(chain("{\"answer\": \"x\", \"score\": n", keys, 2, true, out));
    assert(out.text == "ull" && out.forced);

    // close once all required keys are emitted
    assert(chain("{\"answer\": \"x\", \"score\": 3", keys, 2, true, out));
    assert(out.text == "}");
    // ... but not when close is disabled
    assert(!chain("{\"answer\": \"x\", \"score\": 3", keys, 2, false, out));
    // ... and not while a required key is still missing
    assert(!chain("{\"answer\": \"x\"", keys, 2, true, out));
    // optional keys remaining do not block the close chain
    assert(chain("{\"answer\": \"x\"", keys, 1, true, out));
    assert(out.text == "}");

    // inside a string value: no chain
    assert(!chain("{\"answer\": \"hel", keys, 2, true, out));
    // expecting a value: no chain
    assert(!chain("{\"answer\": ", keys, 2, true, out));
    // complete JSON: no chain (and no fresh opening)
    assert(!chain("{\"answer\": \"x\", \"score\": 3}", keys, 2, true, out));

    // prompt-embedded example before the real span: latest valid span wins
    assert(chain("Example:\n{\"answer\": \"y\", \"score\": 1}\n{\"answer\": \"x\",",
                 keys, 2, true, out));
    assert(out.text == " \"score\": ");

    // nested object value: next-key logic stays at depth 1; closing the
    // nested object does not produce a root close chain mid-value
    assert(!chain("{\"answer\": {\"inner\": 1}", keys, 2, true, out));
    assert(chain("{\"answer\": {\"inner\": 1},", keys, 2, true, out));
    assert(out.text == " \"score\": ");
    // forced literal inside a nested span still fires
    assert(chain("{\"answer\": {\"inner\": t", keys, 2, true, out));
    assert(out.text == "rue" && out.forced);

    // no keys: forced literal still works, template chains do not
    assert(chain("{\"flag\": t", {}, 0, true, out));
    assert(out.text == "rue" && out.forced);
    assert(!chain("", {}, 0, true, out));
    assert(!chain("{\"a\": 1,", {}, 0, true, out));

    // keys needing JSON escaping
    assert(chain("", {"we\"ird"}, 1, true, out));
    assert(out.text == "{\"we\\\"ird\": ");

    printf("test_chain: ok\n");
}

static void test_schema_keys() {
    std::vector<std::string> keys;
    int32_t n_required = -1;

    // required first (in required order), then remaining properties, dedup
    auto schema = nlohmann::ordered_json::parse(R"({
        "type": "object",
        "properties": {"score": {"type": "number"}, "answer": {"type": "string"},
                       "note": {"type": "string"}},
        "required": ["answer", "score", "answer"]
    })");
    common_json_schema_keys(schema, keys, n_required);
    assert(keys == std::vector<std::string>({"answer", "score", "note"}));
    assert(n_required == 2);

    // required key missing from properties is still retained
    schema = nlohmann::ordered_json::parse(R"({
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["b"]
    })");
    common_json_schema_keys(schema, keys, n_required);
    assert(keys == std::vector<std::string>({"b", "a"}));
    assert(n_required == 1);

    // no properties / not an object schema: no keys
    schema = nlohmann::ordered_json::parse(R"({"type": "array", "items": {"type": "string"}})");
    common_json_schema_keys(schema, keys, n_required);
    assert(keys.empty() && n_required == 0);

    schema = nlohmann::ordered_json::parse(R"({})");
    common_json_schema_keys(schema, keys, n_required);
    assert(keys.empty() && n_required == 0);

    printf("test_schema_keys: ok\n");
}

int main() {
    test_automaton();
    test_chain();
    test_schema_keys();
    printf("test-grammar-draft: all ok\n");
    return 0;
}
