#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Grammar-as-a-drafter v1 (JSON): a byte-level JSON pushdown automaton plus a
// pure chain builder that derives the next template/forced text span from the
// committed history tail. Ported in spirit from Blood's JsonGrammar /
// GrammarDrafter (glimmer15-blood-src/src/grammar.blood), with the next key
// derived from automaton state + keys already emitted instead of static
// trigger rules (which shadowed each other in Blood).
//
// Everything here is pure text processing: no model/vocab dependency, so it is
// unit-testable standalone (tests/test-grammar-draft.cpp). Drafts produced
// from these chains are always verified by the target model, so a wrong chain
// costs acceptance only, never correctness.

enum common_json_grammar_state {
    COMMON_JSON_GRAMMAR_EXPECT_VALUE,        // root, after ':', after ',' in an array
    COMMON_JSON_GRAMMAR_EXPECT_VALUE_OR_END, // right after '[' (empty array allowed)
    COMMON_JSON_GRAMMAR_EXPECT_KEY_OR_END,   // right after '{' (empty object allowed)
    COMMON_JSON_GRAMMAR_EXPECT_KEY,          // after ',' in an object
    COMMON_JSON_GRAMMAR_EXPECT_COLON,        // after an object key string
    COMMON_JSON_GRAMMAR_EXPECT_COMMA_OR_END, // after a value inside a container
    COMMON_JSON_GRAMMAR_IN_STRING,
    COMMON_JSON_GRAMMAR_IN_NUMBER,
    COMMON_JSON_GRAMMAR_IN_LITERAL,          // true / false / null, partially consumed
    COMMON_JSON_GRAMMAR_COMPLETE,            // root value finished
};

// Byte-level JSON pushdown automaton. Container stack is capped at 64.
struct common_json_grammar {
    // root_object_only: the root value must be an object (json_object
    // response_format). Disable for schemas that allow arrays/scalars.
    explicit common_json_grammar(bool root_object_only = true);

    // Feed one byte. Returns false if the byte cannot extend a valid JSON
    // prefix; the automaton is then in an unspecified state and should be
    // discarded.
    bool step_byte(char c);

    // Feed a whole string; false on the first invalid byte.
    bool push(const std::string & text);

    // True if text could be appended without leaving valid-JSON-prefix land.
    // Does not mutate this automaton.
    bool accepts(const std::string & text) const;

    // The unique literal continuation when inside true/false/null
    // (e.g. "alse" after "...: f"), empty otherwise. This is the only
    // out-degree-1 continuation: ':' after a key is not forced once
    // whitespace variants count.
    std::string forced_suffix() const;

    common_json_grammar_state state() const { return state_; }
    size_t stack_depth() const { return stack_.size(); }
    bool complete() const { return state_ == COMMON_JSON_GRAMMAR_COMPLETE; }

    // inside a number that could legally end here (e.g. "3" but not "3.")
    bool number_complete() const {
        return state_ == COMMON_JSON_GRAMMAR_IN_NUMBER &&
               (number_phase_ == 1 || number_phase_ == 2 ||
                number_phase_ == 4 || number_phase_ == 7);
    }

    // Keys of the root object emitted so far, in emission order (decoded).
    const std::vector<std::string> & top_level_keys() const { return top_keys_; }

  private:
    bool start_value(char c);
    void after_value();
    bool close_container(char c);

    bool root_object_only_;
    bool started_ = false;
    common_json_grammar_state state_ = COMMON_JSON_GRAMMAR_EXPECT_VALUE;
    std::vector<char> stack_; // '{' / '['

    // string state
    bool        string_is_key_ = false;
    std::string string_buf_;
    bool        string_escape_ = false;
    int         unicode_left_  = 0;
    uint32_t    unicode_cp_    = 0;

    // literal state
    std::string literal_expected_;
    size_t      literal_pos_ = 0;

    // number state: 0 after '-', 1 int zero, 2 int digits, 3 after '.',
    // 4 frac digits, 5 after e/E, 6 after exp sign, 7 exp digits
    int number_phase_ = 0;

    std::vector<std::string> top_keys_;
};

struct common_grammar_draft_chain {
    std::string text;
    bool        forced = false; // literal continuation (out-degree-1 bytes)
};

// Derive at most one draft chain from the committed history tail.
//
//   keys:       retained schema keys, required first (see
//               common_json_schema_keys); may be empty
//   n_required: number of leading keys that are required
//   close:      allow drafting the closing '}' once all required keys are out
//   allow_opening: allow the opening chain when no JSON span is present yet
//               (the caller gates this to "generation just started" so a
//               reasoning preamble is not preempted by opening drafts)
//
// Chains, in priority order: forced literal suffix; opening {"k0": ;
// next key after ',' / '{'; closing }. Otherwise returns false and the caller
// falls through to the next speculative implementation.
bool common_grammar_draft_chain_for(const std::string & history_tail,
                                    const std::vector<std::string> & keys,
                                    int32_t n_required,
                                    bool close,
                                    common_grammar_draft_chain & out,
                                    bool allow_opening = true);
