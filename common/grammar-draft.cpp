#include "grammar-draft.h"

#include <algorithm>

namespace {

bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out += (char) cp;
    } else if (cp < 0x800) {
        out += (char) (0xC0 | (cp >> 6));
        out += (char) (0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char) (0xE0 | (cp >> 12));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    } else {
        out += (char) (0xF0 | (cp >> 18));
        out += (char) (0x80 | ((cp >> 12) & 0x3F));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    }
}

std::string json_escape_key(const std::string & key) {
    std::string out;
    for (char c : key) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if ((unsigned char) c < 0x20) {
                    const char * hex = "0123456789abcdef";
                    out += "\\u00";
                    out += hex[((unsigned char) c) >> 4];
                    out += hex[((unsigned char) c) & 0xF];
                } else {
                    out += c;
                }
        }
    }
    return out;
}

constexpr size_t kMaxDepth = 64;

} // namespace

common_json_grammar::common_json_grammar(bool root_object_only)
    : root_object_only_(root_object_only) {}

void common_json_grammar::after_value() {
    state_ = stack_.empty() ? COMMON_JSON_GRAMMAR_COMPLETE
                            : COMMON_JSON_GRAMMAR_EXPECT_COMMA_OR_END;
}

bool common_json_grammar::close_container(char c) {
    if (stack_.empty()) {
        return false;
    }
    const char open = stack_.back();
    if ((open == '{' && c != '}') || (open == '[' && c != ']')) {
        return false;
    }
    stack_.pop_back();
    after_value();
    return true;
}

bool common_json_grammar::start_value(char c) {
    if (!started_) {
        if (root_object_only_ && c != '{') {
            return false;
        }
        started_ = true;
    }

    switch (c) {
        case '{':
        case '[': {
            if (stack_.size() >= kMaxDepth) {
                return false;
            }
            stack_.push_back(c);
            state_ = c == '{' ? COMMON_JSON_GRAMMAR_EXPECT_KEY_OR_END
                              : COMMON_JSON_GRAMMAR_EXPECT_VALUE_OR_END;
            return true;
        }
        case '"':
            string_is_key_ = false;
            string_buf_.clear();
            string_escape_ = false;
            unicode_left_  = 0;
            state_ = COMMON_JSON_GRAMMAR_IN_STRING;
            return true;
        case 't':
            literal_expected_ = "true";
            literal_pos_ = 1;
            state_ = COMMON_JSON_GRAMMAR_IN_LITERAL;
            return true;
        case 'f':
            literal_expected_ = "false";
            literal_pos_ = 1;
            state_ = COMMON_JSON_GRAMMAR_IN_LITERAL;
            return true;
        case 'n':
            literal_expected_ = "null";
            literal_pos_ = 1;
            state_ = COMMON_JSON_GRAMMAR_IN_LITERAL;
            return true;
        case '-':
            number_phase_ = 0;
            state_ = COMMON_JSON_GRAMMAR_IN_NUMBER;
            return true;
        default:
            if (is_digit(c)) {
                number_phase_ = c == '0' ? 1 : 2;
                state_ = COMMON_JSON_GRAMMAR_IN_NUMBER;
                return true;
            }
            return false;
    }
}

bool common_json_grammar::step_byte(char c) {
    switch (state_) {
        case COMMON_JSON_GRAMMAR_COMPLETE:
            return is_ws(c);

        case COMMON_JSON_GRAMMAR_EXPECT_VALUE:
            if (is_ws(c)) return true;
            return start_value(c);

        case COMMON_JSON_GRAMMAR_EXPECT_VALUE_OR_END:
            if (is_ws(c)) return true;
            if (c == ']') return close_container(c);
            return start_value(c);

        case COMMON_JSON_GRAMMAR_EXPECT_KEY_OR_END:
            if (is_ws(c)) return true;
            if (c == '}') return close_container(c);
            if (c == '"') {
                string_is_key_ = true;
                string_buf_.clear();
                string_escape_ = false;
                unicode_left_  = 0;
                state_ = COMMON_JSON_GRAMMAR_IN_STRING;
                return true;
            }
            return false;

        case COMMON_JSON_GRAMMAR_EXPECT_KEY:
            if (is_ws(c)) return true;
            if (c == '"') {
                string_is_key_ = true;
                string_buf_.clear();
                string_escape_ = false;
                unicode_left_  = 0;
                state_ = COMMON_JSON_GRAMMAR_IN_STRING;
                return true;
            }
            return false;

        case COMMON_JSON_GRAMMAR_EXPECT_COLON:
            if (is_ws(c)) return true;
            if (c == ':') {
                state_ = COMMON_JSON_GRAMMAR_EXPECT_VALUE;
                return true;
            }
            return false;

        case COMMON_JSON_GRAMMAR_EXPECT_COMMA_OR_END:
            if (is_ws(c)) return true;
            if (c == ',') {
                if (stack_.empty()) return false;
                state_ = stack_.back() == '{' ? COMMON_JSON_GRAMMAR_EXPECT_KEY
                                              : COMMON_JSON_GRAMMAR_EXPECT_VALUE;
                return true;
            }
            if (c == '}' || c == ']') {
                return close_container(c);
            }
            return false;

        case COMMON_JSON_GRAMMAR_IN_STRING: {
            if (unicode_left_ > 0) {
                const int v = hex_val(c);
                if (v < 0) return false;
                unicode_cp_ = (unicode_cp_ << 4) | (uint32_t) v;
                if (--unicode_left_ == 0) {
                    append_utf8(string_buf_, unicode_cp_);
                }
                return true;
            }
            if (string_escape_) {
                string_escape_ = false;
                switch (c) {
                    case '"':  string_buf_ += '"';  return true;
                    case '\\': string_buf_ += '\\'; return true;
                    case '/':  string_buf_ += '/';  return true;
                    case 'b':  string_buf_ += '\b'; return true;
                    case 'f':  string_buf_ += '\f'; return true;
                    case 'n':  string_buf_ += '\n'; return true;
                    case 'r':  string_buf_ += '\r'; return true;
                    case 't':  string_buf_ += '\t'; return true;
                    case 'u':
                        unicode_left_ = 4;
                        unicode_cp_   = 0;
                        return true;
                    default:
                        return false;
                }
            }
            if (c == '\\') {
                string_escape_ = true;
                return true;
            }
            if (c == '"') {
                if (string_is_key_) {
                    if (stack_.size() == 1 && stack_.back() == '{') {
                        top_keys_.push_back(string_buf_);
                    }
                    state_ = COMMON_JSON_GRAMMAR_EXPECT_COLON;
                } else {
                    after_value();
                }
                return true;
            }
            if ((unsigned char) c < 0x20) {
                return false; // raw control byte in string
            }
            string_buf_ += c;
            return true;
        }

        case COMMON_JSON_GRAMMAR_IN_LITERAL:
            if (literal_pos_ >= literal_expected_.size() ||
                c != literal_expected_[literal_pos_]) {
                return false;
            }
            if (++literal_pos_ == literal_expected_.size()) {
                after_value();
            }
            return true;

        case COMMON_JSON_GRAMMAR_IN_NUMBER: {
            switch (number_phase_) {
                case 0: // after '-'
                    if (!is_digit(c)) return false;
                    number_phase_ = c == '0' ? 1 : 2;
                    return true;
                case 1: // int zero
                    if (c == '.') { number_phase_ = 3; return true; }
                    if (c == 'e' || c == 'E') { number_phase_ = 5; return true; }
                    break;
                case 2: // int digits
                    if (is_digit(c)) return true;
                    if (c == '.') { number_phase_ = 3; return true; }
                    if (c == 'e' || c == 'E') { number_phase_ = 5; return true; }
                    break;
                case 3: // after '.'
                    if (!is_digit(c)) return false;
                    number_phase_ = 4;
                    return true;
                case 4: // frac digits
                    if (is_digit(c)) return true;
                    if (c == 'e' || c == 'E') { number_phase_ = 5; return true; }
                    break;
                case 5: // after e/E
                    if (c == '+' || c == '-') { number_phase_ = 6; return true; }
                    if (is_digit(c)) { number_phase_ = 7; return true; }
                    return false;
                case 6: // after exp sign
                    if (!is_digit(c)) return false;
                    number_phase_ = 7;
                    return true;
                case 7: // exp digits
                    if (is_digit(c)) return true;
                    break;
                default:
                    return false;
            }
            // delimiter: only valid from a complete-number phase (1/2/4/7,
            // the only phases that reach here)
            if (is_ws(c) || c == ',' || c == '}' || c == ']') {
                after_value();
                return step_byte(c);
            }
            return false;
        }
    }
    return false;
}

bool common_json_grammar::push(const std::string & text) {
    for (char c : text) {
        if (!step_byte(c)) {
            return false;
        }
    }
    return true;
}

bool common_json_grammar::accepts(const std::string & text) const {
    common_json_grammar copy = *this;
    return copy.push(text);
}

std::string common_json_grammar::forced_suffix() const {
    if (state_ != COMMON_JSON_GRAMMAR_IN_LITERAL) {
        return std::string();
    }
    return literal_expected_.substr(literal_pos_);
}

bool common_grammar_draft_chain_for(const std::string & history_tail,
                                    const std::vector<std::string> & keys,
                                    int32_t n_required,
                                    bool close,
                                    common_grammar_draft_chain & out,
                                    bool allow_opening) {
    out = common_grammar_draft_chain{};

    // Find the JSON span: candidate '{' starts at a boundary (start of tail,
    // after a newline, or after a code fence), latest first so a
    // prompt-embedded example loses to the real span. The boundary rule also
    // keeps nested '{' (preceded by ':', ',', '[', or indentation) from
    // being mistaken for the root.
    bool saw_complete_span = false;
    for (size_t i = history_tail.size(); i-- > 0;) {
        if (history_tail[i] != '{') {
            continue;
        }
        if (i > 0 && history_tail[i - 1] != '\n' && history_tail[i - 1] != '\r' &&
            history_tail[i - 1] != '`') {
            continue;
        }

        common_json_grammar grammar(/* root_object_only = */ true);
        if (!grammar.push(history_tail.substr(i))) {
            continue;
        }
        if (grammar.complete()) {
            // A finished object: keep scanning earlier candidates (this may
            // be a nested object inside the real, still-open root), but if
            // nothing open is found, do not draft a fresh opening chain.
            saw_complete_span = true;
            continue;
        }

        // Forced literal continuation, any depth.
        const std::string forced = grammar.forced_suffix();
        if (!forced.empty()) {
            out.text   = forced;
            out.forced = true;
            return true;
        }

        if (grammar.stack_depth() != 1) {
            return false; // nested spans get forced-literal drafting only (v1)
        }

        const auto & emitted = grammar.top_level_keys();
        auto was_emitted = [&](const std::string & key) {
            return std::find(emitted.begin(), emitted.end(), key) != emitted.end();
        };

        const std::string * next_key = nullptr;
        for (const auto & key : keys) {
            if (!was_emitted(key)) {
                next_key = &key;
                break;
            }
        }

        bool all_required_emitted = true;
        const int32_t n_req = std::min<int32_t>(std::max<int32_t>(n_required, 0),
                                                (int32_t) keys.size());
        for (int32_t k = 0; k < n_req; ++k) {
            if (!was_emitted(keys[k])) {
                all_required_emitted = false;
                break;
            }
        }

        // Pretty-print style detection: Glimmer (and most chat models) emit
        // "{\n  \"key\": ...,\n  \"key2\": ...\n}" — compact chains get
        // rejected at the first whitespace token (measured 33% acceptance,
        // wall-negative). Mirror the observed style instead.
        const std::string span = history_tail.substr(i);
        std::string indent;
        bool pretty = false;
        {
            const size_t nl = span.find("\n");
            if (nl != std::string::npos) {
                size_t j = nl + 1;
                while (j < span.size() && span[j] == ' ') { ++j; }
                if (j > nl + 1 && j < span.size() && span[j] == '"') {
                    pretty = true;
                    indent = span.substr(nl + 1, j - nl - 1);
                }
            }
        }
        const bool tail_is_ws = !history_tail.empty() && is_ws(history_tail.back());

        switch (grammar.state()) {
            case COMMON_JSON_GRAMMAR_EXPECT_KEY:
                // after ',': state-derived next key (anti-shadowing)
                if (next_key != nullptr) {
                    out.text = pretty && !tail_is_ws
                        ? "\n" + indent + "\"" + json_escape_key(*next_key) + "\": "
                        : " \"" + json_escape_key(*next_key) + "\": ";
                    return true;
                }
                return false;
            case COMMON_JSON_GRAMMAR_EXPECT_KEY_OR_END:
                if (next_key != nullptr) {
                    out.text = pretty && !tail_is_ws
                        ? "\n" + indent + "\"" + json_escape_key(*next_key) + "\": "
                        : "\"" + json_escape_key(*next_key) + "\": ";
                    return true;
                }
                if (close && all_required_emitted) {
                    out.text = pretty && !tail_is_ws ? "\n}" : "}";
                    return true;
                }
                return false;
            case COMMON_JSON_GRAMMAR_EXPECT_COMMA_OR_END:
            case COMMON_JSON_GRAMMAR_IN_NUMBER: // unterminated but complete number value
                if (close && all_required_emitted &&
                    (grammar.state() != COMMON_JSON_GRAMMAR_IN_NUMBER || grammar.number_complete())) {
                    out.text = pretty && !tail_is_ws ? "\n}" : "}";
                    return true;
                }
                return false;
            default:
                return false;
        }
    }

    // No open JSON span. Opening chain, only when generation just started
    // (caller-gated) and no finished object already sits in the tail.
    if (!allow_opening || saw_complete_span || keys.empty()) {
        return false;
    }

    // The model may have already emitted the opening brace without a
    // boundary before it (e.g. right after a generation prompt); then only
    // the first key is missing.
    size_t end = history_tail.size();
    while (end > 0 && is_ws(history_tail[end - 1])) {
        --end;
    }
    if (end > 0 && history_tail[end - 1] == '{') {
        out.text = "\"" + json_escape_key(keys[0]) + "\": ";
    } else {
        out.text = "{\"" + json_escape_key(keys[0]) + "\": ";
    }
    return true;
}
