#include "nemochonk/tokenizer_tekken.hpp"
#include "tekken_unicode_table.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace nemochonk {

namespace {

std::string base64_decode(const std::string & in) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        int8_t d = T[c];
        if (d == -1) {
            if (c == '=') break;
            continue;
        }
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return out;
}

// Lightweight UTF-8 decoder
size_t decode_utf8(const std::string & s, size_t pos, uint32_t & cp) {
    unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) {
        cp = c0;
        return 1;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
        return 2;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        cp = ((c0 & 0x0Fu) << 12) |
             ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        cp = ((c0 & 0x07u) << 18) |
             ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
             ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
        return 4;
    }
    cp = c0;
    return 1;
}

// Compact Unicode category classification covering ASCII, Latin, Greek, Cyrillic,
// CJK, Kana, Hangul, Combining Marks (M), Numbers (N), and Whitespace.
enum CharClass : uint8_t {
    CC_OTHER = 0,
    CC_LU_LT,  // Uppercase / Titlecase letter
    CC_LL,     // Lowercase letter
    CC_LM_LO,  // Modifier / Other letter (CJK, Kana, Hangul, Arabic, Hebrew, etc.)
    CC_MARK,   // Combining marks (\p{M})
    CC_NUM,    // Numbers (\p{N})
    CC_WS,     // Whitespace (\s, excluding \r\n handled separately)
    CC_NL,     // \r or \n
};

CharClass classify_cp(uint32_t cp) {
    // ASCII fast path
    if (cp < 0x80) {
        if (cp == '\r' || cp == '\n') return CC_NL;
        if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') return CC_WS;
        if (cp >= '0' && cp <= '9') return CC_NUM;
        if (cp >= 'A' && cp <= 'Z') return CC_LU_LT;
        if (cp >= 'a' && cp <= 'z') return CC_LL;
        return CC_OTHER;
    }

    // Binary search generated Unicode 16.0 / tiktoken category table
    size_t lo = 0;
    size_t hi = sizeof(detail::kTekkenUnicodeRanges) / sizeof(detail::kTekkenUnicodeRanges[0]);
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const auto & r = detail::kTekkenUnicodeRanges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            if (r.kind == 8) return ((cp - r.lo) & 1u) == 0 ? CC_LU_LT : CC_LL;
            if (r.kind == 9) return ((cp - r.lo) & 1u) == 0 ? CC_LL : CC_LU_LT;
            return static_cast<CharClass>(r.kind);
        }
    }
    return CC_OTHER;
}

inline bool is_letter(CharClass c) { return c == CC_LU_LT || c == CC_LL || c == CC_LM_LO; }
inline bool is_upper_set(CharClass c) { return c == CC_LU_LT || c == CC_LM_LO || c == CC_MARK; }
inline bool is_lower_set(CharClass c) { return c == CC_LL || c == CC_LM_LO || c == CC_MARK; }
inline bool is_ws_any(CharClass c) { return c == CC_WS || c == CC_NL; }

// Fast targeted JSON string parser for tekken.json
bool skip_ws(const std::string & s, size_t & p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    return p < s.size();
}

bool read_json_string(const std::string & s, size_t & p, std::string & out) {
    if (!skip_ws(s, p) || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= s.size()) return false;
            char e = s[p++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > s.size()) return false;
                    uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        unsigned char h = static_cast<unsigned char>(s[p++]);
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool read_json_int(const std::string & s, size_t & p, int64_t & out) {
    if (!skip_ws(s, p)) return false;
    bool neg = false;
    if (s[p] == '-') { neg = true; ++p; }
    if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
    int64_t v = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
        v = v * 10 + (s[p++] - '0');
    }
    out = neg ? -v : v;
    return true;
}

bool skip_json_value(const std::string & s, size_t & p) {
    if (!skip_ws(s, p)) return false;
    char c = s[p];
    if (c == '"') {
        std::string tmp;
        return read_json_string(s, p, tmp);
    }
    if (c == '{' || c == '[') {
        char open = c, close = (c == '{') ? '}' : ']';
        int depth = 1;
        ++p;
        while (p < s.size() && depth > 0) {
            if (s[p] == '"') {
                std::string tmp;
                if (!read_json_string(s, p, tmp)) return false;
            } else {
                if (s[p] == open) ++depth;
                else if (s[p] == close) --depth;
                ++p;
            }
        }
        return depth == 0;
    }
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
           s[p] != ' ' && s[p] != '\t' && s[p] != '\r' && s[p] != '\n') {
        ++p;
    }
    return true;
}

} // namespace

bool TekkenTokenizer::load(const std::string & tekken_json_path, std::string & err) {
    std::ifstream ifs(tekken_json_path, std::ios::binary);
    if (!ifs) {
        err = "Failed to open " + tekken_json_path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();

    id_to_bytes_.assign(vocab_size_, std::string());
    is_control_.assign(vocab_size_, 0);
    bytes_to_rank_.clear();
    bytes_to_rank_.reserve(vocab_size_);

    // Streaming parse of top-level keys: "config", "vocab", "special_tokens"
    size_t p = 0;
    if (!skip_ws(text, p) || text[p] != '{') {
        err = "Invalid tekken.json root";
        return false;
    }
    ++p;

    while (skip_ws(text, p) && text[p] != '}') {
        std::string key;
        if (!read_json_string(text, p, key)) { err = "Bad key in tekken.json"; return false; }
        if (!skip_ws(text, p) || text[p] != ':') { err = "Expected ':' in tekken.json"; return false; }
        ++p;

        if (key == "config") {
            size_t start = p;
            if (!skip_json_value(text, p)) { err = "Bad config in tekken.json"; return false; }
            Json cfg;
            if (Json::parse(text.substr(start, p - start), cfg) && cfg.is_object()) {
                if (auto * v = cfg.find("default_vocab_size")) vocab_size_ = static_cast<int32_t>(v->as_int(262144));
                if (auto * v = cfg.find("default_num_special_tokens")) num_special_ = static_cast<int32_t>(v->as_int(1000));
                id_to_bytes_.resize(vocab_size_);
                is_control_.resize(vocab_size_, 0);
            }
        } else if (key == "vocab") {
            if (!skip_ws(text, p) || text[p] != '[') { err = "Expected '[' for vocab"; return false; }
            ++p;
            while (skip_ws(text, p) && text[p] != ']') {
                if (text[p] != '{') { err = "Expected '{' in vocab entry"; return false; }
                ++p;
                int64_t rank = -1;
                std::string b64;
                while (skip_ws(text, p) && text[p] != '}') {
                    std::string ek;
                    if (!read_json_string(text, p, ek)) return false;
                    if (!skip_ws(text, p) || text[p] != ':') return false;
                    ++p;
                    if (ek == "rank") {
                        if (!read_json_int(text, p, rank)) return false;
                    } else if (ek == "token_bytes") {
                        if (!read_json_string(text, p, b64)) return false;
                    } else {
                        if (!skip_json_value(text, p)) return false;
                    }
                    if (skip_ws(text, p) && text[p] == ',') ++p;
                }
                if (p < text.size() && text[p] == '}') ++p;
                if (rank >= 0) {
                    const int32_t tid = num_special_ + static_cast<int32_t>(rank);
                    if (tid >= 0 && tid < vocab_size_) {
                        std::string raw = base64_decode(b64);
                        bytes_to_rank_.emplace(raw, static_cast<int32_t>(rank));
                        id_to_bytes_[tid] = std::move(raw);
                    }
                }
                if (skip_ws(text, p) && text[p] == ',') ++p;
            }
            if (p < text.size() && text[p] == ']') ++p;
        } else if (key == "special_tokens") {
            if (!skip_ws(text, p) || text[p] != '[') { err = "Expected '[' for special_tokens"; return false; }
            ++p;
            while (skip_ws(text, p) && text[p] != ']') {
                if (text[p] != '{') { err = "Expected '{' in special_tokens"; return false; }
                ++p;
                int64_t rank = -1;
                std::string tstr;
                bool ctrl = true;
                while (skip_ws(text, p) && text[p] != '}') {
                    std::string ek;
                    if (!read_json_string(text, p, ek)) return false;
                    if (!skip_ws(text, p) || text[p] != ':') return false;
                    ++p;
                    if (ek == "rank") {
                        if (!read_json_int(text, p, rank)) return false;
                    } else if (ek == "token_str") {
                        if (!read_json_string(text, p, tstr)) return false;
                    } else if (ek == "is_control") {
                        skip_ws(text, p);
                        ctrl = (text.compare(p, 4, "true") == 0);
                        if (!skip_json_value(text, p)) return false;
                    } else {
                        if (!skip_json_value(text, p)) return false;
                    }
                    if (skip_ws(text, p) && text[p] == ',') ++p;
                }
                if (p < text.size() && text[p] == '}') ++p;
                if (rank >= 0 && rank < num_special_) {
                    id_to_bytes_[rank] = std::move(tstr);
                    is_control_[rank]  = ctrl ? 1 : 0;
                }
                if (skip_ws(text, p) && text[p] == ',') ++p;
            }
            if (p < text.size() && text[p] == ']') ++p;
        } else {
            if (!skip_json_value(text, p)) { err = "Failed skipping key " + key; return false; }
        }
        if (skip_ws(text, p) && text[p] == ',') ++p;
    }

    if (bytes_to_rank_.empty()) {
        err = "No BPE vocabulary loaded from " + tekken_json_path;
        return false;
    }
    return true;
}

bool TekkenTokenizer::is_control(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(is_control_.size())) return false;
    return is_control_[id] != 0;
}

std::vector<int32_t> TekkenTokenizer::encode_piece(const std::string & piece) const {
    if (piece.empty()) return {};
    auto it = bytes_to_rank_.find(piece);
    if (it != bytes_to_rank_.end()) {
        return {num_special_ + it->second};
    }

    // Standard Tekken / tiktoken rank-ordered BPE merge
    std::vector<std::string> parts;
    parts.reserve(piece.size());
    for (char c : piece) {
        parts.emplace_back(1, c);
    }

    while (parts.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t  best_idx  = std::string::npos;
        std::string merged;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            merged.assign(parts[i]);
            merged.append(parts[i + 1]);
            auto mit = bytes_to_rank_.find(merged);
            if (mit != bytes_to_rank_.end() && mit->second < best_rank) {
                best_rank = mit->second;
                best_idx  = i;
            }
        }
        if (best_idx == std::string::npos) break;
        parts[best_idx].append(parts[best_idx + 1]);
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<int32_t> ids;
    ids.reserve(parts.size());
    for (const auto & tok : parts) {
        auto mit = bytes_to_rank_.find(tok);
        if (mit != bytes_to_rank_.end()) {
            ids.push_back(num_special_ + mit->second);
        } else {
            ids.push_back(ID_UNK);
        }
    }
    return ids;
}

void TekkenTokenizer::pretokenize(const std::string & text, std::vector<std::string> & pieces) const {
    // Decode UTF-8 codepoints with byte offsets
    struct CpPos {
        uint32_t  cp;
        size_t    off;
        size_t    len;
        CharClass cc;
    };
    std::vector<CpPos> cps;
    cps.reserve(text.size());
    for (size_t pos = 0; pos < text.size(); ) {
        uint32_t cp = 0;
        size_t len = decode_utf8(text, pos, cp);
        cps.push_back({cp, pos, len, classify_cp(cp)});
        pos += len;
    }

    const size_t n = cps.size();
    size_t i = 0;
    auto emit = [&](size_t start_cp, size_t end_cp) {
        size_t b0 = cps[start_cp].off;
        size_t b1 = cps[end_cp - 1].off + cps[end_cp - 1].len;
        pieces.emplace_back(text.data() + b0, b1 - b0);
    };

    while (i < n) {
        // Branch 1 & 2: [^\r\n\p{L}\p{N}]? (upper* lower+ | upper+ lower*)
        {
            size_t j = i;
            bool had_prefix = false;
            if (!is_letter(cps[j].cc) && cps[j].cc != CC_NUM && cps[j].cc != CC_NL) {
                had_prefix = true;
                ++j;
            }
            if (j < n && (is_upper_set(cps[j].cc) || is_lower_set(cps[j].cc))) {
                size_t k = j;
                while (k < n && is_upper_set(cps[k].cc)) ++k;
                size_t m = k;
                while (m < n && is_lower_set(cps[m].cc)) ++m;
                if (m > j) {
                    emit(i, m);
                    i = m;
                    continue;
                }
            }
            (void)had_prefix;
        }

        // Branch 3 & 4: Numbers grouped right-aligned in 3s (\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2})
        if (cps[i].cc == CC_NUM) {
            size_t end = i;
            while (end < n && cps[end].cc == CC_NUM) ++end;
            size_t rem = end - i;
            size_t take = rem % 3;
            if (take == 0) take = 3;
            emit(i, i + take);
            i += take;
            continue;
        }

        // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t j = i;
            if (cps[j].cp == ' ' && j + 1 < n && !is_ws_any(cps[j + 1].cc) &&
                !is_letter(cps[j + 1].cc) && cps[j + 1].cc != CC_NUM) {
                ++j;
            }
            if (!is_ws_any(cps[j].cc) && !is_letter(cps[j].cc) && cps[j].cc != CC_NUM) {
                while (j < n && !is_ws_any(cps[j].cc) && !is_letter(cps[j].cc) && cps[j].cc != CC_NUM) ++j;
                while (j < n && (cps[j].cc == CC_NL || cps[j].cp == '/')) ++j;
                emit(i, j);
                i = j;
                continue;
            }
        }

        // Branch 6: \s*[\r\n]+
        if (is_ws_any(cps[i].cc)) {
            size_t j = i;
            size_t last_nl = std::string::npos;
            while (j < n && is_ws_any(cps[j].cc)) {
                if (cps[j].cc == CC_NL) last_nl = j;
                ++j;
            }
            if (last_nl != std::string::npos) {
                emit(i, last_nl + 1);
                i = last_nl + 1;
                continue;
            }
            // Branch 7: \s+(?!\S)
            if (j < n && j - i > 1) {
                emit(i, j - 1);
                i = j - 1;
                continue;
            }
            // Branch 8: \s+
            emit(i, j);
            i = j;
            continue;
        }

        // Fallback single codepoint
        emit(i, i + 1);
        ++i;
    }
}

std::vector<int32_t> TekkenTokenizer::encode(const std::string & text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos) out.push_back(ID_BOS);
    if (text.empty()) return out;

    std::vector<std::string> pieces;
    pretokenize(text, pieces);
    for (const auto & pc : pieces) {
        auto ids = encode_piece(pc);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::string TekkenTokenizer::decode_token(int32_t id, bool skip_control) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_bytes_.size())) return "";
    if (skip_control && is_control_[id]) return "";
    return id_to_bytes_[id];
}

std::string TekkenTokenizer::decode(const std::vector<int32_t> & ids, bool skip_control) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id, skip_control);
    }
    return out;
}

std::vector<int32_t> TekkenTokenizer::format_chat(const std::vector<ChatMessage> & messages,
                                                  const ChatFormatOptions & opts) const {
    std::vector<int32_t> out;
    auto append_text = [&](const std::string & s) {
        auto ids = encode(s, false);
        out.insert(out.end(), ids.begin(), ids.end());
    };

    out.push_back(ID_BOS);

    // 1. Normalize [AVAILABLE_TOOLS] to match mistral_common:
    //    - drop function.strict
    //    - default missing/null description to "" and parameters to {}
    //    - key order: type, function{name, description, parameters}
    //    - python json.dumps(..., ensure_ascii=False) spacing (": ", ", ")
    std::string tools_str;
    if (!opts.tools_json.empty()) {
        Json parsed_tools;
        if (Json::parse(opts.tools_json, parsed_tools) && parsed_tools.is_array()) {
            Json norm_tools = Json::array();
            for (const auto & t : parsed_tools.as_array()) {
                if (!t.is_object()) {
                    norm_tools.push_back(t);
                    continue;
                }
                Json nt = Json::object();
                if (auto * ty = t.find("type"); ty && ty->is_string()) {
                    nt.set("type", *ty);
                } else {
                    nt.set("type", "function");
                }
                if (auto * fn = t.find("function"); fn && fn->is_object()) {
                    Json nfn = Json::object();
                    if (auto * nm = fn->find("name")) nfn.set("name", *nm);
                    if (auto * desc = fn->find("description"); desc && !desc->is_null()) {
                        nfn.set("description", *desc);
                    } else {
                        nfn.set("description", "");
                    }
                    if (auto * params = fn->find("parameters"); params && !params->is_null()) {
                        nfn.set("parameters", *params);
                    } else {
                        nfn.set("parameters", Json::object());
                    }
                    for (const auto & kv : fn->as_object()) {
                        if (kv.first == "name" || kv.first == "description" ||
                            kv.first == "parameters" || kv.first == "strict") {
                            continue;
                        }
                        nfn.set(kv.first, kv.second);
                    }
                    nt.set("function", std::move(nfn));
                }
                norm_tools.push_back(std::move(nt));
            }
            tools_str = norm_tools.dump_spaced();
        } else {
            tools_str = opts.tools_json;
        }
    }

    // 2. Build [MODEL_SETTINGS] JSON (top-level keys sorted alphabetically, inner json_schema untouched,
    //    python json.dumps(..., ensure_ascii=False) spacing). Emitted right before the first user [INST].
    std::string settings_json;
    if (!opts.reasoning_effort.empty() || !opts.json_schema_json.empty()) {
        Json s = Json::object();
        // Top-level alphabetical order: "json_schema" < "reasoning_effort"
        if (!opts.json_schema_json.empty()) {
            Json schema_val;
            if (Json::parse(opts.json_schema_json, schema_val)) {
                s.set("json_schema", std::move(schema_val));
            }
        }
        if (!opts.reasoning_effort.empty()) {
            s.set("reasoning_effort", opts.reasoning_effort);
        }
        settings_json = s.dump_spaced();
    }

    bool emitted_first_user_meta = false;
    for (const auto & m : messages) {
        if (m.role == "system" || m.role == "developer") {
            // mistral_common V15 emits each system/developer message separately as [SYSTEM_PROMPT]...[/SYSTEM_PROMPT].
            out.push_back(ID_SYSTEM_PROMPT);
            append_text(m.content);
            out.push_back(ID_SYSTEM_PROMPT_END);
        } else if (m.role == "user") {
            if (!emitted_first_user_meta) {
                if (!tools_str.empty()) {
                    out.push_back(ID_AVAILABLE_TOOLS);
                    append_text(tools_str);
                    out.push_back(ID_AVAILABLE_TOOLS_END);
                }
                if (!settings_json.empty()) {
                    out.push_back(ID_MODEL_SETTINGS);
                    append_text(settings_json);
                    out.push_back(ID_MODEL_SETTINGS_END);
                }
                emitted_first_user_meta = true;
            }
            out.push_back(ID_INST);
            append_text(m.content);
            out.push_back(ID_INST_END);
        } else if (m.role == "assistant") {
            const bool emit_think = m.has_reasoning || !m.reasoning.empty();
            if (emit_think) {
                out.push_back(ID_THINK);
                append_text(m.reasoning);
                out.push_back(ID_THINK_END);
            }
            if (!m.content.empty()) {
                if (!emit_think) {
                    // mistral_common InstructTokenizerV2 calls content.rstrip(" ") for plain string assistant content.
                    size_t end = m.content.size();
                    while (end > 0 && m.content[end - 1] == ' ') --end;
                    if (end > 0) append_text(m.content.substr(0, end));
                } else {
                    // When reasoning is present, OpenAI messages become [ThinkChunk, TextChunk], which are not rstripped.
                    append_text(m.content);
                }
            }
            for (const auto & tc : m.tool_calls) {
                // Tekken v15 (InstructTokenizerV15 / V13): call_id is NOT tokenized in tool calls.
                out.push_back(ID_TOOL_CALLS);
                append_text(tc.name);
                out.push_back(ID_ARGS);
                Json args_val;
                if (Json::parse(tc.arguments_json, args_val)) {
                    append_text(args_val.dump_spaced());
                } else {
                    // Matches mistral_common _parse_json_content fallback: raw string passed to json.dumps
                    append_text(Json(tc.arguments_json).dump_spaced());
                }
            }
            out.push_back(ID_EOS);
        } else if (m.role == "tool") {
            // Tekken v15 (InstructTokenizerV15 / V13): call_id / [TOOL_CONTENT] are NOT tokenized in tool results.
            out.push_back(ID_TOOL_RESULTS);
            append_text(m.content);
            out.push_back(ID_TOOL_RESULTS_END);
        }
    }

    return out;
}

} // namespace nemochonk
