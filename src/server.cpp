#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "nemochonk/server.hpp"

#include "nemochonk/json.hpp"
#include "web_ui_html.hpp"

namespace nemochonk {

namespace {

std::string trim_ws(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool send_all(int fd, const char * data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string & s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_json(int fd, int status, const char * status_text, const std::string & body) {
    char hdr[512];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 %d %s\r\n"
                          "Content-Type: application/json\r\n"
                          "Content-Length: %zu\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Connection: close\r\n\r\n",
                          status, status_text, body.size());
    send_all(fd, hdr, static_cast<size_t>(n));
    send_str(fd, body);
}

void send_http_html(int fd, const unsigned char * data, size_t len) {
    char hdr[512];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 200 OK\r\n"
                          "Content-Type: text/html; charset=utf-8\r\n"
                          "Content-Length: %zu\r\n"
                          "Cache-Control: no-cache\r\n"
                          "Connection: close\r\n\r\n",
                          len);
    send_all(fd, hdr, static_cast<size_t>(n));
    send_all(fd, reinterpret_cast<const char *>(data), len);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string authorization;
    std::string body;
};

bool read_http_request(int fd, HttpRequest & req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 64 * 1024 * 1024) return false;
    }

    const std::string hdrs = raw.substr(0, hdr_end);
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = hdrs.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);

    size_t pos = (line_end == std::string::npos) ? hdrs.size() : line_end + 2;
    while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        std::string line = hdrs.substr(pos, (next == std::string::npos) ? std::string::npos : next - pos);
        pos = (next == std::string::npos) ? hdrs.size() : next + 2;
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower_ascii(trim_ws(line.substr(0, colon)));
        std::string v = trim_ws(line.substr(colon + 1));
        if (k == "content-length") content_len = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        else if (k == "authorization") req.authorization = v;
    }

    size_t body_start = hdr_end + 4;
    if (raw.size() < body_start + content_len) {
        size_t need = (body_start + content_len) - raw.size();
        while (need > 0) {
            ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), need), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            raw.append(buf, static_cast<size_t>(n));
            need -= static_cast<size_t>(n);
        }
    }
    req.body = raw.substr(body_start, content_len);
    return true;
}

std::string extract_content(const Json * node) {
    if (!node || node->is_null()) return "";
    if (node->is_string()) return node->as_string();
    if (node->is_array()) {
        std::string out;
        for (const auto & item : node->as_array()) {
            if (item.is_string()) out += item.as_string();
            else if (item.is_object()) {
                if (auto * t = item.find("text"); t && t->is_string()) out += t->as_string();
            }
        }
        return out;
    }
    return node->dump();
}

std::vector<ChatMessage> parse_chat_messages(const Json & req) {
    std::vector<ChatMessage> msgs;
    const Json * arr = req.find("messages");
    if (!arr || !arr->is_array()) return msgs;
    for (const auto & item : arr->as_array()) {
        if (!item.is_object()) continue;
        ChatMessage m;
        if (auto * r = item.find("role"); r && r->is_string()) m.role = r->as_string();
        if (m.role.empty()) continue;
        m.content = extract_content(item.find("content"));
        if (auto * rc = item.find("reasoning_content"); rc && rc->is_string()) {
            m.reasoning = rc->as_string();
            m.has_reasoning = true;
        } else if (auto * rs = item.find("reasoning"); rs && rs->is_string()) {
            m.reasoning = rs->as_string();
            m.has_reasoning = true;
        }
        if (auto * tcid = item.find("tool_call_id"); tcid && tcid->is_string()) m.tool_call_id = tcid->as_string();
        if (auto * tcs = item.find("tool_calls"); tcs && tcs->is_array()) {
            for (const auto & tc_item : tcs->as_array()) {
                if (!tc_item.is_object()) continue;
                ChatMessage::ToolCall tc;
                if (auto * id = tc_item.find("id"); id && id->is_string()) tc.id = id->as_string();
                const Json * fn  = tc_item.find("function");
                const Json * src = (fn && fn->is_object()) ? fn : &tc_item;
                if (auto * nm = src->find("name"); nm && nm->is_string()) tc.name = nm->as_string();
                if (auto * ag = src->find("arguments")) {
                    tc.arguments_json = ag->is_string() ? ag->as_string() : ag->dump();
                }
                if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
            }
        }
        msgs.push_back(std::move(m));
    }
    return msgs;
}

// Generate a unique 9-character base62 call_id (Mistral / Tekken v15 convention)
std::string make_call_id() {
    static constexpr char kAlphabet[] =
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    static uint64_t state = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count()) ^ 0x9E3779B97F4A7C15ULL;
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    std::string id(9, '0');
    for (int i = 0; i < 9; ++i) {
        id[i] = kAlphabet[z % 62];
        z /= 62;
    }
    return id;
}

bool is_alnum_ascii(const std::string & s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isalnum(c)) return false;
    }
    return true;
}

std::vector<std::string> extract_tool_names(const Json * tools) {
    std::vector<std::string> names;
    if (!tools || !tools->is_array()) return names;
    for (const auto & item : tools->as_array()) {
        if (!item.is_object()) continue;
        const Json * fn  = item.find("function");
        const Json * src = (fn && fn->is_object()) ? fn : &item;
        if (auto * nm = src->find("name"); nm && nm->is_string() && !nm->as_string().empty()) {
            names.push_back(nm->as_string());
        }
    }
    return names;
}

// Stateful ID-level Tekken v15 output parser:
// Splits [THINK]...[/THINK] -> reasoning, normal text -> content,
// and [TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json> -> tool_calls.
struct ParsedOutput {
    std::string reasoning;
    std::string content;
    std::vector<ChatMessage::ToolCall> tool_calls;
};

// Extract the longest prefix of `buf` that ends on a complete UTF-8 codepoint boundary,
// leaving only a valid incomplete trailing UTF-8 sequence (1..3 bytes) in `buf`.
// Any genuinely invalid byte sequence is emitted immediately so streaming never stalls.
std::string extract_complete_utf8(std::string & buf) {
    size_t i = 0;
    const size_t n = buf.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(buf[i]);
        if (b0 < 0x80) {
            ++i;
            continue;
        }
        size_t need = 0;
        if (b0 >= 0xC2 && b0 <= 0xDF) need = 2;
        else if (b0 >= 0xE0 && b0 <= 0xEF) need = 3;
        else if (b0 >= 0xF0 && b0 <= 0xF4) need = 4;
        else {
            // Invalid lead/continuation byte: emit as-is rather than stalling
            ++i;
            continue;
        }
        const size_t avail = std::min(need, n - i);
        bool cont_ok = true;
        for (size_t k = 1; k < avail; ++k) {
            if ((static_cast<unsigned char>(buf[i + k]) & 0xC0) != 0x80) {
                cont_ok = false;
                break;
            }
        }
        if (!cont_ok) {
            ++i;
            continue;
        }
        if (avail < need) {
            // Valid incomplete UTF-8 sequence at end of buffer: wait for next token
            break;
        }
        i += need;
    }
    if (i == 0) return {};
    std::string ready = buf.substr(0, i);
    buf.erase(0, i);
    return ready;
}

struct TekkenStreamParser {
    enum class State { Content, Thinking, ToolName, ToolCallId, ToolArgs };
    State state = State::Content;
    ParsedOutput out;
    int saw_call_id_tokens = 0;
    std::string pending_reasoning_utf8;
    std::string pending_content_utf8;

    void flush(std::string & delta_reasoning, std::string & delta_content) {
        delta_reasoning.clear();
        delta_content.clear();
        if (!pending_reasoning_utf8.empty()) {
            delta_reasoning = std::move(pending_reasoning_utf8);
            pending_reasoning_utf8.clear();
        }
        if (!pending_content_utf8.empty()) {
            delta_content = std::move(pending_content_utf8);
            pending_content_utf8.clear();
        }
    }

    // Feed 1 generated token ID. Writes complete UTF-8 incremental text delta into delta_reasoning / delta_content.
    void feed(int32_t id, const TekkenTokenizer & tok,
              std::string & delta_reasoning, std::string & delta_content) {
        delta_reasoning.clear();
        delta_content.clear();

        if (id == TekkenTokenizer::ID_THINK) {
            flush(delta_reasoning, delta_content);
            state = State::Thinking;
            return;
        }
        if (id == TekkenTokenizer::ID_THINK_END) {
            flush(delta_reasoning, delta_content);
            state = State::Content;
            return;
        }
        if (id == TekkenTokenizer::ID_TOOL_CALLS) {
            flush(delta_reasoning, delta_content);
            ChatMessage::ToolCall tc;
            tc.id = make_call_id();
            out.tool_calls.push_back(std::move(tc));
            state = State::ToolName;
            return;
        }
        if (id == TekkenTokenizer::ID_CALL_ID && !out.tool_calls.empty()) {
            ++saw_call_id_tokens;
            out.tool_calls.back().id.clear();
            state = State::ToolCallId;
            return;
        }
        if (id == TekkenTokenizer::ID_ARGS && !out.tool_calls.empty()) {
            state = State::ToolArgs;
            return;
        }
        if (id == TekkenTokenizer::ID_EOS || tok.is_control(id)) {
            if (id == TekkenTokenizer::ID_EOS) flush(delta_reasoning, delta_content);
            return;
        }

        std::string piece = tok.decode_token(id, false);
        switch (state) {
            case State::Thinking:
                out.reasoning += piece;
                pending_reasoning_utf8 += piece;
                delta_reasoning = extract_complete_utf8(pending_reasoning_utf8);
                break;
            case State::Content:
                out.content += piece;
                pending_content_utf8 += piece;
                delta_content = extract_complete_utf8(pending_content_utf8);
                break;
            case State::ToolName:
                if (!out.tool_calls.empty()) out.tool_calls.back().name += piece;
                break;
            case State::ToolCallId:
                if (!out.tool_calls.empty()) out.tool_calls.back().id += piece;
                break;
            case State::ToolArgs:
                if (!out.tool_calls.empty()) out.tool_calls.back().arguments_json += piece;
                break;
        }
    }
};

// Sanitize parsed tool calls against declared tool names:
// - Handles literal "[CALL_ID]" text leaked into tool name
// - Recovers tool names where a call_id suffix (e.g. "nocall_1", "call_1", or 9-char alnum ID)
//   was glued onto a known tool name because the model omitted the [CALL_ID] special token.
// Returns number of repaired tool calls.
int sanitize_tool_calls(std::vector<ChatMessage::ToolCall> & tcs,
                        const std::vector<std::string> & allowed_names,
                        bool log_repairs = true) {
    int repaired = 0;
    for (auto & tc : tcs) {
        tc.name = trim_ws(tc.name);
        tc.id   = trim_ws(tc.id);
        tc.arguments_json = trim_ws(tc.arguments_json);

        // 1. Literal "[CALL_ID]" leaked as plain text into tool name
        if (size_t pos = tc.name.find("[CALL_ID]"); pos != std::string::npos) {
            std::string raw = tc.name;
            std::string leaked_id = trim_ws(tc.name.substr(pos + 9));
            tc.name = trim_ws(tc.name.substr(0, pos));
            if (!leaked_id.empty()) tc.id = leaked_id;
            ++repaired;
            if (log_repairs) {
                std::fprintf(stderr, "[tool_call] repaired literal [CALL_ID] in name: '%s' -> name='%s' id='%s'\n",
                             raw.c_str(), tc.name.c_str(), tc.id.c_str());
            }
        }

        if (tc.id.empty()) tc.id = make_call_id();

        if (allowed_names.empty()) continue;
        bool exact = std::find(allowed_names.begin(), allowed_names.end(), tc.name) != allowed_names.end();
        if (exact) continue;

        // 2. Longest-prefix match against declared tool names for glued call_id suffixes
        std::string best_prefix;
        for (const auto & known : allowed_names) {
            if (tc.name.size() > known.size() &&
                tc.name.compare(0, known.size(), known) == 0 &&
                known.size() > best_prefix.size()) {
                best_prefix = known;
            }
        }
        if (!best_prefix.empty()) {
            const std::string suffix = tc.name.substr(best_prefix.size());
            const bool looks_like_glued_call_id =
                (suffix.find("call_") != std::string::npos) ||
                (suffix.size() == 9 && is_alnum_ascii(suffix)) ||
                (!suffix.empty() && std::isspace(static_cast<unsigned char>(suffix[0])));
            if (looks_like_glued_call_id) {
                std::string raw = tc.name;
                tc.name = best_prefix;
                ++repaired;
                if (log_repairs) {
                    std::fprintf(stderr, "[tool_call] repaired glued call_id in name: '%s' -> '%s' (suffix='%s')\n",
                                 raw.c_str(), tc.name.c_str(), suffix.c_str());
                }
            } else if (log_repairs) {
                std::fprintf(stderr, "[tool_call] warning: unknown tool name '%s' (not in %zu declared tools)\n",
                             tc.name.c_str(), allowed_names.size());
            }
        } else if (log_repairs) {
            std::fprintf(stderr, "[tool_call] warning: unknown tool name '%s' (not in %zu declared tools)\n",
                         tc.name.c_str(), allowed_names.size());
        }
    }
    return repaired;
}

Json tool_calls_to_json(const std::vector<ChatMessage::ToolCall> & tcs) {
    Json arr = Json::array();
    for (size_t i = 0; i < tcs.size(); ++i) {
        Json fn = Json::object();
        fn.set("name", trim_ws(tcs[i].name));
        fn.set("arguments", trim_ws(tcs[i].arguments_json));
        Json item = Json::object();
        item.set("index", static_cast<int>(i));
        item.set("id", tcs[i].id.empty() ? make_call_id() : trim_ws(tcs[i].id));
        item.set("type", "function");
        item.set("function", std::move(fn));
        arr.push_back(std::move(item));
    }
    return arr;
}

bool parse_env_float(const char * name, float & out, float min_val, float max_val, bool min_inclusive) {
    const char * raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    char * end = nullptr;
    errno = 0;
    float v = std::strtof(raw, &end);
    while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    const bool ok_min = min_inclusive ? (v >= min_val) : (v > min_val);
    if (errno != 0 || end == raw || (end && *end != '\0') || !std::isfinite(v) || !ok_min || v > max_val) {
        std::fprintf(stderr, "[server] warning: ignoring invalid %s='%s'\n", name, raw);
        return false;
    }
    out = v;
    return true;
}

bool parse_env_int(const char * name, int & out, int min_val) {
    const char * raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    char * end = nullptr;
    errno = 0;
    long v = std::strtol(raw, &end, 10);
    while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (errno != 0 || end == raw || (end && *end != '\0') || v < min_val || v > 10000000L) {
        std::fprintf(stderr, "[server] warning: ignoring invalid %s='%s'\n", name, raw);
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

} // namespace

void apply_server_config_env(ServerConfig & cfg) {
    parse_env_float("NEMOCHONK_DEFAULT_TEMP",       cfg.default_temperature, 0.0f, 100.0f, true);
    parse_env_float("NEMOCHONK_DEFAULT_TOP_P",      cfg.default_top_p,       0.0f, 1.0f,   false);
    parse_env_float("NEMOCHONK_DEFAULT_MIN_P",      cfg.default_min_p,       0.0f, 1.0f,   true);
    parse_env_int  ("NEMOCHONK_DEFAULT_MAX_TOKENS", cfg.default_max_tokens,  1);
    if (const char * raw = std::getenv("NEMOCHONK_DEFAULT_REASONING_EFFORT")) {
        std::string v = trim_ws(raw);
        if (!v.empty() && v != "low" && v != "high" && v != "max") {
            std::fprintf(stderr, "[server] warning: unusual NEMOCHONK_DEFAULT_REASONING_EFFORT='%s' (expected low|high|max or empty)\n",
                         v.c_str());
        }
        cfg.default_reasoning_effort = v;
    }
}

bool run_chat_codec_self_test(const TekkenTokenizer & tok) {
    std::vector<int32_t> sim;
    sim.push_back(TekkenTokenizer::ID_THINK);
    auto t1 = tok.encode("Let me check the weather.", false);
    sim.insert(sim.end(), t1.begin(), t1.end());
    sim.push_back(TekkenTokenizer::ID_THINK_END);
    sim.push_back(TekkenTokenizer::ID_TOOL_CALLS);
    auto t2 = tok.encode("get_weather", false);
    sim.insert(sim.end(), t2.begin(), t2.end());
    sim.push_back(TekkenTokenizer::ID_CALL_ID);
    auto t3 = tok.encode("abc123456", false);
    sim.insert(sim.end(), t3.begin(), t3.end());
    sim.push_back(TekkenTokenizer::ID_ARGS);
    auto t4 = tok.encode("{\"city\":\"Tokyo\"}", false);
    sim.insert(sim.end(), t4.begin(), t4.end());
    sim.push_back(TekkenTokenizer::ID_EOS);

    TekkenStreamParser parser;
    std::string dr, dc;
    for (int32_t id : sim) parser.feed(id, tok, dr, dc);

    bool ok = (parser.out.reasoning == "Let me check the weather." &&
               parser.out.content.empty() &&
               parser.out.tool_calls.size() == 1 &&
               parser.out.tool_calls[0].name == "get_weather" &&
               parser.out.tool_calls[0].id == "abc123456" &&
               parser.out.tool_calls[0].arguments_json == "{\"city\":\"Tokyo\"}");

    // Also verify unique 9-char alnum call_ids & glued call_id name recovery
    std::string id1 = make_call_id();
    std::string id2 = make_call_id();
    ok = ok && (id1.size() == 9 && is_alnum_ascii(id1) &&
                id2.size() == 9 && is_alnum_ascii(id2) && id1 != id2);

    std::vector<ChatMessage::ToolCall> dirty = {
        {"", "readnocall_1", "{\"path\":\"a.cpp\"}"},
        {"", "read[CALL_ID]xyz987654", "{\"path\":\"b.cpp\"}"},
        {"", "reada9Kx3mP2q", "{\"path\":\"c.cpp\"}"},
        {"", "read_file", "{\"path\":\"d.cpp\"}"},
    };
    int rep = sanitize_tool_calls(dirty, {"read", "read_file"}, false);
    ok = ok && (rep == 3 &&
                dirty[0].name == "read" && dirty[0].id.size() == 9 &&
                dirty[1].name == "read" && dirty[1].id == "xyz987654" &&
                dirty[2].name == "read" && dirty[2].id.size() == 9 &&
                dirty[3].name == "read_file");

    // Verify UTF-8 streaming boundary buffering (e.g. multi-byte Japanese kanji '緒' split across BPE tokens)
    {
        std::string buf;
        std::string streamed;
        // '一' (E4 B8 80) + '緒' (E7 B7 92) split as [E4 B8 80 E7 B7] + [92 E3 81 AB] ('に')
        buf += std::string("\xE4\xB8\x80\xE7\xB7", 5);
        std::string d1 = extract_complete_utf8(buf);
        buf += std::string("\x92\xE3\x81\xAB", 4);
        std::string d2 = extract_complete_utf8(buf);
        streamed = d1 + d2;
        ok = ok && (d1 == "\xE4\xB8\x80" && d2 == "\xE7\xB7\x92\xE3\x81\xAB" &&
                    buf.empty() && streamed == "\xE4\xB8\x80\xE7\xB7\x92\xE3\x81\xAB");
    }

    std::printf("  [%s] Tekken v15 chat codec self-test (reasoning + [TOOL_CALLS]/[CALL_ID]/[ARGS] + call_id recovery + UTF-8 stream)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

int run_http_server(Engine & engine, const TekkenTokenizer & tokenizer, const ServerConfig & cfg) {
    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::perror("socket");
        return 1;
    }
    int opt = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(cfg.port));
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "Invalid host: %s\n", cfg.host.c_str());
        ::close(srv_fd);
        return 1;
    }
    if (::bind(srv_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 16) < 0) {
        std::perror("listen");
        ::close(srv_fd);
        return 1;
    }

    std::printf("nemochonk-hip HTTP server listening on http://%s:%d (model=%s, defaults: temp=%.3g top_p=%.3g min_p=%.4g max_tokens=%d reasoning_effort=%s)\n",
                cfg.host.c_str(), cfg.port, cfg.model_name.c_str(),
                cfg.default_temperature, cfg.default_top_p, cfg.default_min_p,
                cfg.default_max_tokens,
                cfg.default_reasoning_effort.empty() ? "(none)" : cfg.default_reasoning_effort.c_str());
    std::fflush(stdout);

    // Live prefix state + multi-slot Host RAM conversation cache (up to 4 GiB / 8 checkpoints)
    // Saves prompt-end checkpoints so multi-turn agent loops (which strip [THINK] or interleave
    // title requests) still reuse 100% of the previous turn's prompt in ~50 ms instead of re-prefilling!
    struct CacheSlot {
        EngineStateSnapshot snap;
        uint64_t            last_used = 0;
    };
    constexpr size_t kMaxCacheBytes = 4ull * 1024 * 1024 * 1024;
    constexpr size_t kMaxCacheSlots = 8;
    std::vector<CacheSlot> ram_cache;
    std::vector<int32_t>   live_tokens;
    uint64_t req_seq = 0;

    auto is_strict_prefix = [](const std::vector<int32_t> & pref, const std::vector<int32_t> & full) -> bool {
        if (pref.empty() || pref.size() >= full.size()) return false;
        return std::memcmp(pref.data(), full.data(), pref.size() * sizeof(int32_t)) == 0;
    };

    auto save_checkpoint = [&](const std::vector<int32_t> & toks, uint64_t seq) {
        if (toks.size() < 64 || static_cast<int>(toks.size()) != engine.cur_pos()) return;
        for (auto & slot : ram_cache) {
            if (slot.snap.tokens.size() == toks.size() &&
                std::memcmp(slot.snap.tokens.data(), toks.data(), toks.size() * sizeof(int32_t)) == 0) {
                slot.last_used = seq;
                return;
            }
        }
        CacheSlot cs;
        cs.last_used = seq;
        if (!engine.save_state(toks, cs.snap)) return;
        ram_cache.push_back(std::move(cs));

        auto total_bytes = [&]() {
            size_t sum = 0;
            for (const auto & s : ram_cache) sum += s.snap.ram_bytes();
            return sum;
        };
        while (ram_cache.size() > 1 && (ram_cache.size() > kMaxCacheSlots || total_bytes() > kMaxCacheBytes)) {
            auto victim = std::min_element(ram_cache.begin(), ram_cache.end() - 1,
                                           [](const CacheSlot & a, const CacheSlot & b) { return a.last_used < b.last_used; });
            ram_cache.erase(victim);
        }
    };

    while (true) {
        sockaddr_in cli_addr {};
        socklen_t cli_len = sizeof(cli_addr);
        int cli_fd = ::accept(srv_fd, reinterpret_cast<sockaddr *>(&cli_addr), &cli_len);
        if (cli_fd < 0) {
            if (errno == EINTR) continue;
            continue;
        }

        HttpRequest req;
        if (!read_http_request(cli_fd, req)) {
            ::close(cli_fd);
            continue;
        }

        if (req.method == "OPTIONS") {
            const char * cors =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            send_all(cli_fd, cors, std::strlen(cors));
            ::close(cli_fd);
            continue;
        }

        // /health and built-in Web UI (/, /index.html, /favicon.ico) are auth-exempt
        if (req.method == "GET" && req.path == "/health") {
            send_http_json(cli_fd, 200, "OK", "{\"status\":\"ok\"}");
            ::close(cli_fd);
            continue;
        }
        if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
            send_http_html(cli_fd, kWebUiHtml, kWebUiHtmlSize);
            ::close(cli_fd);
            continue;
        }
        if (req.method == "GET" && req.path == "/favicon.ico") {
            const char * no_content =
                "HTTP/1.1 204 No Content\r\n"
                "Connection: close\r\n\r\n";
            send_all(cli_fd, no_content, std::strlen(no_content));
            ::close(cli_fd);
            continue;
        }

        // Bearer auth check
        if (!cfg.api_key.empty()) {
            const std::string expected = "Bearer " + cfg.api_key;
            if (req.authorization != expected) {
                send_http_json(cli_fd, 401, "Unauthorized", "{\"error\":{\"message\":\"Unauthorized\"}}");
                ::close(cli_fd);
                continue;
            }
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            Json m = Json::object();
            m.set("id", cfg.model_name);
            m.set("object", "model");
            m.set("created", static_cast<int64_t>(std::time(nullptr)));
            m.set("owned_by", "nemochonk-hip");
            Json data = Json::array();
            data.push_back(std::move(m));
            Json root = Json::object();
            root.set("object", "list");
            root.set("data", std::move(data));
            send_http_json(cli_fd, 200, "OK", root.dump());
            ::close(cli_fd);
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/chat/completions") {
            Json jreq;
            if (!Json::parse(req.body, jreq) || !jreq.is_object()) {
                send_http_json(cli_fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                ::close(cli_fd);
                continue;
            }

            auto messages = parse_chat_messages(jreq);
            ChatFormatOptions fopts;
            fopts.reasoning_effort = cfg.default_reasoning_effort;
            if (auto * re = jreq.find("reasoning_effort"); re && re->is_string()) {
                fopts.reasoning_effort = re->as_string();
            }
            std::vector<std::string> allowed_tool_names;
            if (auto * tools = jreq.find("tools"); tools && tools->is_array() && !tools->as_array().empty()) {
                fopts.tools_json = tools->dump();
                allowed_tool_names = extract_tool_names(tools);
            }
            if (auto * rf = jreq.find("response_format"); rf && rf->is_object()) {
                if (auto * js = rf->find("json_schema"); js && js->is_object()) {
                    // OpenAI wraps the JSON schema as {"name": ..., "schema": {...}}; mistral_common expects the inner schema.
                    if (auto * inner = js->find("schema"); inner && inner->is_object()) {
                        fopts.json_schema_json = inner->dump();
                    } else {
                        fopts.json_schema_json = js->dump();
                    }
                }
            }

            SamplingParams sp;
            sp.temperature = cfg.default_temperature;
            sp.top_p       = cfg.default_top_p;
            sp.min_p       = cfg.default_min_p;
            if (auto * v = jreq.find("temperature"); v && v->is_number()) sp.temperature = static_cast<float>(v->as_number());
            if (auto * v = jreq.find("top_p");       v && v->is_number()) sp.top_p       = static_cast<float>(v->as_number());
            if (auto * v = jreq.find("min_p");       v && v->is_number()) sp.min_p       = static_cast<float>(v->as_number());
            if (auto * eb = jreq.find("extra_body"); eb && eb->is_object()) {
                if (auto * v = eb->find("min_p"); v && v->is_number()) sp.min_p = static_cast<float>(v->as_number());
            }
            if (auto * v = jreq.find("seed"); v && v->is_number()) sp.seed = static_cast<uint64_t>(v->as_int());
            else sp.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^ (++req_seq * 0x9E3779B97F4A7C15ULL);

            int max_tokens = cfg.default_max_tokens;
            if (auto * v = jreq.find("max_completion_tokens"); v && v->is_number()) max_tokens = static_cast<int>(v->as_int());
            else if (auto * v = jreq.find("max_tokens");       v && v->is_number()) max_tokens = static_cast<int>(v->as_int());
            const bool stream = jreq.find("stream") && jreq.find("stream")->as_bool(false);

            auto prompt_ids = tokenizer.format_chat(messages, fopts);
            const int n_prompt = static_cast<int>(prompt_ids.size());

            // Find longest exact prefix match across live GPU state AND multi-slot RAM checkpoints
            const uint64_t cur_req_id = ++req_seq;
            int prefix_reuse = 0;
            double restore_ms = 0.0;

            size_t best_live = is_strict_prefix(live_tokens, prompt_ids) ? live_tokens.size() : 0;
            int    best_slot = -1;
            size_t best_slot_len = 0;
            for (int si = 0; si < static_cast<int>(ram_cache.size()); ++si) {
                if (is_strict_prefix(ram_cache[si].snap.tokens, prompt_ids)) {
                    if (ram_cache[si].snap.tokens.size() > best_slot_len) {
                        best_slot_len = ram_cache[si].snap.tokens.size();
                        best_slot     = si;
                    }
                }
            }

            if (best_live > 0 && best_live >= best_slot_len) {
                prefix_reuse = static_cast<int>(best_live);
            } else if (best_slot >= 0) {
                auto tr0 = std::chrono::steady_clock::now();
                if (engine.restore_state(ram_cache[best_slot].snap)) {
                    restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                    ram_cache[best_slot].last_used = cur_req_id;
                    live_tokens  = ram_cache[best_slot].snap.tokens;
                    prefix_reuse = static_cast<int>(best_slot_len);
                } else {
                    engine.reset_state();
                    live_tokens.clear();
                }
            } else {
                engine.reset_state();
                live_tokens.clear();
            }

            const bool is_greedy = (sp.temperature <= 0.0f);
            uint64_t rng = sp.seed;
            int32_t next_id = 0;

            const std::string comp_id = "chatcmpl-nc-" + std::to_string(cur_req_id);
            const int64_t created_ts  = static_cast<int64_t>(std::time(nullptr));

            // For SSE streaming, send HTTP 200 headers BEFORE prefill so long prefills can
            // emit `: keepalive` comments and avoid client read/header timeouts.
            if (stream) {
                const char * sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                if (!send_all(cli_fd, sse_hdr, std::strlen(sse_hdr))) {
                    ::close(cli_fd);
                    goto next_client;
                }
            }

            auto t_pp0 = std::chrono::steady_clock::now();
            auto last_ka = t_pp0;
            constexpr int kChunk = 256;
            // Prefill all prompt tokens EXCEPT the final token first, then save the (n_prompt - 1)
            // checkpoint so both identical retries (n_prompt) and next-turn extensions (> n_prompt)
            // hit the prefix cache via strict-prefix matching.
            const int prefill_end = std::max(prefix_reuse, n_prompt - 1);
            for (int off = prefix_reuse; off < prefill_end; off += kChunk) {
                int chunk = std::min(kChunk, prefill_end - off);
                if (!engine.forward_tokens(prompt_ids.data() + off, chunk, nullptr, nullptr)) {
                    if (stream) {
                        send_str(cli_fd, "data: {\"error\":{\"message\":\"Prefill failed\"}}\n\ndata: [DONE]\n\n");
                    } else {
                        send_http_json(cli_fd, 500, "Internal Server Error", "{\"error\":{\"message\":\"Prefill failed\"}}");
                    }
                    ::close(cli_fd);
                    goto next_client;
                }
                if (stream) {
                    auto now = std::chrono::steady_clock::now();
                    if (std::chrono::duration<double>(now - last_ka).count() >= 5.0) {
                        last_ka = now;
                        if (!send_str(cli_fd, ": keepalive\n\n")) {
                            live_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + off + chunk);
                            save_checkpoint(live_tokens, cur_req_id);
                            std::printf("[req #%llu] client disconnected during prefill at %d/%d tokens (checkpoint saved)\n",
                                        static_cast<unsigned long long>(cur_req_id), off + chunk, n_prompt);
                            std::fflush(stdout);
                            ::close(cli_fd);
                            goto next_client;
                        }
                    }
                }
            }
            if (prefill_end > 0) {
                live_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + prefill_end);
                // Save (n_prompt - 1) checkpoint BEFORE the final prompt token & generation
                save_checkpoint(live_tokens, cur_req_id);
            }
            if (n_prompt > 0) {
                if (!engine.forward_tokens_sample(&prompt_ids[n_prompt - 1], 1, sp, rng, next_id)) {
                    if (stream) {
                        send_str(cli_fd, "data: {\"error\":{\"message\":\"Prefill failed\"}}\n\ndata: [DONE]\n\n");
                    } else {
                        send_http_json(cli_fd, 500, "Internal Server Error", "{\"error\":{\"message\":\"Prefill failed\"}}");
                    }
                    ::close(cli_fd);
                    goto next_client;
                }
            }
            live_tokens = prompt_ids;
            auto t_pp1 = std::chrono::steady_clock::now();

            TekkenStreamParser parser;
            std::string finish_reason = "length";
            int n_gen = 0;
            auto t_tg0 = std::chrono::steady_clock::now();

            for (int step = 0; step < max_tokens; ++step) {
                (void)is_greedy;
                ++n_gen;
                if (next_id == TekkenTokenizer::ID_EOS) {
                    finish_reason = parser.out.tool_calls.empty() ? "stop" : "tool_calls";
                    break;
                }

                std::string dr, dc;
                parser.feed(next_id, tokenizer, dr, dc);
                if (stream && (!dr.empty() || !dc.empty())) {
                    Json delta = Json::object();
                    if (!dr.empty()) {
                        delta.set("reasoning", dr);
                        delta.set("reasoning_content", dr);
                    }
                    if (!dc.empty()) delta.set("content", dc);
                    Json ch = Json::object();
                    ch.set("index", 0);
                    ch.set("delta", std::move(delta));
                    ch.set("finish_reason", nullptr);
                    Json choices = Json::array();
                    choices.push_back(std::move(ch));
                    Json chunk = Json::object();
                    chunk.set("id", comp_id);
                    chunk.set("object", "chat.completion.chunk");
                    chunk.set("created", created_ts);
                    chunk.set("model", cfg.model_name);
                    chunk.set("choices", std::move(choices));
                    if (!send_str(cli_fd, "data: " + chunk.dump() + "\n\n")) break;
                }

                if (step + 1 < max_tokens) {
                    const int32_t fed_tok = next_id;
                    if (!engine.forward_tokens_sample(&fed_tok, 1, sp, rng, next_id)) {
                        break;
                    }
                    live_tokens.push_back(fed_tok);
                }
            }

            auto t_tg1 = std::chrono::steady_clock::now();
            // Save post-generation checkpoint as well (if next turn preserves exact generated tokens)
            save_checkpoint(live_tokens, cur_req_id);
            int tc_repaired = 0;
            if (!parser.out.tool_calls.empty()) {
                tc_repaired = sanitize_tool_calls(parser.out.tool_calls, allowed_tool_names, true);
            }
            double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
            double tg_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();
            std::printf("[req #%llu] prompt=%d (reused=%d, restore=%.1f ms, pp=%.1f ms) | gen=%d (%.1f ms, %.2f tok/s) | finish=%s",
                        static_cast<unsigned long long>(cur_req_id), n_prompt, prefix_reuse, restore_ms, pp_ms,
                        n_gen, tg_ms, n_gen > 1 ? (n_gen - 1) / std::max(tg_ms * 1e-3, 1e-6) : 0.0,
                        finish_reason.c_str());
            if (!parser.out.tool_calls.empty()) {
                std::printf(" | tools=%zu (call_id_tok=%d, repaired=%d)",
                            parser.out.tool_calls.size(), parser.saw_call_id_tokens, tc_repaired);
            }
            std::printf("\n");
            std::fflush(stdout);

            if (stream) {
                std::string fdr, fdc;
                parser.flush(fdr, fdc);
                if (!fdr.empty() || !fdc.empty()) {
                    Json delta = Json::object();
                    if (!fdr.empty()) {
                        delta.set("reasoning", fdr);
                        delta.set("reasoning_content", fdr);
                    }
                    if (!fdc.empty()) delta.set("content", fdc);
                    Json ch = Json::object();
                    ch.set("index", 0);
                    ch.set("delta", std::move(delta));
                    ch.set("finish_reason", nullptr);
                    Json choices = Json::array();
                    choices.push_back(std::move(ch));
                    Json chunk = Json::object();
                    chunk.set("id", comp_id);
                    chunk.set("object", "chat.completion.chunk");
                    chunk.set("created", created_ts);
                    chunk.set("model", cfg.model_name);
                    chunk.set("choices", std::move(choices));
                    send_str(cli_fd, "data: " + chunk.dump() + "\n\n");
                }
                if (!parser.out.tool_calls.empty()) {
                    Json delta = Json::object();
                    delta.set("tool_calls", tool_calls_to_json(parser.out.tool_calls));
                    Json ch = Json::object();
                    ch.set("index", 0);
                    ch.set("delta", std::move(delta));
                    ch.set("finish_reason", nullptr);
                    Json choices = Json::array();
                    choices.push_back(std::move(ch));
                    Json chunk = Json::object();
                    chunk.set("id", comp_id);
                    chunk.set("object", "chat.completion.chunk");
                    chunk.set("created", created_ts);
                    chunk.set("model", cfg.model_name);
                    chunk.set("choices", std::move(choices));
                    send_str(cli_fd, "data: " + chunk.dump() + "\n\n");
                }
                Json ch = Json::object();
                ch.set("index", 0);
                ch.set("delta", Json::object());
                ch.set("finish_reason", finish_reason);
                Json choices = Json::array();
                choices.push_back(std::move(ch));
                Json final_chunk = Json::object();
                final_chunk.set("id", comp_id);
                final_chunk.set("object", "chat.completion.chunk");
                final_chunk.set("created", created_ts);
                final_chunk.set("model", cfg.model_name);
                final_chunk.set("choices", std::move(choices));
                send_str(cli_fd, "data: " + final_chunk.dump() + "\n\n");
                send_str(cli_fd, "data: [DONE]\n\n");
            } else {
                Json msg = Json::object();
                msg.set("role", "assistant");
                if (!parser.out.reasoning.empty()) {
                    msg.set("reasoning", parser.out.reasoning);
                    msg.set("reasoning_content", parser.out.reasoning);
                }
                msg.set("content", parser.out.content.empty() && !parser.out.tool_calls.empty() ? Json(nullptr) : Json(parser.out.content));
                if (!parser.out.tool_calls.empty()) {
                    msg.set("tool_calls", tool_calls_to_json(parser.out.tool_calls));
                }
                Json ch = Json::object();
                ch.set("index", 0);
                ch.set("message", std::move(msg));
                ch.set("finish_reason", finish_reason);
                Json choices = Json::array();
                choices.push_back(std::move(ch));

                Json usage = Json::object();
                usage.set("prompt_tokens", n_prompt);
                usage.set("completion_tokens", n_gen);
                usage.set("total_tokens", n_prompt + n_gen);

                Json resp = Json::object();
                resp.set("id", comp_id);
                resp.set("object", "chat.completion");
                resp.set("created", created_ts);
                resp.set("model", cfg.model_name);
                resp.set("choices", std::move(choices));
                resp.set("usage", std::move(usage));
                send_http_json(cli_fd, 200, "OK", resp.dump());
            }

            ::close(cli_fd);
            continue;
        }

        send_http_json(cli_fd, 404, "Not Found", "{\"error\":{\"message\":\"Not Found\"}}");
        ::close(cli_fd);
    next_client:;
    }

    ::close(srv_fd);
    return 0;
}

} // namespace nemochonk
