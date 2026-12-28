#pragma once

#include "nemochonk/json.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemochonk {

struct ChatMessage {
    std::string role;          // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning;     // optional assistant reasoning
    bool        has_reasoning = false; // true when reasoning / reasoning_content key was explicitly provided (even if "")
    std::string tool_call_id;  // for role == "tool"
    std::string tool_name;     // optional
    struct ToolCall {
        std::string id;
        std::string name;
        std::string arguments_json;
    };
    std::vector<ToolCall> tool_calls;
};

struct ChatFormatOptions {
    std::string reasoning_effort = "high"; // "low", "high", "max", or "" to omit
    std::string tools_json;                // raw JSON array string if tools provided
    std::string json_schema_json;          // raw JSON schema object string if structured output
};

class TekkenTokenizer {
public:
    static constexpr int32_t ID_UNK                  = 0;
    static constexpr int32_t ID_BOS                  = 1;
    static constexpr int32_t ID_EOS                  = 2;
    static constexpr int32_t ID_INST                 = 3;
    static constexpr int32_t ID_INST_END             = 4;
    static constexpr int32_t ID_AVAILABLE_TOOLS      = 5;
    static constexpr int32_t ID_AVAILABLE_TOOLS_END  = 6;
    static constexpr int32_t ID_TOOL_RESULTS         = 7;
    static constexpr int32_t ID_TOOL_RESULTS_END     = 8;
    static constexpr int32_t ID_TOOL_CALLS           = 9;
    static constexpr int32_t ID_PAD                  = 11;
    static constexpr int32_t ID_SYSTEM_PROMPT        = 17;
    static constexpr int32_t ID_SYSTEM_PROMPT_END    = 18;
    static constexpr int32_t ID_TOOL_CONTENT         = 19;
    static constexpr int32_t ID_ARGS                 = 32;
    static constexpr int32_t ID_CALL_ID              = 33;
    static constexpr int32_t ID_THINK                = 34;
    static constexpr int32_t ID_THINK_END            = 35;
    static constexpr int32_t ID_MODEL_SETTINGS       = 36;
    static constexpr int32_t ID_MODEL_SETTINGS_END   = 37;

    bool load(const std::string & tekken_json_path, std::string & err);

    int32_t vocab_size()        const { return vocab_size_; }
    int32_t num_special()       const { return num_special_; }
    bool    is_control(int32_t id) const;

    // Encode a single pre-tokenized byte piece via Tekken rank-ordered BPE
    std::vector<int32_t> encode_piece(const std::string & piece) const;

    // Full text encode (pre-tokenizes with Tekken v15 regex semantics + BPE)
    std::vector<int32_t> encode(const std::string & text, bool add_bos = false) const;

    // Decode token IDs to UTF-8 bytes
    std::string decode(const std::vector<int32_t> & ids, bool skip_control = true) const;
    std::string decode_token(int32_t id, bool skip_control = false) const;

    // Format OpenAI-style chat messages into Tekken v15 token IDs
    std::vector<int32_t> format_chat(const std::vector<ChatMessage> & messages,
                                     const ChatFormatOptions & opts = {}) const;

private:
    int32_t vocab_size_  = 262144;
    int32_t num_special_ = 1000;

    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t>     is_control_;
    std::unordered_map<std::string, int32_t> bytes_to_rank_; // rank in 0..vocab-1 (id = num_special + rank)

    void pretokenize(const std::string & text, std::vector<std::string> & pieces) const;
};

} // namespace nemochonk
