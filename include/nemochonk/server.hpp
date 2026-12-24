#pragma once

#include "nemochonk/engine.hpp"
#include "nemochonk/tokenizer_tekken.hpp"

#include <cstdint>
#include <string>

namespace nemochonk {

struct ServerConfig {
    std::string host                     = "127.0.0.1";
    int         port                     = 8080;
    std::string api_key;
    std::string model_name               = "NemoChonk-Nano-95B-A7B-Preview";
    float       default_temperature      = ModelConfig::DEFAULT_TEMP;
    float       default_top_p            = ModelConfig::DEFAULT_TOP_P;
    float       default_min_p            = ModelConfig::DEFAULT_MIN_P;
    int         default_max_tokens       = 8192;
    std::string default_reasoning_effort = "high";
};

// Apply NEMOCHONK_DEFAULT_{TEMP,TOP_P,MIN_P,MAX_TOKENS,REASONING_EFFORT} env overrides to cfg.
void apply_server_config_env(ServerConfig & cfg);

int  run_http_server(Engine & engine, const TekkenTokenizer & tokenizer, const ServerConfig & cfg);
bool run_chat_codec_self_test(const TekkenTokenizer & tokenizer);

} // namespace nemochonk
