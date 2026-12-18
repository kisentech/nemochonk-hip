#pragma once

#include "nemochonk/engine.hpp"
#include "nemochonk/tokenizer_tekken.hpp"

#include <cstdint>
#include <string>

namespace nemochonk {

struct ServerConfig {
    std::string host       = "127.0.0.1";
    int         port       = 8080;
    std::string api_key;
    std::string model_name = "NemoChonk-Nano-95B-A7B-Preview";
};

int  run_http_server(Engine & engine, const TekkenTokenizer & tokenizer, const ServerConfig & cfg);
bool run_chat_codec_self_test(const TekkenTokenizer & tokenizer);

} // namespace nemochonk
