#include "nemochonk/safetensors.hpp"

#include "nemochonk/config.hpp"
#include "nemochonk/json.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>

namespace nemochonk {

namespace {

TensorDtype parse_dtype(const std::string & s) {
    if (s == "BF16") return TensorDtype::BF16;
    if (s == "F16")  return TensorDtype::F16;
    if (s == "F32")  return TensorDtype::F32;
    if (s == "U8")   return TensorDtype::U8;
    if (s == "I8")   return TensorDtype::I8;
    if (s == "I32")  return TensorDtype::I32;
    if (s == "I64")  return TensorDtype::I64;
    return TensorDtype::Unknown;
}

bool read_file_to_string(const std::string & path, std::string & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

} // namespace

const char * dtype_name(TensorDtype dt) {
    switch (dt) {
        case TensorDtype::BF16: return "BF16";
        case TensorDtype::F16:  return "F16";
        case TensorDtype::F32:  return "F32";
        case TensorDtype::U8:   return "U8";
        case TensorDtype::I8:   return "I8";
        case TensorDtype::I32:  return "I32";
        case TensorDtype::I64:  return "I64";
        default:                return "UNKNOWN";
    }
}

SafetensorsModel::~SafetensorsModel() {
    close();
}

void SafetensorsModel::close() {
    for (auto & sh : shards_) {
        if (sh.base && sh.base != MAP_FAILED) {
            munmap(sh.base, sh.size);
        }
        if (sh.fd >= 0) {
            ::close(sh.fd);
        }
        sh.base = nullptr;
        sh.fd   = -1;
        sh.size = 0;
    }
    shards_.clear();
}

bool SafetensorsModel::open(const std::string & model_dir, std::string & err) {
    close();
    entries_.clear();

    const std::string index_path = model_dir + "/consolidated.safetensors.index.json";
    std::string index_text;
    if (!read_file_to_string(index_path, index_text)) {
        err = "Failed to read " + index_path;
        return false;
    }

    Json index_json;
    if (!Json::parse(index_text, index_json) || !index_json.is_object()) {
        err = "Failed to parse JSON in " + index_path;
        return false;
    }
    const Json * wm = index_json.find("weight_map");
    if (!wm || !wm->is_object()) {
        err = "Missing weight_map in " + index_path;
        return false;
    }

    std::set<std::string> shard_names;
    for (const auto & kv : wm->as_object()) {
        if (kv.second.is_string()) {
            shard_names.insert(kv.second.as_string());
        }
    }
    if (shard_names.empty()) {
        err = "No shards listed in " + index_path;
        return false;
    }

    shards_.reserve(shard_names.size());
    for (const auto & sname : shard_names) {
        Shard sh;
        sh.path = model_dir + "/" + sname;
        sh.fd   = ::open(sh.path.c_str(), O_RDONLY);
        if (sh.fd < 0) {
            err = "Failed to open shard " + sh.path;
            close();
            return false;
        }
        struct stat st {};
        if (fstat(sh.fd, &st) != 0 || st.st_size < 8) {
            err = "Failed to stat shard " + sh.path;
            ::close(sh.fd);
            close();
            return false;
        }
        sh.size = static_cast<size_t>(st.st_size);
        sh.base = mmap(nullptr, sh.size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
        if (sh.base == MAP_FAILED) {
            err = "mmap failed for shard " + sh.path;
            ::close(sh.fd);
            close();
            return false;
        }

        uint64_t hlen = 0;
        std::memcpy(&hlen, sh.base, 8);
        if (8 + hlen > sh.size) {
            err = "Invalid header length in shard " + sh.path;
            munmap(sh.base, sh.size);
            ::close(sh.fd);
            close();
            return false;
        }

        std::string hdr_str(static_cast<const char *>(sh.base) + 8, static_cast<size_t>(hlen));
        Json hdr_json;
        if (!Json::parse(hdr_str, hdr_json) || !hdr_json.is_object()) {
            err = "Failed to parse safetensors header in " + sh.path;
            munmap(sh.base, sh.size);
            ::close(sh.fd);
            close();
            return false;
        }

        const int shard_idx = static_cast<int>(shards_.size());
        const size_t data_base = 8 + static_cast<size_t>(hlen);
        shards_.push_back(sh);

        for (const auto & kv : hdr_json.as_object()) {
            if (kv.first == "__metadata__") continue;
            if (!kv.second.is_object()) continue;

            const Json * j_dt  = kv.second.find("dtype");
            const Json * j_shp = kv.second.find("shape");
            const Json * j_off = kv.second.find("data_offsets");
            if (!j_dt || !j_shp || !j_off || !j_shp->is_array() || !j_off->is_array() ||
                j_off->as_array().size() != 2) {
                continue;
            }

            TensorEntry te;
            te.name      = kv.first;
            te.shard_idx = shard_idx;
            te.dtype     = parse_dtype(j_dt->as_string());
            for (const auto & d : j_shp->as_array()) {
                te.shape.push_back(d.as_int());
            }
            const size_t off0 = static_cast<size_t>(j_off->as_array()[0].as_int());
            const size_t off1 = static_cast<size_t>(j_off->as_array()[1].as_int());
            te.data_off = data_base + off0;
            te.nbytes   = off1 - off0;
            entries_.emplace(te.name, std::move(te));
        }
    }

    return true;
}

const TensorEntry * SafetensorsModel::find(const std::string & name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) return nullptr;
    return &it->second;
}

const void * SafetensorsModel::data_ptr(const TensorEntry & entry) const {
    if (entry.shard_idx < 0 || entry.shard_idx >= static_cast<int>(shards_.size())) return nullptr;
    const auto & sh = shards_[entry.shard_idx];
    if (!sh.base || entry.data_off + entry.nbytes > sh.size) return nullptr;
    return static_cast<const uint8_t *>(sh.base) + entry.data_off;
}

const void * SafetensorsModel::data_ptr(const std::string & name) const {
    const TensorEntry * e = find(name);
    return e ? data_ptr(*e) : nullptr;
}

bool SafetensorsModel::validate_nemochonk_tensors(std::string & err) const {
    auto check = [&](const std::string & name, TensorDtype dt, std::initializer_list<int64_t> shape) -> bool {
        const TensorEntry * e = find(name);
        if (!e) {
            err = "Missing tensor: " + name;
            return false;
        }
        if (e->dtype != dt) {
            err = "Dtype mismatch for " + name + ": got " + dtype_name(e->dtype) +
                  ", expected " + dtype_name(dt);
            return false;
        }
        std::vector<int64_t> exp(shape);
        if (e->shape != exp) {
            err = "Shape mismatch for " + name;
            return false;
        }
        return true;
    };

    if (!check("tok_embeddings.weight", TensorDtype::BF16, {ModelConfig::VOCAB_SIZE, ModelConfig::DIM})) return false;
    if (!check("norm.weight", TensorDtype::BF16, {ModelConfig::DIM})) return false;
    if (!check("output.weight", TensorDtype::BF16, {ModelConfig::VOCAB_SIZE, ModelConfig::DIM})) return false;
    if (!check("wide_residual_readout.read_logit", TensorDtype::BF16, {ModelConfig::NUM_RESIDUAL_STREAMS})) return false;

    SplitPlan plan;
    auto blocks = build_block_specs(plan);
    for (const auto & b : blocks) {
        const std::string mp = "layers." + std::to_string(b.mixer_sublayer);
        if (!check(mp + ".attention_norm.weight", TensorDtype::BF16, {ModelConfig::DIM})) return false;
        if (b.mixer == MixerType::GDP) {
            if (!check(mp + ".attention.wq.weight", TensorDtype::BF16, {ModelConfig::GDP_Q_DIM, ModelConfig::DIM})) return false;
            if (!check(mp + ".attention.wk.weight", TensorDtype::BF16, {ModelConfig::GDP_K_DIM, ModelConfig::DIM})) return false;
            if (!check(mp + ".attention.wv.weight", TensorDtype::BF16, {ModelConfig::GDP_V_DIM_TOTAL, ModelConfig::DIM})) return false;
            if (!check(mp + ".attention.wo.weight", TensorDtype::BF16, {ModelConfig::DIM, ModelConfig::GDP_O_DIM})) return false;
        } else {
            if (!check(mp + ".attention.wq.weight", TensorDtype::BF16, {4096, ModelConfig::DIM})) return false;
            if (!check(mp + ".attention.wq.qscale_weight", TensorDtype::F32, {4096, ModelConfig::DIM / 32})) return false;
            if (!check(mp + ".attention.wk.weight", TensorDtype::BF16, {256, ModelConfig::DIM})) return false;
            if (!check(mp + ".attention.indexer.wq_b.weight", TensorDtype::BF16, {512, ModelConfig::DIM})) return false;
        }

        if (b.ffn == FfnType::Dense) {
            const std::string fp = "layers." + std::to_string(b.ffn_sublayer);
            if (!check(fp + ".ffn.ffn.w1.weight", TensorDtype::BF16, {ModelConfig::DENSE_HIDDEN_DIM, ModelConfig::DIM})) return false;
            if (!check(fp + ".ffn.ffn.w1.qscale_weight", TensorDtype::F32, {ModelConfig::DENSE_HIDDEN_DIM, ModelConfig::DIM / 32})) return false;
        } else if (b.ffn == FfnType::MoE) {
            if (!check(mp + ".gate.weight", TensorDtype::BF16, {ModelConfig::MOE_NUM_EXPERTS, ModelConfig::DIM})) return false;
            if (!check(mp + ".router_biases", TensorDtype::F32, {ModelConfig::MOE_NUM_EXPERTS})) return false;
            if (!check(mp + ".experts.0.w1.weight", TensorDtype::U8, {ModelConfig::MOE_EXPERT_HIDDEN, ModelConfig::MOE_LATENT_DIM / 2})) return false;
            if (!check(mp + ".experts.511.w2.weight_scale", TensorDtype::U8, {ModelConfig::MOE_LATENT_DIM, ModelConfig::MOE_EXPERT_HIDDEN / 32})) return false;
        }
    }

    // MTP checks
    if (!check("mtp_linear.weight", TensorDtype::BF16, {ModelConfig::DIM, ModelConfig::DIM * 2})) return false;
    if (!check("mtp_linear.qscale_weight", TensorDtype::F32, {ModelConfig::DIM, (ModelConfig::DIM * 2) / 32})) return false;
    if (!check("mtp_layers.0.experts.0.w1.weight", TensorDtype::U8, {ModelConfig::MOE_EXPERT_HIDDEN, ModelConfig::MOE_LATENT_DIM / 2})) return false;

    return true;
}

} // namespace nemochonk
