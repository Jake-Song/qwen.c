#include "checkpoint.hpp"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

using json = nlohmann::json;
namespace fs = std::filesystem;

static json read_json(const fs::path& path) {
    std::ifstream f(path);

    if (!f)
        throw std::runtime_error("cannot open " + path.string());

    return json::parse(f);
}

static int dimension(const json& j, const char* key, int limit = 1048576) {
    const auto& v = j.at(key);

    if (!v.is_number_unsigned() || v.get<uint64_t>() == 0 || v.get<uint64_t>() > uint64_t(limit))
        throw std::runtime_error(std::string("invalid ") + key);

    return v.get<int>();
}

static Config read_config(const fs::path& dir) {
    auto root = read_json(dir / "config.json");
    const auto& j = root.at("text_config");

    if (j.at("model_type") != "qwen3_5_moe_text" || j.value("attention_bias", false) ||
        !j.value("attn_output_gate", true) ||
        j.value("hidden_act", std::string("silu")) != "silu" ||
        !j.value("mlp_only_layers", std::vector<int>{}).empty())
        throw std::runtime_error("expected gated Qwen3.5 MoE text architecture");

    Config c{};
    c.hidden = dimension(j, "hidden_size", 65536);
    c.vocab = dimension(j, "vocab_size");
    c.heads = dimension(j, "num_attention_heads", 256);
    c.kv_heads = dimension(j, "num_key_value_heads", 256);
    c.head_dim = dimension(j, "head_dim", 256);
    c.key_heads = dimension(j, "linear_num_key_heads", 256);
    c.value_heads = dimension(j, "linear_num_value_heads", 256);
    c.dk = dimension(j, "linear_key_head_dim", 256);
    c.dv = dimension(j, "linear_value_head_dim", 256);
    c.conv = dimension(j, "linear_conv_kernel_dim", 8);
    c.experts = dimension(j, "num_experts", 256);
    c.top = dimension(j, "num_experts_per_tok", 32);
    c.intermediate = dimension(j, "moe_intermediate_size", 65536);
    c.shared = dimension(j, "shared_expert_intermediate_size", 65536);
    c.max_context = dimension(j, "max_position_embeddings");
    c.eps = j.at("rms_norm_eps");
    const auto& rope = j.at("rope_parameters");
    double rotary = c.head_dim * rope.at("partial_rotary_factor").get<double>();

    if (!(rotary >= 2 && rotary <= c.head_dim && rotary == std::floor(rotary)))
        throw std::runtime_error("invalid rotary dimension");

    c.rotary_dim = int(rotary);
    c.theta = rope.at("rope_theta");
    c.mtp_layers = j.value("mtp_num_hidden_layers", 0);
    c.mtp_dedicated_embeddings = j.value("mtp_use_dedicated_embeddings", false);
    c.tied = j.value("tie_word_embeddings", root.value("tie_word_embeddings", false));

    if (c.top > c.experts || c.heads % c.kv_heads || c.value_heads % c.key_heads ||
        c.rotary_dim % 2 || !(c.eps > 0) || !(c.theta > 0) ||
        rope.value("rope_type", std::string("default")) != "default")
        throw std::runtime_error("unsupported head grouping, rotary or MoE configuration");

    for (const auto& t : j.at("layer_types")) {
        if (t != "full_attention" && t != "linear_attention")
            throw std::runtime_error("unknown attention type");

        c.full.push_back(t == "full_attention");
    }

    if (c.full.size() != size_t(dimension(j, "num_hidden_layers", 512)))
        throw std::runtime_error("layer_types length mismatch");

    json eos = j.at("eos_token_id");

    if (fs::exists(dir / "generation_config.json")) {
        auto gen = read_json(dir / "generation_config.json");
        eos = gen.value("eos_token_id", eos);
    }

    if (!eos.is_array())
        eos = json::array({eos});

    for (const auto& id : eos) {
        if (!id.is_number_unsigned() || id.get<uint64_t>() >= uint64_t(c.vocab))
            throw std::runtime_error("invalid EOS id");

        c.eos.push_back(id.get<int>());
    }

    return c;
}

Checkpoint::Checkpoint(const fs::path& dir, bool load_mtp) : c(read_config(dir)) {
    using Dims = std::vector<int>;
    std::map<std::string, Dims> wanted;
    const std::string base = "model.language_model.";
    wanted[base + "embed_tokens.weight"] = {c.vocab, c.hidden};
    wanted[base + "norm.weight"] = {c.hidden};

    if (!c.tied)
        wanted["lm_head.weight"] = {c.vocab, c.hidden};

    if (load_mtp) {
        if (c.mtp_layers != 1 || c.mtp_dedicated_embeddings)
            throw std::runtime_error("MTP requires one head layer with shared token embeddings");
        wanted["mtp.fc.weight"] = {c.hidden, 2 * c.hidden};
        for (auto name : {"mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight",
                          "mtp.pre_fc_norm_hidden.weight"})
            wanted[name] = {c.hidden};
    }
    for (size_t i = 0; i < c.full.size() + size_t(load_mtp); ++i) {
        const bool mtp = i == c.full.size();
        std::string p = mtp ? "mtp.layers.0." : base + "layers." + std::to_string(i) + ".";
        auto add = [&](const char* name, Dims shape) {
            wanted.emplace(p + name, std::move(shape));
        };
        add("input_layernorm.weight", {c.hidden});
        add("post_attention_layernorm.weight", {c.hidden});
        add("mlp.gate.weight", {c.experts, c.hidden});
        if (mtp) {
            for (int e = 0; e < c.experts; ++e) {
                auto prefix = p + "mlp.experts." + std::to_string(e) + ".";
                wanted[prefix + "gate_proj.weight"] = {c.intermediate, c.hidden};
                wanted[prefix + "up_proj.weight"] = {c.intermediate, c.hidden};
                wanted[prefix + "down_proj.weight"] = {c.hidden, c.intermediate};
            }
        } else {
            add("mlp.experts.gate_up_proj", {c.experts, 2 * c.intermediate, c.hidden});
            add("mlp.experts.down_proj", {c.experts, c.hidden, c.intermediate});
        }
        add("mlp.shared_expert.gate_proj.weight", {c.shared, c.hidden});
        add("mlp.shared_expert.up_proj.weight", {c.shared, c.hidden});
        add("mlp.shared_expert.down_proj.weight", {c.hidden, c.shared});
        add("mlp.shared_expert_gate.weight", {1, c.hidden});

        if (mtp || c.full[i]) {
            add("self_attn.q_proj.weight", {2 * c.qwidth(), c.hidden});
            add("self_attn.k_proj.weight", {c.kvwidth(), c.hidden});
            add("self_attn.v_proj.weight", {c.kvwidth(), c.hidden});
            add("self_attn.o_proj.weight", {c.hidden, c.qwidth()});
            add("self_attn.q_norm.weight", {c.head_dim});
            add("self_attn.k_norm.weight", {c.head_dim});
        } else {
            add("linear_attn.in_proj_qkv.weight", {c.channels(), c.hidden});
            add("linear_attn.in_proj_z.weight", {c.vwidth(), c.hidden});
            add("linear_attn.in_proj_b.weight", {c.value_heads, c.hidden});
            add("linear_attn.in_proj_a.weight", {c.value_heads, c.hidden});
            add("linear_attn.conv1d.weight", {c.channels(), 1, c.conv});
            add("linear_attn.dt_bias", {c.value_heads});
            add("linear_attn.A_log", {c.value_heads});
            add("linear_attn.norm.weight", {c.dv});
            add("linear_attn.out_proj.weight", {c.hidden, c.vwidth()});
        }
    }

    std::map<fs::path, std::vector<std::string>> shards;

    if (fs::exists(dir / "model.safetensors.index.json")) {
        const auto index = read_json(dir / "model.safetensors.index.json").at("weight_map");

        for (const auto& entry : wanted) {
            fs::path name = index.at(entry.first).get<std::string>();

            if (name.empty() || name != name.filename() || name.extension() != ".safetensors")
                throw std::runtime_error("invalid checkpoint shard name");

            shards[dir / name].push_back(entry.first);
        }
    } else {
        for (const auto& entry : wanted)
            shards[dir / "model.safetensors"].push_back(entry.first);
    }

    for (const auto& [path, names] : shards) {
        std::ifstream f(path, std::ios::binary);
        uint64_t size = fs::file_size(path), len = 0;

        if (!f.read(reinterpret_cast<char*>(&len), 8) || len > 100000000 || len > size - 8)
            throw std::runtime_error("bad safetensors header in " + path.string());

        std::string header(len, ' ');

        if (!f.read(header.data(), len))
            throw std::runtime_error("truncated " + path.string());

        auto h = json::parse(header);
        std::vector<std::pair<uint64_t, uint64_t>> ranges;

        for (const auto& name : names) {
            const auto& t = h.at(name);
            Dims dims = wanted.at(name);

            if (t.at("shape") != dims)
                throw std::runtime_error("wrong shape for " + name);

            bool fp32 = t.at("dtype") == "F32";

            if (t.at("dtype") != "BF16" && !(fp32 && dims.size() == 1))
                throw std::runtime_error("wrong dtype for " + name);

            uint64_t bytes = fp32 ? 4 : 2;

            for (int d : dims) {
                if (bytes > UINT64_MAX / d)
                    throw std::runtime_error("shape overflow: " + name);

                bytes *= d;
            }

            const auto& offsets = t.at("data_offsets");

            if (offsets.size() != 2 || !offsets[0].is_number_unsigned() ||
                !offsets[1].is_number_unsigned())
                throw std::runtime_error("invalid data_offsets for " + name);

            uint64_t start = offsets[0], end = offsets[1];

            if (end < start || end - start != bytes || end > size - 8 - len)
                throw std::runtime_error("invalid byte range for " + name);

            ranges.emplace_back(start, end);
            tensors.emplace(name, Tensor{path, 8 + len + start, bytes, fp32});
            weight_bytes += bytes;
        }

        std::sort(ranges.begin(), ranges.end());

        for (size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i - 1].second > ranges[i].first)
                throw std::runtime_error("overlapping weights in " + path.string());
    }
}
