#include "engine.hpp"
#include "json.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct Options {
    fs::path model, input, metrics, dump;
    int seqs = 80, rows = 2048, context = 4096, repeat = 1, decode_tile = default_decode_tile;
    double fraction = .94;
    float temperature = 0;
    uint64_t seed = 0;
    bool inspect = false, ignore_eos = false, warmup = false, profile_moe = false,
         exact_tiles = false, profile_phases = false;
};

static int positive(const std::string& v, int maximum) {
    size_t end = 0;
    long long n = std::stoll(v, &end);

    if (end != v.size() || n < 1 || n > maximum)
        throw std::runtime_error("invalid positive integer: " + v);

    return int(n);
}
static double number(const std::string& v) {
    size_t end = 0;
    double x = std::stod(v, &end);

    if (end != v.size() || !std::isfinite(x))
        throw std::runtime_error("invalid number: " + v);

    return x;
}
static Options options(int argc, char** argv) {
    Options o;

    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::runtime_error("missing value for " + flag);

            return argv[++i];
        };

        if (flag == "--model")
            o.model = value();
        else if (flag == "--input")
            o.input = value();
        else if (flag == "--metrics")
            o.metrics = value();
        else if (flag == "--dump-logits")
            o.dump = value();
        else if (flag == "--max-seqs")
            o.seqs = positive(value(), 65535);
        else if (flag == "--max-batch-tokens")
            o.rows = positive(value(), 65536);
        else if (flag == "--max-context")
            o.context = positive(value(), 1048576);
        else if (flag == "--repeat")
            o.repeat = positive(value(), 1000);
        else if (flag == "--moe-decode-tile") {
            o.decode_tile = positive(value(), 16);

            if (o.decode_tile != 8 && o.decode_tile != 16)
                throw std::runtime_error("decode tile must be 8 or 16");
        } else if (flag == "--profile-moe")
            o.profile_moe = true;
        else if (flag == "--moe-exact-tiles")
            o.exact_tiles = true;
        else if (flag == "--profile-phases")
            o.profile_phases = true;
        else if (flag == "--memory-fraction")
            o.fraction = number(value());
        else if (flag == "--temperature")
            o.temperature = number(value());
        else if (flag == "--seed") {
            std::string s = value();
            size_t end = 0;
            o.seed = std::stoull(s, &end);

            if (s.empty() || s.front() == '-' || end != s.size())
                throw std::runtime_error("invalid seed");
        } else if (flag == "--ignore-eos")
            o.ignore_eos = true;
        else if (flag == "--warmup")
            o.warmup = true;
        else if (flag == "--inspect")
            o.inspect = true;
        else if (flag == "--help" || flag == "-h") {
            std::cout
                << "qwen35 --model DIR [--input requests.jsonl] [--max-seqs N] [--max-batch-tokens N]\n"
                   "       [--max-context N] [--temperature T] [--seed N] [--ignore-eos] [--memory-fraction F]\n"
                   "       [--inspect] [--dump-logits DIR] [--warmup] [--repeat N] [--metrics FILE]\n"
                   "       [--moe-decode-tile 8|16] [--moe-exact-tiles] [--profile-moe] [--profile-phases]\n";
            std::exit(0);
        } else
            throw std::runtime_error("unknown option " + flag);
    }

    if (o.model.empty() || !(o.fraction > 0 && o.fraction <= 1) || !std::isfinite(o.temperature) ||
        o.temperature < 0)
        throw std::runtime_error(
            "supply --model DIR, a positive memory fraction <= 1 and a finite nonnegative temperature");

    if (o.profile_moe && (o.metrics.empty() || o.repeat != 1))
        throw std::runtime_error("--profile-moe requires --metrics FILE and one diagnostic trial");

    if (o.profile_phases && (o.metrics.empty() || o.profile_moe))
        throw std::runtime_error(
            "--profile-phases requires --metrics FILE and excludes --profile-moe");

    return o;
}

struct Request {
    json id;
    std::vector<int> prompt, teacher;
    int limit;
    float temperature;
    uint64_t seed;
};
static std::vector<int> tokens(const json& arr, int vocab) {
    if (!arr.is_array())
        throw std::runtime_error("token IDs must be an array");

    std::vector<int> ids;

    for (const auto& j : arr) {
        if (!j.is_number_unsigned() || j.get<uint64_t>() >= uint64_t(vocab))
            throw std::runtime_error("token outside vocabulary");

        ids.push_back(j.get<int>());
    }

    return ids;
}
static std::vector<Request> read_requests(std::istream& in, const Options& o, const Config& c) {
    std::vector<Request> requests;
    std::set<std::string> seen;
    std::string line;
    size_t lineno = 0;

    while (std::getline(in, line)) {
        ++lineno;

        if (line.find_first_not_of(" \t\r") == std::string::npos)
            continue;

        try {
            auto j = json::parse(line);
            Request r{};
            r.id = j.at("id");

            if (!r.id.is_string() && !r.id.is_number_integer())
                throw std::runtime_error("id must be a string or integer");

            std::string key = r.id.dump();

            if (!seen.insert(key).second)
                throw std::runtime_error("duplicate id");

            r.prompt = tokens(j.at("input_ids"), c.vocab);
            const auto& gen = j.at("max_new_tokens");

            if (r.prompt.empty() || !gen.is_number_unsigned() ||
                gen.get<uint64_t>() > uint64_t(o.context) ||
                r.prompt.size() + gen.get<uint64_t>() > uint64_t(o.context))
                throw std::runtime_error("empty prompt or request exceeds context limit");

            r.limit = gen.get<int>();
            r.temperature = j.value("temperature", o.temperature);

            if (!(r.temperature >= 0) || !std::isfinite(r.temperature))
                throw std::runtime_error("invalid temperature");
            if (j.contains("seed") && !j["seed"].is_number_unsigned())
                throw std::runtime_error("invalid seed");

            r.seed = j.value("seed", o.seed);

            for (unsigned char ch : key)
                r.seed = (r.seed ^ ch) * 1099511628211ULL;

            if (j.contains("teacher_ids")) {
                r.teacher = tokens(j.at("teacher_ids"), c.vocab);

                if (o.dump.empty() || int(r.teacher.size()) != r.limit)
                    throw std::runtime_error(
                        "teacher_ids requires --dump-logits and one ID per output");
            }

            requests.push_back(std::move(r));
        } catch (const std::exception& e) {
            throw std::runtime_error("input line " + std::to_string(lineno) + ": " + e.what());
        }
    }

    if (in.bad())
        throw std::runtime_error("error reading input");

    return requests;
}
struct State {
    int slot = -1, position = 0;
    std::vector<int> pages, generated;
    double last = 0;
};
static json percentiles(std::vector<double>& x) {
    if (x.empty())
        return nullptr;

    std::sort(x.begin(), x.end());
    auto q = [&](double p) {
        double ix = (x.size() - 1) * p;
        return x[size_t(ix)] + (ix - std::floor(ix)) * (x[size_t(std::ceil(ix))] - x[size_t(ix)]);
    };
    return {{"p50", q(.5)}, {"p95", q(.95)}};
}
// Pure decode with every slot full, other pure decode, decode plus prompt chunks, prompt chunks only.
constexpr std::array<const char*, 4> step_kinds = {"decode80", "decode", "mixed", "prefill"};
static int step_kind(const Batch& b) {
    if (b.is_decode80())
        return 0;
    if (b.decode_rows == int(b.rows.size()))
        return 1;

    return b.decode_rows ? 2 : 3;
}
struct KindStats {
    std::vector<double> ms;
    long long decode_rows = 0, prefill_rows = 0;
    StepPhases gpu;
    double gpu_total_ms = 0;
    std::vector<double> enqueue_ms, enqueue_share;
};
static json run(Engine& engine, const Config& c, const Options& o, const std::vector<Request>& req,
                bool emit, bool dump_logits) {
    std::vector<State> st(req.size());
    std::vector<int> slots(engine.slots), pages(engine.pages), active;
    std::iota(slots.rbegin(), slots.rend(), 0);
    std::iota(pages.rbegin(), pages.rend(), 0);
    size_t next = 0, inputs = 0, outputs = 0, peak = engine.used_memory();
    int steps = 0, max_active = 0;
    std::vector<double> ttft, itl, decode80_ms;
    std::array<KindStats, step_kinds.size()> kinds;
    json trace = json::array();
    json moe_samples = json::array();
    std::map<int, int> decode_sizes;
    auto result = [&](int i, const char* reason) {
        if (emit)
            std::cout << json{{"id", req[i].id},
                              {"output_ids", st[i].generated},
                              {"finish_reason", reason}}
                             .dump()
                      << '\n'
                      << std::flush;
    };
    auto start = Clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(Clock::now() - start).count(); };

    while (next < req.size() || !active.empty()) {
        while (next < req.size() && !slots.empty()) {
            int i = int(next);

            if (!req[i].limit) {
                result(i, "length");
                ++next;
                continue;
            }

            int length = int(req[i].prompt.size()) + req[i].limit - 1;
            int needed = (length + page_size - 1) / page_size;

            if (needed > engine.pages)
                throw std::runtime_error("request exceeds the entire KV pool");
            if (needed > int(pages.size()))
                break;

            auto& s = st[i];
            s.slot = slots.back();
            slots.pop_back();
            s.pages.assign(pages.end() - needed, pages.end());
            pages.resize(pages.size() - needed);
            engine.map_pages(s.slot, s.pages);
            active.push_back(i);
            ++next;
        }

        if (active.empty())
            continue;

        max_active = std::max(max_active, int(active.size()));
        Batch b;
        std::vector<int> sampled_requests;
        auto append = [&](int i, bool decode) {
            const auto& r = req[i];
            auto& s = st[i];
            int prompt = r.prompt.size(), first = b.rows.size();
            int n = decode ? 1 : std::min(o.rows - first, prompt - s.position);

            if (!n)
                return;

            b.segments.push_back({first, n, s.slot, s.position});

            for (int j = 0; j < n; ++j) {
                int id = decode ? (r.teacher.empty() ? s.generated.back()
                                                     : r.teacher[s.generated.size() - 1])
                                : r.prompt[s.position + j];
                b.rows.push_back({id, s.slot, s.position + j});
            }

            if (!decode)
                inputs += n;

            s.position += n;

            if (s.position >= prompt) {
                uint64_t seed = r.seed + 0x9e3779b97f4a7c15ULL * (s.generated.size() + 1);
                b.samples.push_back({first + n - 1, r.temperature, seed});
                sampled_requests.push_back(i);
            }
        };
        // Snapshot the phases so a request ending prefill is sampled exactly once.
        std::vector<int> prefill;
        int decoding = 0;

        for (int i : active) {
            if (st[i].position >= int(req[i].prompt.size())) {
                append(i, true);
                ++decoding;
            } else
                prefill.push_back(i);
        }

        if (decoding)
            ++decode_sizes[decoding];

        for (int i : prefill) {
            if (int(b.rows.size()) == o.rows)
                break;

            append(i, false);
        }

        b.decode_rows = decoding;
        const bool decode80 = b.is_decode80();
        const size_t sample_number = decode80_ms.size() + 1;
        const bool profile = o.profile_moe && emit && decode80 &&
                             (sample_number == 1 || sample_number == 64 || sample_number == 513);
        std::vector<MoeLayerProfile> layer_profile;
        std::vector<float> logits;
        StepPhases phases;
        const double step_start = elapsed();
        auto ids =
            engine.step(b, dump_logits ? &logits : nullptr, profile ? &layer_profile : nullptr,
                        moe_samples.size() % 2 == 0, o.profile_phases ? &phases : nullptr);
        double now = elapsed();
        const double step_ms = (now - step_start) * 1000;

        if (decode80)
            decode80_ms.push_back(step_ms);

        {
            const int prefill_rows = int(b.rows.size()) - decoding;
            auto& k = kinds[step_kind(b)];
            k.ms.push_back(step_ms);
            k.decode_rows += decoding;
            k.prefill_rows += prefill_rows;
            json entry = {decoding, prefill_rows, int(b.segments.size()), step_ms};

            if (o.profile_phases) {
                const float parts[] = {phases.embed_ms,    phases.attention_ms, phases.delta_ms,
                                       phases.moe_full_ms, phases.moe_delta_ms, phases.head_ms};
                float* sums[] = {&k.gpu.embed_ms,    &k.gpu.attention_ms, &k.gpu.delta_ms,
                                 &k.gpu.moe_full_ms, &k.gpu.moe_delta_ms, &k.gpu.head_ms};
                float total = 0;

                for (size_t j = 0; j < std::size(parts); ++j) {
                    *sums[j] += parts[j];
                    total += parts[j];
                    entry.push_back(parts[j]);
                }

                k.gpu_total_ms += total;
                k.gpu.enqueue_ms += phases.enqueue_ms;
                k.enqueue_ms.push_back(phases.enqueue_ms);

                if (total > 0)
                    k.enqueue_share.push_back(phases.enqueue_ms / total);

                entry.push_back(phases.enqueue_ms);
            }

            trace.push_back(std::move(entry));
        }

        if (profile) {
            json layers = json::array();

            for (const auto& layer : layer_profile)
                layers.push_back({{"expert_counts", layer.counts},
                                  {"eight_first", layer.eight_first},
                                  {"router_ms", layer.router_ms},
                                  {"shared_combine_ms", layer.shared_ms},
                                  {"tile8_ms", layer.tile8_ms},
                                  {"tile16_ms", layer.tile16_ms}});

            moe_samples.push_back({{"step", steps + 1},
                                   {"decode80_step", sample_number},
                                   {"layers", std::move(layers)}});
        }

        for (size_t j = 0; j < ids.size(); ++j) {
            int i = sampled_requests[j], token = ids[j];
            auto& s = st[i];
            const auto& r = req[i];

            if (dump_logits) {
                fs::path path = o.dump / (std::to_string(i) + ".f32");
                std::ofstream file(path, std::ios::binary | (s.generated.empty() ? std::ios::trunc
                                                                                 : std::ios::app));

                if (!file.write(reinterpret_cast<char*>(logits.data() + j * c.vocab),
                                size_t(c.vocab) * sizeof(float)))
                    throw std::runtime_error("cannot write " + path.string());
            }

            if (s.generated.empty())
                ttft.push_back(now * 1000);
            else
                itl.push_back((now - s.last) * 1000);

            s.last = now;
            s.generated.push_back(token);
            ++outputs;
            bool eos = !o.ignore_eos && std::find(c.eos.begin(), c.eos.end(), token) != c.eos.end();

            if (eos || int(s.generated.size()) == r.limit) {
                result(i, eos ? "eos" : "length");
                slots.push_back(s.slot);
                s.slot = -1;
                pages.insert(pages.end(), s.pages.begin(), s.pages.end());
                s.pages.clear();
            }
        }

        active.erase(
            std::remove_if(active.begin(), active.end(), [&](int i) { return st[i].slot < 0; }),
            active.end());
        ++steps;

        if (steps == 1 || steps % 32 == 0)
            peak = std::max(peak, engine.used_memory());
    }

    double seconds = elapsed();
    json histogram = json::object();

    for (const auto& [size, count] : decode_sizes)
        histogram[std::to_string(size)] = count;

    json record = {
        {"seconds", seconds},
        {"input_tokens", inputs},
        {"output_tokens", outputs},
        {"output_tokens_per_second", outputs / seconds},
        {"steps", steps},
        {"max_active", max_active},
        {"decode_batch_histogram", histogram},
        {"ttft_ms", percentiles(ttft)},
        {"inter_token_ms", percentiles(itl)},
        {"peak_vram_mib", double(peak) / (1 << 20)},
        {"decode80_steps", decode80_ms.size()},
        {"decode80_seconds", std::accumulate(decode80_ms.begin(), decode80_ms.end(), 0.0) / 1000},
        {"decode80_ms", percentiles(decode80_ms)}};
    json by_kind = json::object();

    for (size_t i = 0; i < kinds.size(); ++i) {
        auto& k = kinds[i];
        json entry = {{"steps", k.ms.size()},
                      {"seconds", std::accumulate(k.ms.begin(), k.ms.end(), 0.0) / 1000},
                      {"decode_rows", k.decode_rows},
                      {"prefill_rows", k.prefill_rows},
                      {"ms", percentiles(k.ms)}};

        if (o.profile_phases)
            entry["gpu_seconds"] = {{"embed", k.gpu.embed_ms / 1000},
                                    {"full_attention", k.gpu.attention_ms / 1000},
                                    {"delta_net", k.gpu.delta_ms / 1000},
                                    {"moe_after_full_attention", k.gpu.moe_full_ms / 1000},
                                    {"moe_after_delta_net", k.gpu.moe_delta_ms / 1000},
                                    {"head_and_sampling", k.gpu.head_ms / 1000},
                                    {"total", k.gpu_total_ms / 1000}};

        if (o.profile_phases) {
            // Upper bound on GPU idle time waiting for launches, valid without per-layer host syncs.
            entry["host_enqueue_seconds"] = k.gpu.enqueue_ms / 1000;
            entry["host_enqueue_ms"] = percentiles(k.enqueue_ms);
            entry["host_enqueue_to_gpu_ratio"] = percentiles(k.enqueue_share);
        }

        by_kind[step_kinds[i]] = std::move(entry);
    }

    record["step_kinds"] = std::move(by_kind);
    json columns = {"decode_rows", "prefill_rows", "segments", "wall_ms"};

    if (o.profile_phases)
        for (const char* name :
             {"embed_ms", "full_attention_ms", "delta_net_ms", "moe_after_full_attention_ms",
              "moe_after_delta_net_ms", "head_and_sampling_ms", "host_enqueue_ms"})
            columns.push_back(name);

    record["step_trace_columns"] = std::move(columns);
    record["step_trace"] = std::move(trace);

    if (o.profile_moe && emit)
        record["moe_profile"] = std::move(moe_samples);

    return record;
}

int main(int argc, char** argv) {
    try {
        auto o = options(argc, argv);
        Checkpoint model(o.model);

        if (o.inspect) {
            std::cout << json{{"text_tensors", model.tensors.size()},
                              {"text_weight_bytes", model.weight_bytes},
                              {"layers", model.c.full.size()},
                              {"full_attention_layers",
                               std::count(model.c.full.begin(), model.c.full.end(), true)}}
                             .dump()
                      << '\n';
            return 0;
        }

        o.context = std::min(o.context, model.c.max_context);
        std::ifstream file;

        if (!o.input.empty() && o.input != "-") {
            file.open(o.input);

            if (!file)
                throw std::runtime_error("cannot open " + o.input.string());
        }

        auto requests = read_requests(file.is_open() ? file : std::cin, o, model.c);

        if (requests.empty())
            return 0;

        int seqs = std::min<size_t>(o.seqs, requests.size());
        Engine engine(model, seqs, o.rows, o.context, o.fraction, o.decode_tile, o.exact_tiles);

        if (!o.dump.empty())
            fs::create_directories(o.dump);

        if (o.warmup) {
            std::vector<Request> warm;

            for (const auto& request : requests) {
                if (!request.limit)
                    continue;

                auto r = request;
                r.prompt.resize(
                    std::min<size_t>(r.prompt.size(), std::max(1, std::min(32, o.context - 2))));
                r.limit = std::min(2, o.context - int(r.prompt.size()));
                r.teacher.clear();
                warm.push_back(std::move(r));

                if (int(warm.size()) == engine.slots)
                    break;
            }

            run(engine, model.c, o, warm, false, false);
        }

        json metrics = {{"slots", engine.slots},
                        {"kv_pages", engine.pages},
                        {"page_size", page_size},
                        {"max_batch_tokens", o.rows},
                        {"context", o.context},
                        {"requests", requests.size()},
                        {"moe_decode80_tile_rows", o.decode_tile},
                        {"moe_exact_tiles", o.exact_tiles},
                        {"profile_moe", o.profile_moe},
                        {"profile_phases", o.profile_phases},
                        {"trials", json::array()}};

        for (int trial = 0; trial < o.repeat; ++trial) {
            bool last = trial + 1 == o.repeat;
            auto record = run(engine, model.c, o, requests, last, last && !o.dump.empty());
            metrics["trials"].push_back(record);
            std::cerr << "Trial " << trial + 1 << ": " << record["output_tokens"] << " tokens in "
                      << record["seconds"] << " s (" << record["output_tokens_per_second"]
                      << " tok/s)\n";

            if (!o.metrics.empty()) {
                std::ofstream out(o.metrics);

                if (!(out << metrics.dump(2) << '\n'))
                    throw std::runtime_error("cannot write metrics");
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "qwen35: " << e.what() << '\n';
        return 1;
    }
}
