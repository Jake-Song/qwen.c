#include "scheduler.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>

using Clock = std::chrono::steady_clock;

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
    bool retention_set = false;

    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::runtime_error("missing value for " + flag);

            return argv[++i];
        };

        if (flag == "--model")
            o.model = value();
        else if (flag == "--serve")
            o.serve = true;
        else if (flag == "--sync-steps")
            o.sync_steps = true;
        else if (flag == "--longest-output-first")
            o.longest_output_first = true;
        else if (flag == "--max-waiting")
            o.max_waiting = positive(value(), 65535);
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
        else if (flag == "--prefill-batch-min")
            o.prefill_batch_min = positive(value(), 65536);
        else if (flag == "--prefix-cache") {
            if (i + 1 < argc && std::isdigit(static_cast<unsigned char>(argv[i + 1][0])))
                throw std::runtime_error("--prefix-cache takes no value: cached GDN states share "
                                         "the KV pool, which --kv-blocks can cap");
            o.prefix_cache = true;
        } else if (flag == "--prefix-retention") {
            const std::string mode = value();
            if (mode != "sparse" && mode != "all")
                throw std::runtime_error("--prefix-retention must be sparse or all");
            o.all_boundaries = mode == "all";
            retention_set = true;
        } else if (flag == "--kv-blocks")
            o.kv_blocks = positive(value(), std::numeric_limits<int>::max());
        else if (flag == "--max-context")
            o.context = positive(value(), 1048576);
        else if (flag == "--repeat")
            o.repeat = positive(value(), 1000);
        else if (flag == "--profile-moe")
            o.profile_moe = true;
        else if (flag == "--moe-exact-tiles")
            o.exact_tiles = true; // Always on: the expert GEMMs read the tile count on the GPU.
        else if (flag == "--cuda-graphs")
            o.cuda_graphs = value() == "0" ? 0 : positive(argv[i], 65535);
        else if (flag == "--mixed-graph-buckets")
            o.mixed_graph_buckets = value() == "0" ? 0 : positive(argv[i], 65535);
        else if (flag == "--flash-attention")
            o.flash_attention = true;
        else if (flag == "--mtp-k") {
            auto k = value();
            o.mtp_depth = k == "0" ? 0 : positive(k, max_mtp_depth);
        } else if (flag == "--recurrent-delta")
            o.recurrent_delta = true;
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
                   "       [--serve [--sync-steps] [--max-waiting N]] [--prefill-batch-min N] [--prefix-cache] [--kv-blocks N]\n"
                   "       --prefix-cache reuses prompt prefixes; cached KV blocks and GDN states fill the memory\n"
                   "       left after the request slots and share one LRU queue (default off).\n"
                   "       [--prefix-retention sparse|all] keeps GDN states at the boundaries a later request\n"
                   "       can resume from, the prompt end and shared-prefix junctions, as vLLM does (sparse,\n"
                   "       default), or at every 1,088-token prompt boundary (all).\n"
                   "       --kv-blocks caps the KV pool at N blocks (default: every slot at full context,\n"
                   "       or all remaining memory with --prefix-cache).\n"
                   "       [--inspect] [--dump-logits DIR] [--warmup] [--repeat N] [--metrics FILE]\n"
                   "       [--longest-output-first] (offline batches only)\n"
                   "       [--flash-attention] [--cuda-graphs N] [--recurrent-delta] [--mtp-k 0..8] [--profile-moe] [--profile-phases]\n"
                   "       --cuda-graphs keeps up to N CUDA graphs of FlashAttention steps (default 256, 0 disables).\n"
                   "       --mixed-graph-buckets N keeps N shape buckets per graph type for mixed steps (default 0).\n"
                   "       --max-seqs defaults to 106 with --flash-attention, otherwise 80.\n"
                   "       --profile-moe defaults to 80 slots for its 80-row decode samples.\n";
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

    if (retention_set && !o.prefix_cache)
        throw std::runtime_error("--prefix-retention requires --prefix-cache");

    if (o.mixed_graph_buckets && !o.flash_attention)
        throw std::runtime_error("--mixed-graph-buckets requires --flash-attention");

    if (o.serve && (o.inspect || !o.input.empty() || !o.metrics.empty() || !o.dump.empty() ||
                    o.warmup || o.repeat != 1))
        throw std::runtime_error("--serve reads stdin and does not support offline diagnostics");

    if (o.sync_steps && !o.serve)
        throw std::runtime_error("--sync-steps requires --serve");

    if (o.serve && o.longest_output_first)
        throw std::runtime_error("--longest-output-first requires an offline batch");

    if (o.seqs == 0)
        o.seqs = o.flash_attention && !o.profile_moe ? 106 : 80;

    return o;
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
            Request r = parse_request(json::parse(line), o, c);
            if (!seen.insert(r.id.dump()).second)
                throw std::runtime_error("duplicate id");

            requests.push_back(std::move(r));
        } catch (const std::exception& e) {
            throw std::runtime_error("input line " + std::to_string(lineno) + ": " + e.what());
        }
    }

    if (in.bad())
        throw std::runtime_error("error reading input");

    return requests;
}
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
// Pure 80-row decode, other pure decode, decode plus prompt chunks, prompt chunks only.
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
    Scheduler scheduler(engine, o.rows, o.mtp_depth, o.prefill_batch_min, o.all_boundaries);
    size_t next = 0, inputs = 0, outputs = 0, peak = engine.used_memory();
    int steps = 0, max_active = 0;
    std::vector<double> ttft, itl, decode80_ms;
    std::array<KindStats, step_kinds.size()> kinds;
    json trace = json::array();
    json moe_samples = json::array();
    std::map<int, int> decode_sizes;
    auto result = [&](const Request& r, const std::vector<int>& generated, const char* reason) {
        if (emit)
            std::cout
                << json{{"id", r.id}, {"output_ids", generated}, {"finish_reason", reason}}.dump()
                << '\n'
                << std::flush;
    };
    const GraphStats graphs_before = engine.graph_stats();
    const GraphStats mixed_graphs_before = engine.mixed_graph_stats();
    auto start = Clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(Clock::now() - start).count(); };

    std::vector<size_t> order(req.size());
    std::iota(order.begin(), order.end(), size_t(0));
    if (o.longest_output_first) {
        // With the whole queue available, start long generations first to reduce the
        // low-occupancy tail. Preserve submission order for equal output budgets.
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return req[a].limit > req[b].limit; });
    }

    while (next < req.size() || scheduler.has_work()) {
        while (next < req.size()) {
            const size_t index = order[next];
            const auto& r = req[index];
            if (!r.limit) {
                result(r, {}, "length");
            } else {
                if (!scheduler.fits(r))
                    throw std::runtime_error("request exceeds the entire KV pool");
                if (!scheduler.can_admit(r))
                    break;

                scheduler.admit(r, int(index));
                inputs += r.prompt.size();
            }
            ++next;
        }

        if (!scheduler.has_work())
            continue;

        max_active = std::max(max_active, scheduler.running());
        auto step = scheduler.next_batch();
        const Batch& b = step.batch;
        const int decoding = b.decode_rows;
        if (decoding)
            ++decode_sizes[decoding];

        const bool decode80 = b.is_decode80();
        const size_t sample_number = decode80_ms.size() + 1;
        const bool profile = o.profile_moe && emit && decode80 &&
                             (sample_number == 1 || sample_number == 64 || sample_number == 513);
        std::vector<MoeLayerProfile> layer_profile;
        std::vector<float> logits;
        StepPhases phases;
        MtpStepTiming mtp_timing;
        const double step_start = elapsed();
        auto ids =
            engine.step(b, dump_logits ? &logits : nullptr, profile ? &layer_profile : nullptr,
                        o.profile_phases ? &phases : nullptr);
        const double verify_end = elapsed();
        mtp_timing.verify_ms = (verify_end - step_start) * 1000.0;
        scheduler.finish_step(step, ids, dump_logits ? &logits : nullptr, c, o.ignore_eos,
                              o.mtp_depth ? &mtp_timing : nullptr);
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

            if (o.mtp_depth) {
                entry.push_back(mtp_timing.emitted);
                entry.push_back(mtp_timing.verify_ms);
                entry.push_back(mtp_timing.cpu_match_ms);
                entry.push_back(mtp_timing.post_draft_ms);
                for (int d = 0; d < o.mtp_depth; ++d) {
                    entry.push_back(mtp_timing.draft_ms[d]);
                    entry.push_back(mtp_timing.draft_rows[d]);
                    entry.push_back(mtp_timing.draft_direct[d]);
                }
            }

            trace.push_back(std::move(entry));
        }

        if (profile) {
            json layers = json::array();

            for (const auto& layer : layer_profile)
                layers.push_back({{"expert_counts", layer.counts},
                                  {"router_ms", layer.router_ms},
                                  {"shared_combine_ms", layer.shared_ms},
                                  {"stage_ms", layer.stage_ms}});

            moe_samples.push_back({{"step", steps + 1},
                                   {"decode80_step", sample_number},
                                   {"layers", std::move(layers)}});
        }

        for (size_t j = 0; j < ids.size(); ++j) {
            int token = ids[j];
            auto it = step.sampled[j];
            auto& s = *it;

            if (dump_logits) {
                fs::path path = o.dump / (std::to_string(s.index) + ".f32");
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
            if (const char* reason = s.finish_reason(c, o.ignore_eos)) {
                result(s.request, s.generated, reason);
                scheduler.release(it);
            }
        }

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
        {"prefix_cache", scheduler.prefix_stats()},
        {"preemptions", scheduler.preemptions},
        {"recomputed_tokens", scheduler.recomputed_tokens},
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
    record["cuda_graphs"] = graph_counters(engine.graph_stats(), graphs_before);
    record["mixed_cuda_graphs"] = graph_counters(engine.mixed_graph_stats(), mixed_graphs_before);
    if (o.mtp_depth) {
        record["mtp"] = {{"verification_rounds", scheduler.verification_rounds},
                         {"proposed_by_depth", scheduler.proposed},
                         {"eligible_by_depth", scheduler.eligible},
                         {"accepted_by_depth", scheduler.accepted},
                         {"cpu_match_seconds", scheduler.cpu_match_seconds},
                         {"post_draft_seconds", scheduler.post_draft_seconds},
                         {"draft_seconds_by_depth", scheduler.draft_seconds},
                         {"draft_calls_by_depth", scheduler.draft_calls},
                         {"draft_rows_by_depth", scheduler.draft_rows_total},
                         {"draft_direct_by_depth", scheduler.draft_direct},
                         {"draft_captures_by_depth", scheduler.draft_captures},
                         {"draft_replays_by_depth", scheduler.draft_replays}};
    }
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

    if (o.mtp_depth) {
        for (const char* name : {"emitted", "verify_ms", "cpu_match_ms", "post_draft_ms"})
            columns.push_back(name);
        for (int d = 0; d < o.mtp_depth; ++d) {
            columns.push_back("draft" + std::to_string(d) + "_ms");
            columns.push_back("draft" + std::to_string(d) + "_rows");
            columns.push_back("draft" + std::to_string(d) + "_direct");
        }
    }

    record["step_trace_columns"] = std::move(columns);
    record["step_trace"] = std::move(trace);

    if (o.profile_moe && emit)
        record["moe_profile"] = std::move(moe_samples);

    return record;
}

int main(int argc, char** argv) {
    try {
        auto o = options(argc, argv);
        Checkpoint model(o.model, o.mtp_depth > 0);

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
        if (o.serve) {
            Engine engine(model, o.seqs, o.rows, o.context, o.fraction, o.flash_attention,
                          o.recurrent_delta, o.mtp_depth, o.cuda_graphs, o.mixed_graph_buckets,
                          o.prefix_cache, o.kv_blocks);
            serve(engine, model.c, o);
            return 0;
        }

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
        Engine engine(model, seqs, o.rows, o.context, o.fraction, o.flash_attention,
                      o.recurrent_delta, o.mtp_depth, o.cuda_graphs, o.mixed_graph_buckets,
                      o.prefix_cache, o.kv_blocks);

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
                        {"prefill_batch_min", o.prefill_batch_min},
                        {"longest_output_first", o.longest_output_first},
                        {"context", o.context},
                        {"requests", requests.size()},
                        {"moe_exact_tiles", o.exact_tiles},
                        {"flash_attention", o.flash_attention},
                        {"cuda_graphs", o.flash_attention ? o.cuda_graphs : 0},
                        {"mixed_graph_buckets", o.mixed_graph_buckets},
                        {"force_recurrent_delta", o.recurrent_delta},
                        {"mtp_k", o.mtp_depth},
                        {"memory_fraction", o.fraction},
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
