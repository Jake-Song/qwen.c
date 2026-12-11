"""Model qwen.c's prefix cache on recorded Pi replays.

The cache follows src/scheduler.cpp. One attention group and three GDN groups share a pool of
1,088-token blocks. A new request reuses the deepest prompt boundary whose attention blocks and all
three GDN states are cached. Its prefill saves a GDN state at every boundary it crosses, and each
GDN group keeps at most `cap` states in LRU order.

The worker follows Scheduler::build_batch: each step serves decode rows first and then prompt
chunks in admission order within 2,048 rows, cut at block boundaries. A linear step-time model,
fitted to the recorded time to first token, places each save in time. Clients are closed loops:
a turn is sent when the previous request on its client thread has finished, after the recorded
gap. Decode keeps its recorded duration. With `forced`, each admission reuses exactly the recorded
depth, which keeps the replay on the recorded path and tests one admission at a time.

In every recorded run, one of the four first turns sent at the start reached the worker well
before the other three (qwen.c time to first token about 210 against 570 ms), so those three
reused its first block. The model admits them `cold_ms` after the start.

The model has no slot limit or waiting queue, and the replay records no admission order under a
burst, so it covers the serial and sessions4 profiles (at most four requests in flight).

    python -I tools/prefix_sim.py --model tokenizer-dir --trace pi-inputs --raw pi-raw \
        --output prefix-sim.json

`--trace` is the extracted benchmarks/pi-coding-inputs.tar.gz and `--raw` an extracted Pi run
archive (results/{qwen,vllm}-{0,3}/<profile>-r<N>.json.gz and .after.prom). Its runner starts a
fresh server for each profile and trial, and its warmup is shorter than one block, so every run
starts from an empty cache. Tokenizing needs transformers and the tokenizer files only.
"""

import argparse
import array
import gzip
import hashlib
import heapq
import itertools
import json
import random
import statistics
import sys
from collections import Counter, OrderedDict
from pathlib import Path

BLOCK = 1088
GROUPS = 4  # attention, then three GDN groups of ten layers
MAX_ROWS = 2048
UNKNOWN = -2  # lookahead of an aligned prompt end with no later turn to infer it from
EXPECTED_TRACE = "09967d9506a0f8c86cac31d2fd11c5a05f6152759ae3dda4e82f2c7c7e4e83db"


def prompt_ids(tokenizer, body):
    """Render a Pi request exactly as tools/pi_coding/qwen_server.py does."""
    messages = []
    for original in body["messages"]:
        message = dict(original)
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                fn = dict(call["function"])
                if isinstance(fn["arguments"], str):
                    fn["arguments"] = json.loads(fn["arguments"])
                calls.append({**call, "function": fn})
            message["tool_calls"] = calls
        messages.append(message)
    return tokenizer.apply_chat_template(
        messages,
        tools=body.get("tools"),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        enable_thinking=False,
    )


def token_hash(ids):
    packed = array.array("I", ids)
    if sys.byteorder != "little":
        packed.byteswap()
    return hashlib.sha256(packed.tobytes()).hexdigest()


def load_trace(model, trace):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompts = {}
    for path in sorted(trace.glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            session = json.load(f)
        for index, payload in enumerate(session["payloads"]):
            prompts[f"{session['id']}/{index + 1}"] = prompt_ids(tokenizer, payload)
    digests = sorted((key, token_hash(ids)) for key, ids in prompts.items())
    return prompts, hashlib.sha256(json.dumps(digests).encode()).hexdigest()


def block_keys(ids):
    """Chained digests of each full block: equal keys mean equal prompt prefixes."""
    keys, digest = [], b""
    for end in range(BLOCK, len(ids) + 1, BLOCK):
        digest = hashlib.sha256(digest + array.array("I", ids[end - BLOCK : end]).tobytes()).digest()
        keys.append(digest)
    return keys


class Request:
    def __init__(self, row, ids, following):
        self.turn, self.ids, self.keys = row["turn"], ids, block_keys(ids)
        # An aligned prompt end is saved under the first sampled token. Greedy decoding of the
        # recorded turn is assumed to start like the session's next prompt continues.
        self.sampled = UNKNOWN
        if following and len(following) > len(ids) and following[: len(ids)] == ids:
            self.sampled = following[len(ids)]
        self.dispatch = row["dispatch_ms"]
        self.ttft = row["events"][0][0]
        self.decode = row["duration_ms"] - self.ttft
        self.output = row["output_tokens"]
        self.recorded = row["cached_tokens"] // BLOCK
        self.previous, self.gap = None, self.dispatch
        # Prefill saves every boundary below the prompt end, and the end itself when aligned.
        self.last_boundary = len(ids) // BLOCK - 1
        self.limit = min(len(self.keys), (len(ids) - 1) // BLOCK)

    @property
    def end(self):
        return self.dispatch + self.ttft + self.decode


def load_run(path, prompts):
    """Requests of one replay, each linked to the request that released it on its client thread."""
    with gzip.open(path, "rt") as f:
        rows = [row for row in json.load(f)["requests"] if "error" not in row]
    requests = []
    for row in rows:
        ids = prompts[row["turn"]]
        if token_hash(ids) != row["input_sha256"]:
            raise ValueError(f"{path}: prompt of {row['turn']} differs from the trace")
        session, turn = row["turn"].rsplit("/", 1)
        requests.append(Request(row, ids, prompts.get(f"{session}/{int(turn) + 1}")))
    requests.sort(key=lambda r: r.dispatch)
    by_turn = {r.turn: r for r in requests}
    released = set()
    for r in requests:
        session, turn = r.turn.rsplit("/", 1)
        previous = by_turn.get(f"{session}/{int(turn) - 1}")
        if previous is None and r.dispatch > 1.0:
            # A client thread takes the next session when its previous session ends.
            done = [p for p in requests if p.end <= r.dispatch + 1.0 and p not in released
                    and f"{p.turn.rsplit('/', 1)[0]}/{int(p.turn.rsplit('/', 1)[1]) + 1}"
                    not in by_turn]
            previous = max(done, key=lambda p: p.end, default=None)
        if previous is not None:
            released.add(previous)
            r.previous, r.gap = previous, r.dispatch - previous.end
    return requests


class Entry:
    __slots__ = ("key", "group", "guard", "block")

    def __init__(self, key, group, guard, block):
        self.key, self.group, self.guard, self.block = key, group, guard, block


class Cache:
    """The pool, free queue and cache groups of src/scheduler.cpp."""

    def __init__(self, blocks, cap, mtp, deepest_only=False):
        # Free blocks in allocation order: unhashed blocks at the front, hashed ones at the back.
        self.queue = OrderedDict.fromkeys(range(blocks))
        self.refs = [0] * blocks
        self.entry = [None] * blocks
        self.lru = [OrderedDict() for _ in range(GROUPS)]  # oldest first
        self.index = [{} for _ in range(GROUPS)]  # (key, guard) -> Entry
        self.cap, self.mtp, self.deepest_only = cap, mtp, deepest_only
        self.evictions = Counter()
        self.removed = {}  # (group, key, guard) -> cause of its latest eviction
        self.saved = set()  # (group, key, guard) ever stored
        self.skipped = 0  # GDN saves without a free block
        self.starved = 0  # rows that found no free block

    def retain(self, block):
        if self.refs[block] == 0:
            del self.queue[block]
        self.refs[block] += 1

    def release(self, block):
        self.refs[block] -= 1
        if self.refs[block] == 0:
            self.queue[block] = None
            if self.entry[block] is None:
                self.queue.move_to_end(block, last=False)

    def evict(self, block, cause):
        e = self.entry[block]
        self.entry[block] = None
        del self.lru[e.group][e]
        del self.index[e.group][(e.key, e.guard)]
        self.evictions[(e.group, cause)] += 1
        self.removed[(e.group, e.key, e.guard)] = cause

    def allocate(self):
        block = next(iter(self.queue))
        self.retain(block)
        if self.entry[block] is not None:
            self.evict(block, "pool")
        return block

    def find(self, group, key, guard=-1):
        return self.index[group].get((key, guard))

    def guard(self, request, position):
        return request.ids[position] if self.mtp else -1

    def lookup(self, request, limit):
        """start_slot's choice: consecutive attention hits, then the deepest full GDN hit."""
        attention = []
        for i in range(limit):
            hit = self.find(0, request.keys[i], self.guard(request, (i + 1) * BLOCK))
            if hit is None:
                break
            attention.append(hit)
        for depth in range(len(attention), 0, -1):
            states = [self.find(g, request.keys[depth - 1]) for g in range(1, GROUPS)]
            if None not in states:
                return depth, attention[:depth], states
        return 0, [], []

    def admit(self, request, limit):
        depth, attention, states = self.lookup(request, limit)
        for e in attention:
            self.retain(e.block)
            request.blocks.append(e.block)
            self.lru[0].move_to_end(e)
        for e in states:
            self.retain(e.block)
            self.release(e.block)
            self.lru[e.group].move_to_end(e)
        return depth

    def insert(self, key, group, guard):
        """Store an entry as most recently used, in a free block."""
        if group and self.cap is not None and len(self.lru[group]) == self.cap:
            oldest = next(iter(self.lru[group])).block
            self.retain(oldest)
            self.evict(oldest, "cap")
            self.release(oldest)
        if not self.queue:
            return
        block = self.allocate()
        e = Entry(key, group, guard, block)
        self.lru[group][e] = None
        self.index[group][(key, guard)] = e
        self.entry[block] = e
        self.saved.add((group, key, guard))
        self.release(block)

    def correct(self, request, depth, available):
        """Make the model agree with a recorded reuse of `depth` blocks before admitting."""
        if depth < available:
            # No deeper boundary was complete in the recorded run: drop the deeper GDN states.
            for i in range(depth, available):
                for g in range(1, GROUPS):
                    e = self.find(g, request.keys[i])
                    if e is not None:
                        self.retain(e.block)
                        self.evict(e.block, "corrected")
                        self.release(e.block)
        elif depth > available:
            # The recorded run found these entries: restore the missing ones.
            for i in range(depth):
                guard = self.guard(request, (i + 1) * BLOCK)
                if self.find(0, request.keys[i], guard) is None:
                    self.insert(request.keys[i], 0, guard)
            for g in range(1, GROUPS):
                if self.find(g, request.keys[depth - 1]) is None:
                    self.insert(request.keys[depth - 1], g, -1)

    def reachable(self, request):
        """The deepest boundary whose attention and GDN states had all been saved."""
        best = 0
        for i in range(request.limit):
            if (0, request.keys[i], self.guard(request, (i + 1) * BLOCK)) not in self.saved:
                break
            if all((g, request.keys[i], -1) in self.saved for g in range(1, GROUPS)):
                best = i + 1
        return best

    def cause(self, request, reachable):
        """Why the deepest previously saved boundary was not reused."""
        keys = request.keys
        for i in range(reachable):
            guard = self.guard(request, (i + 1) * BLOCK)
            if self.find(0, keys[i], guard) is None:
                return "attention_" + self.removed.get((0, keys[i], guard), "unsaved")
        missing = {self.removed.get((g, keys[reachable - 1], -1), "unsaved")
                   for g in range(1, GROUPS) if self.find(g, keys[reachable - 1]) is None}
        return "gdn_" + (missing.pop() if len(missing) == 1 else "mixed")

    def save(self, request, boundary, lookahead):
        """save_prefix for the boundary that ends block `boundary`."""
        key = request.keys[boundary]
        guard = lookahead if self.mtp else -1
        saved = [None] * GROUPS
        for g in range(GROUPS):
            saved[g] = self.find(g, key, guard if g == 0 else -1)
            if saved[g] is not None:
                self.retain(saved[g].block)
                self.lru[g].move_to_end(saved[g])
        for g in range(GROUPS):
            if saved[g] is not None:
                continue
            if g == 0:
                block = request.blocks[boundary]
                self.retain(block)
            else:
                if self.deepest_only and boundary != request.last_boundary:
                    continue
                if self.cap is not None and len(self.lru[g]) == self.cap:
                    # Return the expired entry to the unhashed front before allocating.
                    oldest = next(iter(self.lru[g])).block
                    self.retain(oldest)
                    self.evict(oldest, "cap")
                    self.release(oldest)
                if not self.queue:
                    self.skipped += 1
                    continue
                block = self.allocate()
            e = Entry(key, g, guard if g == 0 else -1, block)
            self.lru[g][e] = None
            self.index[g][(key, e.guard)] = e
            self.entry[block] = e
            self.saved.add((g, key, e.guard))
            saved[g] = e
        for e in saved:
            if e is not None:
                self.release(e.block)

    def map(self, request, end):
        """map_rows: blocks for every position below `end`."""
        need = -(-end // BLOCK)
        while len(request.blocks) < need:
            if not self.queue:
                self.starved += 1
                return
            request.blocks.append(self.allocate())

    def free(self, request):
        """free_slot: unhashed blocks to the front, hashed blocks deepest first to the back."""
        for block in request.blocks:
            if self.entry[block] is None:
                self.release(block)
        for block in reversed(request.blocks):
            if self.entry[block] is not None:
                self.release(block)
        request.blocks = []


class Timing:
    """Step and API times in ms. A step costs base + per prompt row + per decode row."""

    def __init__(self, base, prefill_us, decode_us, api, api_us, out, cold, jitter=0.0, seed=0):
        self.base, self.prefill_us, self.decode_us = base, prefill_us, decode_us
        self.api, self.api_us, self.out, self.cold = api, api_us, out, cold
        self.jitter = jitter
        self.rng = random.Random(seed)

    def step(self, prefill_rows, decode_rows):
        ms = self.base + (self.prefill_us * prefill_rows + self.decode_us * decode_rows) / 1000
        return ms * (1 + self.rng.uniform(-self.jitter, self.jitter)) if self.jitter else ms

    def admission(self, request):
        """Send to admission: rendering, tokenizing and the worker's stdin reads."""
        ms = self.api + self.api_us * len(request.ids) / 1000
        return ms * (1 + self.rng.uniform(-1, 1)) if self.jitter else ms


def simulate(requests, cache, timing, mtp_depth=0, forced=False):
    """Run the worker loop over closed-loop clients. Returns per-turn results."""
    successors = {}
    arrivals, sequence = [], itertools.count()
    for r in requests:
        r.blocks, r.position, r.first, r.finish = [], 0, None, None
        if r.previous is not None:
            successors.setdefault(r.previous, []).append(r)
    starters = sorted((r for r in requests if r.previous is None), key=lambda r: (r.gap, r.ttft))
    for i, r in enumerate(starters):
        delay = timing.admission(r)
        if i and r.gap < 1.0:
            delay = max(delay, timing.cold)
        r.sent_at = r.gap
        heapq.heappush(arrivals, (r.gap + delay, next(sequence), r))
    admitted_keys = set()  # (key, guard) of every admitted prompt boundary: the order oracle
    active, results, now = [], {}, 0.0
    while arrivals or active:
        if not active:
            now = max(now, arrivals[0][0])
        while arrivals and arrivals[0][0] <= now:
            ready, _, r = heapq.heappop(arrivals)
            ordered = 0
            for i in range(r.limit):
                if (r.keys[i], cache.guard(r, (i + 1) * BLOCK)) not in admitted_keys:
                    break
                ordered = i + 1
            reachable = cache.reachable(r)
            available = cache.lookup(r, r.limit)[0]
            if forced:
                cache.correct(r, r.recorded, available)
            depth = cache.admit(r, r.recorded if forced else r.limit)
            r.position, r.sent = depth * BLOCK, r.sent_at
            for i, key in enumerate(r.keys):
                end = (i + 1) * BLOCK
                aligned = r.sampled if cache.mtp else -1
                admitted_keys.add((key, cache.guard(r, end) if end < len(r.ids) else aligned))
            results[r.turn] = {
                "cached": depth, "available": available, "reachable": reachable,
                "ordered": ordered, "recorded": r.recorded,
                "cause": cache.cause(r, reachable) if available < reachable else None,
            }
            active.append(r)
        decoding = [r for r in active if r.first is not None]
        decode_rows = len(decoding) * (1 + mtp_depth)
        budget, prefill_rows, checkpoints, completed = MAX_ROWS - decode_rows, 0, [], []
        for r in active:
            if r.first is not None or budget <= 0:
                continue
            length = len(r.ids)
            n = min(budget, length - r.position)
            distance = BLOCK - r.position % BLOCK
            checkpoint = r.position + distance if distance < length - r.position else None
            if checkpoint is not None:
                n = min(n, distance)
            cache.map(r, r.position + n)
            r.position += n
            budget -= n
            prefill_rows += n
            if r.position == checkpoint:
                checkpoints.append(r)
            if r.position == length:
                completed.append(r)
        if prefill_rows:
            now += timing.step(prefill_rows, decode_rows)
            for r in checkpoints:
                cache.save(r, r.position // BLOCK - 1, r.ids[r.position])
            for r in completed:
                if r.position % BLOCK == 0:
                    cache.save(r, r.position // BLOCK - 1, r.sampled)
                r.first, r.finish = now, now + r.decode
                # Decode writes the KV of every output but the last; drafts run ahead of it.
                cache.map(r, len(r.ids) + max(r.output - 1, 0) + mtp_depth)
                results[r.turn]["ttft"] = now + timing.out - r.sent
        else:
            # Decode-only steps change no cache state: move on to the next event.
            now = min([r.finish for r in decoding] + [a[0] for a in arrivals[:1]])
        for r in [r for r in active if r.finish is not None and r.finish <= now]:
            cache.free(r)
            active.remove(r)
            for s in successors.get(r, []):
                s.sent_at = r.finish + timing.out + s.gap
                heapq.heappush(arrivals, (s.sent_at + timing.admission(s), next(sequence), s))
    return results


def run(requests, blocks, cap, mtp_depth, timing, deepest_only=False, forced=False):
    cache = Cache(blocks, cap, mtp_depth > 0, deepest_only)
    results = simulate(requests, cache, timing, mtp_depth, forced)
    key = "available" if forced else "cached"
    lost = Counter()
    for r in results.values():
        if r["cause"]:
            lost[r["cause"]] += (r["reachable"] - r["available"]) * BLOCK
    errors = [r["ttft"] - req.ttft for req in requests for r in [results[req.turn]]]
    return {
        "cached_tokens": sum(r["cached"] for r in results.values()) * BLOCK,
        "reachable_tokens": sum(r["reachable"] for r in results.values()) * BLOCK,
        "ordered_tokens": sum(r["ordered"] for r in results.values()) * BLOCK,
        "recorded_tokens": sum(r["recorded"] for r in results.values()) * BLOCK,
        "exact_turns": sum(r[key] == r["recorded"] for r in results.values()),
        "turns": len(results),
        "lost_tokens_by_cause": dict(lost),
        "evictions": {f"{'attention' if g == 0 else f'gdn_{g - 1}'}/{c}": n
                      for (g, c), n in sorted(cache.evictions.items())},
        "skipped_saves": cache.skipped,
        "starved_maps": cache.starved,
        "ttft_error_ms": {"median": statistics.median(errors),
                          "median_abs": statistics.median(abs(e) for e in errors)},
        "mismatches": {t: [r["recorded"], r[key]] for t, r in results.items()
                       if r[key] != r["recorded"]},
    }


def recorded_evictions(prom):
    counts = {}
    if prom.is_file():
        for line in prom.read_text().splitlines():
            if line.startswith("qwen_worker_prefix_cache_group_evictions_total{"):
                labels, value = line.rsplit(" ", 1)
                counts[labels.split('group="', 1)[1].split('"', 1)[0]] = int(float(value))
    return counts


def integers(text):
    return [int(x) for x in text.split(",")]


def floats(text):
    return [float(x) for x in text.split(",")]


def main():
    cli = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--model", type=Path, required=True, help="directory with tokenizer files")
    cli.add_argument("--trace", type=Path, required=True, help="extracted Pi input sessions")
    cli.add_argument("--raw", type=Path, required=True, help="extracted Pi run archive")
    cli.add_argument("--profile", default="sessions4", choices=("serial", "sessions4"))
    cli.add_argument("--pool-blocks", type=int, default=296, help="recorded qwen.c pool size")
    cli.add_argument("--cap", type=int, default=16, help="recorded --prefix-cache")
    cli.add_argument("--base-ms", type=floats, default=[10, 20, 30, 40, 50, 60, 70, 80, 100, 120],
                     help="step base times to fit")
    cli.add_argument("--prefill-us", type=floats, default=[10, 20, 30, 40, 50, 60, 70, 80, 90],
                     help="per prompt row step times to fit")
    cli.add_argument("--api-ms", type=floats, default=[20, 35, 50, 65, 80, 95],
                     help="send to admission times to fit")
    cli.add_argument("--api-us", type=floats, default=[0, 3, 6, 9],
                     help="send to admission times per prompt token to fit")
    cli.add_argument("--decode-us", type=float, default=600.0, help="per decode row")
    cli.add_argument("--out-ms", type=float, default=10.0, help="first token to client")
    cli.add_argument("--cold-ms", type=float, default=400.0,
                     help="admission of the later first turns sent at the start")
    cli.add_argument("--caps", type=integers, default=[8, 12, 16, 20, 24, 32, 48, 64, 0],
                     help="GDN entries per group to sweep (0: no cap)")
    cli.add_argument("--pools", type=integers, default=[296, 387])
    cli.add_argument("--seeds", type=int, default=20, help="jittered timelines per sweep point")
    cli.add_argument("--jitter", type=float, default=0.15, help="relative step and API jitter")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()

    prompts, digest = load_trace(args.model, args.trace)
    if digest != EXPECTED_TRACE:
        raise ValueError(f"tokenized trace {digest} differs from the recorded Pi trace")
    runs = {}
    for cell in ("qwen-0", "qwen-3", "vllm-0", "vllm-3"):
        for path in sorted((args.raw / "results" / cell).glob(f"{args.profile}-r*.json.gz")):
            runs[f"{cell}/{path.name.removesuffix('.json.gz')}"] = (path, load_run(path, prompts))
    if not runs:
        raise ValueError(f"no {args.profile} runs under {args.raw}/results")
    report = {"trace_sha256": digest, "profile": args.profile, "block_tokens": BLOCK,
              "pool_blocks": args.pool_blocks, "cap": args.cap, "timing": {}, "validation": {},
              "vllm_vs_order_oracle": {}, "sweep": []}

    # Fit the step model per MTP depth on forced replays, which follow the recorded prefill.
    for k in (0, 3):
        names = [n for n in runs if n.startswith(f"qwen-{k}/")]
        best = None
        for base, prefill, api, api_us in itertools.product(args.base_ms, args.prefill_us,
                                                            args.api_ms, args.api_us):
            timing = Timing(base, prefill, args.decode_us, api, api_us, args.out_ms, args.cold_ms)
            errors = []
            for name in names:
                requests = runs[name][1]
                res = simulate(requests, Cache(args.pool_blocks, args.cap, k > 0), timing, k, True)
                errors += [abs(res[r.turn]["ttft"] - r.ttft) for r in requests]
            score = statistics.median(errors)
            if best is None or score < best[0]:
                best = (score, base, prefill, api, api_us)
        report["timing"][f"k{k}"] = dict(zip(("median_abs_ttft_error_ms", "base_ms", "prefill_us",
                                              "api_ms", "api_us"), best))
    timings = {k: Timing(t["base_ms"], t["prefill_us"], args.decode_us, t["api_ms"], t["api_us"],
                         args.out_ms, args.cold_ms)
               for k, t in ((int(k[1:]), t) for k, t in report["timing"].items())}

    for name, (path, requests) in runs.items():
        if not name.startswith("qwen"):
            continue
        k = int(name.split("/")[0][-1])
        prom = path.with_name(path.name.replace(".json.gz", ".after.prom"))
        report["validation"][name] = {
            "forced": run(requests, args.pool_blocks, args.cap, k, timings[k], forced=True),
            "free": run(requests, args.pool_blocks, args.cap, k, timings[k]),
            "recorded_gdn_evictions": recorded_evictions(prom),
        }
    for name, (path, requests) in runs.items():
        if name.startswith("vllm"):
            # vLLM has no group cap: compare its reuse with the order oracle of its own timeline.
            res = simulate(requests, Cache(4096, None, False), timings[0], 0, True)
            per_turn = Counter(r["recorded"] - r["ordered"] for r in res.values())
            report["vllm_vs_order_oracle"][name] = {
                "recorded_tokens": sum(r["recorded"] for r in res.values()) * BLOCK,
                "ordered_oracle_tokens": sum(r["ordered"] for r in res.values()) * BLOCK,
                "recorded_minus_ordered_blocks": dict(sorted(per_turn.items())),
            }
    for blocks, policy, cap in itertools.product(args.pools, ("lru", "deepest"), args.caps):
        cached, lost, evictions = [], Counter(), Counter()
        for name, (path, requests) in runs.items():
            if not name.startswith("qwen"):
                continue
            k = int(name.split("/")[0][-1])
            t = timings[k]
            for seed in range(args.seeds):
                timing = Timing(t.base, t.prefill_us, t.decode_us, t.api, t.api_us, t.out, t.cold,
                                args.jitter, seed)
                s = run(requests, blocks, cap or None, k, timing, policy == "deepest")
                cached.append(s["cached_tokens"])
                lost.update(s["lost_tokens_by_cause"])
                evictions.update(s["evictions"])
        n = len(cached)
        report["sweep"].append({
            "pool_blocks": blocks, "policy": policy, "cap": cap or None, "samples": n,
            "cached_tokens": {"mean": statistics.mean(cached), "min": min(cached),
                              "p10": sorted(cached)[n // 10], "max": max(cached)},
            "lost_tokens_by_cause": {c: v / n for c, v in lost.items()},
            "evictions": {c: v / n for c, v in evictions.items()},
        })
    args.output.write_text(json.dumps(report, indent=1) + "\n")

    print(f"trace {digest[:12]}; {args.profile}; cap {args.cap}; pool {args.pool_blocks} blocks")
    for k, t in report["timing"].items():
        print(f"timing {k}: {t}")
    for name, v in report["validation"].items():
        f, g = v["forced"], v["free"]
        print(f"{name}: forced exact {f['exact_turns']}/{f['turns']} ttft err {f['ttft_error_ms']}"
              f" | free exact {g['exact_turns']}/{g['turns']}, {g['cached_tokens']} vs recorded "
              f"{g['recorded_tokens']}, gdn_0 evictions {g['evictions'].get('gdn_0/cap', 0)} vs "
              f"recorded {v['recorded_gdn_evictions'].get('gdn_0')}")
    for name, v in report["vllm_vs_order_oracle"].items():
        print(f"{name}: recorded {v['recorded_tokens']}, order oracle "
              f"{v['ordered_oracle_tokens']}, per-turn blocks {v['recorded_minus_ordered_blocks']}")
    print("pool  policy   cap    mean cached     p10     min     max  lost by cause")
    for s in report["sweep"]:
        c = s["cached_tokens"]
        lost = {k: round(v) for k, v in sorted(s["lost_tokens_by_cause"].items())}
        print(f"{s['pool_blocks']:4}  {s['policy']:7} {s['cap'] or 'inf':>4}  {c['mean']:13.0f}  "
              f"{c['p10']:6}  {c['min']:6}  {c['max']:6}  {lost}")


if __name__ == "__main__":
    main()
