"""Rate selection for R3. Use generated tokens to avoid phase aliasing of batch completions."""

import itertools
import statistics as st


def steady(d):
    assert d["phase"] == "A"
    s = d["summary"]
    samples = [x for x in d["samples"] if len(x) == 4 and 15 <= x[0] < 90]
    assert len(samples) >= 65 and samples[-1][0] - samples[0][0] >= 70, (d["run"], len(samples))
    assert all(x[3] <= y[3] for x, y in itertools.pairwise(samples))
    first, last = samples[0], samples[-1]
    seconds = last[0] - first[0]
    n = last[3] - first[3]
    assert n > 0
    return {
        "start": first[0],
        "stop": last[0],
        "seconds": seconds,
        "tokens": n,
        "tokens_s": n / seconds,
        "equivalent_rps": n / seconds / 256,
        "completed_rps": s["window_rps"],
        "running_avg": st.mean(x[1] for x in samples),
        "waiting_avg": st.mean(x[2] for x in samples),
        "runs_at_target": sum(x[1] == d["param"] for x in samples) / len(samples),
        "peak": max(x[1] for x in samples),
    }


def curve(data):
    by_c = {}
    for d in data:
        v = steady(d)
        v.update(trial=d["trial"], peak_all=d["summary"]["running_max"])
        by_c.setdefault(d["param"], []).append(v)
    cells = []
    for C in sorted(by_c):
        vals = by_c[C]
        assert {v["trial"] for v in vals} == {1, 2, 3} and len(vals) == 3
        rates = [v["equivalent_rps"] for v in vals]
        cells.append(
            {
                "C": C,
                "median": st.median(rates),
                "sd": st.stdev(rates),
                "completed_rps": st.median(v["completed_rps"] for v in vals),
                "peak_running": max(v["peak_all"] for v in vals),
                "hits": sum(v["peak_all"] == C for v in vals),
                "avg_running": st.median(v["running_avg"] for v in vals),
                "avg_waiting": st.median(v["waiting_avg"] for v in vals),
            }
        )
    top = max(cells, key=lambda x: x["median"])
    return {
        "curve": cells,
        "peak_c": top["C"],
        "peak": top["median"],
        "peak_sd": top["sd"],
        "first_95_c": next(x["C"] for x in cells if x["median"] >= 0.95 * top["median"]),
        "change_last": cells[-1]["median"] / cells[-2]["median"] - 1,
    }


def reference(data):
    curves = {engine: curve(items) for engine, items in data.items()}
    assert set(curves) == {"qwen", "vllm"}
    return {"engines": curves, "ref": min(x["peak"] for x in curves.values())}
