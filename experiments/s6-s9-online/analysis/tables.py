"""Render detailed tables and one CSV row per trial from the audited summary."""

import argparse
import collections
import csv
import json
import math
import statistics as st
from pathlib import Path


def median(rows, fn):
    values = [v for r in rows if (v := fn(r)) is not None]
    return st.median(values) if values else None


def get(r, key):
    for x in key.split("."):
        if r is None:
            return None
        r = r[int(x)] if isinstance(r, list) else r.get(x)
    return r


def med(a, key):
    return median(a, lambda r: get(r, key))


def fmt(x, n=2):
    return f"{x:,.{n}f}" if x is not None else "–"


def group(rows, phase, engine, k, only=True):
    data = [
        r
        for r in rows
        if r["engine"] == engine
        and r["phase"] == phase
        and r["k"] == k
        and (r["is_baseline"] or not only)
    ]
    result = collections.defaultdict(list)
    for r in data:
        i = r["param"] if phase == "A" else round(r["ratio"] * 100)
        result[(i, r["budget"], r["prefill_min"])].append(r)
    return sorted(result.items())


def row(a):
    return "| " + " | ".join(map(str, a)) + " |"


def head(cols):
    return row(cols) + "\n" + row(["---"] + ["---:"] * (len(cols) - 1))


def counts(a):
    return f"{sum(r['completed'] for r in a):,}/{sum(r['submitted'] for r in a):,}"


engines = [("qwen", "qwen.c"), ("vllm", "vLLM")]


def tab_a(rows):
    md = [
        "## 폐루프 전체 조건",
        "",
        "부하 생성기가 C개 요청을 유지하고 완료된 자리에 새 요청을 보냈다. 정상 구간 처리량은 15~90초 구간 안의 첫 번째와 마지막 서버 표본 사이 출력 토큰 수를 해당 시간으로 나눈 값이다. 전체 처리량에는 시작 직후와 잔여 요청이 끝날 때까지의 시간이 포함된다. 사용자별 속도는 요청별 1,000 / TPOT(ms)의 중앙값이다. TTFT와 TPOT의 단위는 ms다.",
        "",
    ]
    for k in (0, 3):
        for e, title in engines:
            md += ["### " + title + " K=" + str(k), ""]
            md.append(
                head(
                    [
                        "C",
                        "실행 평균 / 최대",
                        "완료/발송",
                        "구간 tok/s",
                        "환산 건/s",
                        "전체 tok/s",
                        "사용자 tok/s",
                        "TTFT p50 / p95",
                        "TPOT p50 / p95",
                        "SLO %",
                        "통과 건/s",
                    ]
                )
            )
            for (c, b, p), a in group(rows, "A", e, k):

                def m(x, n=2, a=a):
                    return fmt(med(a, x), n)

                peak = max(r["running_max"] for r in a)
                label = str(c) + ("†" if peak < c else "")
                md.append(
                    row(
                        [
                            label,
                            m("steady.running_avg", 1) + " / " + str(peak),
                            counts(a),
                            m("steady.tokens_s", 1),
                            m("steady.equivalent_rps", 3),
                            m("throughput", 1),
                            m("request_decode_tps.p50", 1),
                            m("ttft_ms.p50", 1) + " / " + m("ttft_ms.p95", 1),
                            m("tpot_ms.p50") + " / " + m("tpot_ms.p95"),
                            fmt(100 * med(a, "attainment"), 2),
                            m("goodput", 3),
                        ]
                    )
                )
            md.append("")
    md += [
        "## 폐루프 스케줄링 지표",
        "",
        "대기 수는 15~90초의 1초 표본 평균이다. 큐 시간은 요청이 스케줄러에 들어간 뒤 입장할 때까지 서버가 기록한 평균이다. qwen.c의 큐 시간에는 슬롯을 받은 뒤의 prefill 보류가 포함되지 않는다. 서버 ITL과 큐 p95 범위는 누적 히스토그램의 구간 및 합계로 구한 보수적 경계다. 서버 ITL과 클라이언트의 비어 있지 않은 SSE 청크 간격에는 MTP의 묶음 전송 방식이 서로 다르게 반영된다.",
        "",
    ]
    for k in (0, 3):
        for e, title in engines:
            md += ["### " + title + " K=" + str(k) + "의 대기와 스텝", ""]
            cols = [
                "C",
                "대기 수",
                "큐 평균 ms",
                "큐 p95 범위 ms",
                "서버 ITL p99/p50 범위",
                "SSE p99 ms",
                "선점 합계",
            ]
            if e == "qwen":
                cols += ["디코드 B", "혼합 스텝 %", "디코드 / 혼합 평균 ms"]
            else:
                cols += ["반복당 토큰¹", "prefill 평균 ms", "decode 평균 ms"]
            if k == 3:
                cols += ["초안 채택 %"]
            md.append(head(cols))
            for (c, b, p), a in group(rows, "A", e, k):

                def m(x, n=2, a=a):
                    return fmt(med(a, x), n)

                hi = fmt(
                    st.median(get(r, "server.itl_p99_over_p50_range.1") or math.inf for r in a)
                )
                bounds = (
                    m("server.itl_p99_over_p50_range.0", 2) + "~" + (hi if hi != "inf" else "∞")
                )
                data = [
                    str(c) + ("†" if max(r["running_max"] for r in a) < c else ""),
                    m("steady.waiting_avg"),
                    m("server.queue.mean_ms", 3),
                    m("server.queue.p95_range_ms.0") + "~" + m("server.queue.p95_range_ms.1"),
                    bounds,
                    m("gap_ms.p99"),
                    int(sum(r["server"]["preemptions"] for r in a)),
                ]
                if e == "qwen":
                    data += [
                        m("server.decode_batch"),
                        fmt(100 * med(a, "server.mixed_fraction")),
                        m("server.mean_step_ms.decode") + " / " + m("server.mean_step_ms.mixed"),
                    ]
                else:
                    data += [
                        fmt(
                            median(
                                a,
                                lambda r: (
                                    r["server"]["iteration_tokens"] / r["server"]["iterations"]
                                ),
                            )
                        ),
                        m("server.prefill.mean_ms"),
                        m("server.decode.mean_ms"),
                    ]
                if k == 3:
                    data += [fmt(100 * med(a, "server.acceptance"))]
                md.append(row(data))
            md.append("")
    md += [
        "¹ vLLM의 iteration_tokens_total은 프롬프트와 생성 토큰을 포함한다. qwen.c의 디코드 B는 decode_rows / (decode_steps + mixed_steps)로, 초안 검증 행을 제외한 평균이다. 두 지표의 단위가 달라 B의 엔진 간 직접 비교에는 사용하지 않았다. B와 혼합 스텝 비율은 워밍업을 제외한 측정 전체를 포함한다.",
        "",
    ]
    return md


def tab_c(rows):
    md = [
        "## 개루프 기본 설정",
        "",
        "각 조건에서 같은 발송 시각과 프롬프트 순서를 두 엔진에 적용했다. 목표 도착률 λ는 초당 요청 수이고 실제 발송률은 매회 발송 수를 20초로 나눈 값이다. 실행과 대기는 1초 표본에서 따로 관측한 최댓값이다. 미완료 수는 20초 시점에 남은 요청 수다. 처리량과 goodput의 분모에는 남은 요청을 끝낸 시간까지 포함했다.",
        "",
    ]
    for k in (0, 3):
        for e, title in engines:
            md += ["### " + title + " K=" + str(k) + "의 부하별 성능", ""]
            md.append(
                head(
                    [
                        "기준 %",
                        "목표 λ",
                        "실제 건/s",
                        "완료/발송",
                        "거절",
                        "실행 / 대기 최대",
                        "미완료",
                        "잔여 처리 s",
                        "전체 tok/s",
                        "사용자 tok/s",
                        "TTFT p95 ms",
                        "TPOT p95 ms",
                        "SLO %",
                        "통과 건/s",
                        "통과 건/s 범위",
                    ]
                )
            )
            for (i, b, p), a in group(rows, "C", e, k):

                def m(x, n=2, a=a):
                    return fmt(med(a, x), n)

                gps = [r["goodput"] for r in a]
                peaks = " / ".join(
                    str(max(v[f + "_max"] for v in a)) for f in ("running", "waiting")
                )
                md.append(
                    row(
                        [
                            i,
                            m("param", 3),
                            m("load.actual_input_rps"),
                            counts(a),
                            sum(r["rejected"] for r in a),
                            peaks,
                            m("load.pending_at_stop", 0),
                            m("load.drain_seconds"),
                            m("throughput", 1),
                            m("request_decode_tps.p50", 1),
                            m("ttft_ms.p95", 1),
                            m("tpot_ms.p95"),
                            fmt(100 * med(a, "attainment")),
                            m("goodput", 3),
                            fmt(min(gps), 3) + "~" + fmt(max(gps), 3),
                        ]
                    )
                )
            md.append("")
    md += [
        "## 개루프 스케줄링 설정별 비교",
        "",
        "기준 부하의 75%, 100%에서 기본값과 모든 추가 설정을 비교했다. 별표(★)는 위의 기본 실행을 다시 표시한 것이다. P는 qwen.c의 prefill 보류 임계 토큰 수다. P=0은 보류하지 않는다. 혼합 비율의 분모는 전체 스텝 수다. 실패 열은 TTFT만 초과한 요청, TPOT만 초과한 요청, 둘 모두 초과한 요청의 합계를 순서대로 표시한다. 거절은 별도다.",
        "",
    ]
    for k in (0, 3):
        for i in (75, 100):
            md += ["### K=" + str(k) + ", 기준 부하 " + str(i) + "%", ""]
            md.append(
                head(
                    [
                        "엔진",
                        "배치 한도",
                        "P",
                        "완료/발송",
                        "실패 TTFT / TPOT / 둘 다",
                        "TTFT p95 ms",
                        "TPOT p95 ms",
                        "SSE p99 ms",
                        "큐 평균 ms",
                        "디코드 B",
                        "혼합 %",
                        "혼합 ms",
                        "SLO %",
                        "통과 건/s",
                        "통과 건/s 1·2·3회",
                    ]
                )
            )
            for e, title in engines:
                for (pct, b, p), a in group(rows, "C", e, k, False):
                    if pct != i:
                        continue

                    def m(x, n=2, a=a):
                        return fmt(med(a, x), n)

                    fail = " / ".join(
                        str(sum(r[label] for r in a))
                        for label in ["ttft_only_fail", "tpot_only_fail", "both_fail"]
                    )
                    gp = " · ".join(
                        fmt(r["goodput"], 2) for r in sorted(a, key=lambda r: r["trial"])
                    )
                    md.append(
                        row(
                            [
                                title + (" ★" if a[0]["is_baseline"] else ""),
                                b,
                                p if e == "qwen" else "–",
                                counts(a),
                                fail,
                                m("ttft_ms.p95", 1),
                                m("tpot_ms.p95"),
                                m("gap_ms.p99"),
                                m("server.queue.mean_ms", 3),
                                m("server.decode_batch"),
                                fmt(100 * med(a, "server.mixed_fraction")) if e == "qwen" else "–",
                                m("server.mean_step_ms.mixed"),
                                fmt(100 * med(a, "attainment")),
                                m("goodput", 3),
                                gp,
                            ]
                        )
                    )
            md.append("")
    return md


def tab_paired(rows):
    md = [
        "## 같은 발송 기록에서 보류 정책을 바꾼 차이",
        "",
        "qwen.c에서 K별로 배치 한도 3개 × 도착률 2개 × 반복 3회를 묶었다. 각 반복에서 임계값 1,536을 썼을 때의 측정값에서 보류를 껐을 때의 값을 뺐다. 각 설정의 중앙값을 먼저 빼는 방법과 결과가 다를 수 있다. 동일한 발송 기록을 여러 배치 한도에 사용했으므로 독립된 18개 표본으로 간주하지 않는다.",
        "",
        head(["K", "지표", "차이 중앙값", "최소", "최대", "증가 / 동일 / 감소"]),
    ]
    metrics = [
        ("혼합 스텝 비중 %p", "server.mixed_fraction", 100, 2),
        ("prefill 포함 스텝당 입력 행", "server.avg_prefill_rows", 1, 1),
        ("혼합 스텝 평균 ms", "server.mean_step_ms.mixed", 1, 2),
        ("TTFT p95 ms", "ttft_ms.p95", 1, 2),
        ("TPOT p95 ms", "tpot_ms.p95", 1, 2),
        ("SSE p99 ms", "gap_ms.p99", 1, 2),
        ("SLO 통과율 %p", "attainment", 100, 2),
        ("통과 요청 수", "passes", 1, 1),
        ("통과 건/s", "goodput", 1, 3),
        ("전체 출력 tok/s", "throughput", 1, 2),
    ]
    for k in (0, 3):
        groups = dict(group(rows, "C", "qwen", k, False))
        pairs = []
        for pct in (75, 100):
            for b in (2048, 4096, 8192):
                old = groups.get((pct, b, 0), [])
                new = groups.get((pct, b, 1536), [])
                if len(old) != 3 or len(new) != 3:
                    continue
                for x, y in zip(old, new, strict=True):
                    assert x["trial"] == y["trial"] and x["trace_sha256"] == y["trace_sha256"]
                    pairs.append((x, y))
        if not pairs:
            continue
        if len(rows) == 276:
            assert len(pairs) == 18
        for title, field, mult, n in metrics:
            diff = [(get(y, field) - get(x, field)) * mult for x, y in pairs]
            sign = [sum(v > 0 for v in diff), diff.count(0), sum(v < 0 for v in diff)]
            md.append(
                row(
                    [
                        k,
                        title,
                        fmt(st.median(diff), n),
                        fmt(min(diff), n),
                        fmt(max(diff), n),
                        " / ".join(map(str, sign)),
                    ]
                )
            )
    return md + [""]


def tab_servers(servers):
    md = [
        "## 서버 시작별 실제 자원",
        "",
        "상한은 W-A의 768토큰에 대해 메모리에서 계산한 값에 116슬롯 제한을 적용했다. 실제 최댓값은 그 서버의 부하에서 관측한 수치다. 특히 개루프 실험에서는 메모리가 남아도 도착 건수가 적으면 상한까지 도달하지 않는다. vLLM의 AOT 열은 컴파일 결과를 직접 불러온 로그의 유무다.",
        "",
    ]
    md.append(
        head(
            [
                "시작 ID",
                "단계",
                "엔진",
                "K",
                "배치 한도",
                "P",
                "실험 수",
                "AOT 재사용",
                "풀 블록",
                "블록/요청",
                "상한",
                "실행 최대",
                "대기 최대",
            ]
        )
    )
    for run, o in sorted(servers.items(), key=lambda v: v[0].rsplit("-", 1)[1]):
        md.append(
            row(
                [
                    run.rsplit("-", 1)[1],
                    o["phase"],
                    dict(engines)[o["engine"]],
                    o["k"],
                    o["budget"],
                    o["prefill_min"] if o["engine"] == "qwen" else "–",
                    o["cells"],
                    ("예" if o.get("loaded_aot") else "관측 없음")
                    if o["engine"] == "vllm"
                    else "–",
                    o["blocks"],
                    o["pool_blocks_per_request"],
                    o["estimated_max_running"],
                    o["max_running"],
                    o["max_waiting"],
                ]
            )
        )
    return md + [""]


def export_csv(d, filename):
    fixed = [
        "phase",
        "engine",
        "k",
        "budget",
        "prefill_min",
        "is_baseline",
        "trial",
        "param",
        "ref",
        "ratio",
        "run",
        "start_unix",
        "submitted",
        "completed",
        "rejected",
        "elapsed",
        "offered_seconds",
        "server_generated",
        "throughput",
        "rps",
        "passes",
        "attainment",
        "goodput",
        "ttft_only_fail",
        "tpot_only_fail",
        "both_fail",
        "running_max",
        "waiting_max",
        "samples",
        "sampling_failures",
        "trace_sha256",
    ]
    metrics = [
        f"{name}.{q}"
        for name in [
            "ttft_ms",
            "tpot_ms",
            "gap_ms",
            "e2e_ms",
            "dispatch_lag_ms",
            "request_decode_tps",
            "request_e2e_tps",
        ]
        for q in ["p50", "p95", "p99"]
    ]
    for name, fields in [
        (
            "steady",
            "tokens seconds tokens_s equivalent_rps completed_rps running_avg waiting_avg runs_at_target",
        ),
        (
            "load",
            "actual_input_rps in_window_completed pending_at_stop drain_seconds late_running_mean late_waiting_mean remaining_equiv late_work_growth_rps first_5s_ttft_ms.p95 last_5s_ttft_ms.p95",
        ),
        (
            "server",
            "preemptions queue.mean_ms queue.p95_range_ms.0 queue.p95_range_ms.1 itl_p99_over_p50_range.0 itl_p99_over_p50_range.1 decode_batch avg_prefill_rows steps.decode steps.prefill steps.mixed mixed_fraction mean_step_ms.decode mean_step_ms.prefill mean_step_ms.mixed iterations iteration_tokens prefill.mean_ms decode.mean_ms mtp_proposed mtp_accepted acceptance recomputed_tokens graph_captures graph_evictions graph_capture_seconds",
        ),
        ("pool", "blocks pool_blocks_per_request estimated_max_running loaded_aot"),
    ]:
        metrics.extend(name + "." + x for x in fields.split())
    names = fixed + metrics
    with filename.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        for r in d["trials"]:
            rr = {**r, "pool": d["servers"][r["run"]]}
            w.writerow([get(rr, name) for name in names])


def main():
    args = argparse.ArgumentParser()
    args.add_argument("results", type=Path, nargs="?", default=Path("results.json"))
    args.add_argument("-d", "--outdir", type=Path, default=Path("."))
    a = args.parse_args()
    a.outdir.mkdir(exist_ok=True, parents=True)
    data = json.loads(a.results.read_text())
    rows = data["trials"]
    lines = [
        "# S6 상세 측정표",
        "",
        "[요약과 해석](report.md) · [반복별 CSV](results.csv) · [원자료 요약 JSON](results.json) · [서버별 용량 분석](vllm-capacity.md)",
        "",
        "각 지표는 실험 3회에서 따로 계산한 뒤 중앙값을 취했다. 발송·완료·거절·실패·선점 건수는 합계다. 최대는 3회 중 최댓값이다. †는 실행 중 요청 수가 목표 C에 끝내 도달하지 못한 조건이다. –는 지표가 없거나 적용되지 않는 경우다. SLO는 TTFT < 1,000 ms 및 TPOT < 30 ms를 모두 만족하는 요청의 비율이고 통과 건/s는 goodput이다.",
        "",
    ]
    lines += tab_a(rows) + tab_c(rows) + tab_paired(rows) + tab_servers(data["servers"])
    (a.outdir / "tables.md").write_text("\n".join(lines))
    export_csv(data, a.outdir / "results.csv")


if __name__ == "__main__":
    main()
