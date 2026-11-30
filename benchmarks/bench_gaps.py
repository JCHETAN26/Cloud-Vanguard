#!/usr/bin/env python3
"""Load at high concurrency, upstream failover timing, and warm restore at scale.

Three sections, each on a fresh single-node vanguard-proxy with mock LLMs
(mock_upstream.py). Linux only (epoll).

  load      `hey` on one cached prompt at several concurrency levels
            (default 32, 500, 1000): req/s and p50/p95/p99. Hits only: a Python
            mock LLM cannot absorb 500+ concurrent misses, so misses would measure
            the mock, not the gateway.
  failover  closed-loop all-miss traffic (every request reaches an upstream)
            while the primary LLM fails at t=FAULT_AT and comes back at
            t=RECOVER_AT. Three failure kinds, each on a fresh proxy:
              crash  primary process SIGKILLed (connection refused), later restarted
              error  primary answers 503
              hang   primary accepts but never answers (TTFB timeout)
            Per request: status, latency, upstream, X-Vanguard-Failover reason.
            Reports client-visible errors, the extra latency of requests that
            failed over one by one, how long until the breaker routed everything
            straight to the fallback, and how long until traffic returned to the
            primary.
  restore   fill N unique prompts, take a snapshot, SIGKILL the gateway, restart
            it on the same volume, then replay all N prompts. Reports time to
            ready (process spawn -> port accepting), the restore duration the
            gateway reports, hits, and upstream calls during the replay, against a
            cold restart (empty volume) as the baseline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loadgen import Conn, pct  # noqa: E402
from phase4_resilience import http_json, wait_port  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ADMIN = "admin-gaps"


def raise_nofile():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (ValueError, OSError):
        pass
    return resource.getrlimit(resource.RLIMIT_NOFILE)


def wait_port_fast(port, seconds=60):
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
            return True
        except OSError:
            time.sleep(0.002)
    return False


def mock(port, name, lo, hi, tokens=8, log=None):
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_upstream.py"), "--port", str(port), "--name", name,
                          "--min-latency-ms", str(lo), "--max-latency-ms", str(hi), "--token-interval-ms", "1",
                          "--tokens", str(tokens)], stdout=log or subprocess.DEVNULL, stderr=subprocess.STDOUT)
    assert wait_port(port), f"mock {name} did not start"
    return p


def mock_requests(port):
    return http_json(port, "GET", "/stats")[1]["requests"]


def proxy_env(port, admin, primary, fallback=None, **extra):
    env = dict(os.environ, LISTEN_PORT=str(port), ADMIN_PORT=str(admin), ADMIN_TOKEN=ADMIN,
               UPSTREAM_URL=f"http://127.0.0.1:{primary}", WORKERS="2", SEMANTIC_MODE="off",
               DEFAULT_RPM="0", DEFAULT_TPM="0")  # unlimited: this measures the data path, not the limiter
    if fallback:
        env["FALLBACK_UPSTREAM_URL"] = f"http://127.0.0.1:{fallback}"
    env.update({k: str(v) for k, v in extra.items()})
    return env


def port_free(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
        return False
    except OSError:
        return True


def start_proxy(binary, env, log):
    assert port_free(int(env["LISTEN_PORT"])), f"port {env['LISTEN_PORT']} already in use (stale proxy?)"
    p = subprocess.Popen([binary], env=env, stdout=log, stderr=subprocess.STDOUT)
    assert wait_port(int(env["LISTEN_PORT"])), "proxy did not start"
    return p


def stop(p, sig=signal.SIGKILL):
    if p and p.poll() is None:
        p.send_signal(sig)
        p.wait(timeout=30)


def body(text):
    return json.dumps({"model": "mock-llm-1", "messages": [{"role": "user", "content": text}]}).encode()


H = {"Content-Type": "application/json", "Authorization": "Bearer sk-gaps"}


async def run_ids(port, texts, concurrency):
    """Send each text once, `concurrency` keep-alive connections. Returns rows."""
    rows, it = [], iter(texts)

    async def worker():
        c = Conn("127.0.0.1", port)
        for t in it:
            try:
                r = await c.request("POST", "/v1/chat/completions", H, body(t))
                rows.append((r.status, r.x_cache, r.total_ms))
            except (ConnectionError, asyncio.IncompleteReadError, OSError, ValueError):
                c.close()
                rows.append((0, "", 0.0))
        c.close()

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return rows


# --------------------------------------------------------------------- load --
def run_hey(port, seconds, concurrency):
    hey = shutil.which("hey") or os.path.expanduser("~/go/bin/hey")
    out = subprocess.run([hey, "-z", f"{seconds}s", "-c", str(concurrency), "-m", "POST", "-T", "application/json",
                          "-H", "Authorization: Bearer sk-gaps", "-d", body("load question 0").decode(),
                          f"http://127.0.0.1:{port}/v1/chat/completions"], capture_output=True, text=True).stdout
    res = {"concurrency": concurrency, "seconds": seconds, "status_codes": {}, "errors": []}
    section = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("Requests/sec:"):
            res["rps"] = float(s.split()[-1])
        elif s.startswith("Status code distribution"):
            section = "codes"
        elif s.startswith("Error distribution"):
            section = "errors"
        elif section == "codes" and s.startswith("["):
            code, n = s.split("]")[0][1:], int(s.split()[1])
            res["status_codes"][code] = n
        elif section == "errors" and s.startswith("["):
            res["errors"].append(s)
        elif "% in " in s and "secs" in s:
            q, v = s.split("% in ")
            res[f"p{q.strip()}_ms"] = float(v.split()[0]) * 1000
        elif s.startswith("Slowest:"):
            res["max_ms"] = float(s.split()[1]) * 1000
    res["ok"] = res["status_codes"].get("200", 0)
    res["non_200"] = sum(n for c, n in res["status_codes"].items() if c != "200")
    return res


def section_load(args, root):
    base = args.base_port
    log = open(os.path.join(root, "load.log"), "a")
    up = mock(base + 90, "llm", 20, 40)
    px = start_proxy(args.binary, proxy_env(base, base + 1, base + 90, WORKERS=args.workers), log)
    try:
        asyncio.run(run_ids(base, ["load question 0"], 1))  # cache the hey prompt
        results = []
        for c in args.concurrency:
            r = run_hey(base, args.hey_seconds, c)
            results.append(r)
            print(f"  c={c:<5} {r.get('rps', 0):>9.0f} req/s  p50 {r.get('p50_ms', 0):.1f}  p95 {r.get('p95_ms', 0):.1f}"
                  f"  p99 {r.get('p99_ms', 0):.1f}  max {r.get('max_ms', 0):.1f} ms  200={r['ok']} non200={r['non_200']}"
                  f" errors={len(r['errors'])}")
        upstream = mock_requests(base + 90)
        return {"workers": args.workers, "upstream_calls": upstream, "runs": results}
    finally:
        stop(px)
        stop(up)


# ----------------------------------------------------------------- failover --
async def timed_load(port, t0, seconds, concurrency, tag):
    rows, counter, deadline = [], iter(range(10**9)), t0 + seconds

    async def worker():
        c = Conn("127.0.0.1", port)
        while time.perf_counter() < deadline:
            n = next(counter)
            sent = time.perf_counter() - t0
            try:
                r = await c.request("POST", "/v1/chat/completions", H, body(f"failover {tag} prompt {n}"))
                rows.append({"t": sent, "status": r.status, "ms": r.total_ms, "cache": r.x_cache,
                             "upstream": r.headers.get("x-vanguard-upstream", ""),
                             "reason": r.headers.get("x-vanguard-failover", "")})
            except (ConnectionError, asyncio.IncompleteReadError, OSError, ValueError):
                c.close()
                rows.append({"t": sent, "status": 0, "ms": 0.0, "cache": "", "upstream": "", "reason": "conn-error"})
        c.close()

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return rows


def lat(rows):
    v = sorted(r["ms"] for r in rows)
    return {"n": len(v), "p50": pct(v, .5), "p95": pct(v, .95), "p99": pct(v, .99), "max": v[-1] if v else 0.0}


def section_failover(args, root):
    base = args.base_port + 20
    out = {}
    for kind in args.kinds:
        log = open(os.path.join(root, f"failover-{kind}.log"), "a")
        primary_port, fallback_port = base + 90, base + 91
        prim = {"p": mock(primary_port, "primary", 20, 40, log=log)}
        fallback, px = None, None
        events = []
        try:
            fallback = mock(fallback_port, "fallback", 20, 40, log=log)
            px = start_proxy(args.binary, proxy_env(base, base + 1, primary_port, fallback_port, WORKERS=args.workers,
                                                    CACHE_MAX_MB=1024), log)
            async def scenario():
                t0 = time.perf_counter()

                async def chaos():
                    await asyncio.sleep(max(0, t0 + args.fault_at - time.perf_counter()))
                    if kind == "crash":
                        stop(prim["p"])
                    else:
                        http_json(primary_port, "POST", "/admin/fault",
                                  {"mode": "error", "status": 503} if kind == "error" else {"mode": "hang"})
                    events.append(("fault", time.perf_counter() - t0))
                    await asyncio.sleep(max(0, t0 + args.recover_at - time.perf_counter()))
                    if kind == "crash":
                        prim["p"] = await asyncio.to_thread(mock, primary_port, "primary", 20, 40, 8, log)
                    else:
                        http_json(primary_port, "POST", "/admin/fault", {"mode": "ok"})
                    events.append(("recover", time.perf_counter() - t0))

                res = await asyncio.gather(chaos(), timed_load(base, t0, args.duration, args.fo_concurrency, kind))
                return res[1]

            rows = asyncio.run(scenario())
        finally:
            stop(px)
            stop(prim["p"])
            stop(fallback)
        fault_t = dict(events)["fault"]
        recover_t = dict(events)["recover"]
        before = [r for r in rows if r["t"] < fault_t]
        during = [r for r in rows if fault_t <= r["t"] < recover_t]
        after = [r for r in rows if r["t"] >= recover_t]
        errors = [r for r in rows if r["status"] != 200]
        # Requests that tried the primary, failed, and were retried on the fallback.
        per_req = [r for r in during if r["reason"] and r["reason"] != "primary-circuit-open"]
        # Requests routed straight to the fallback because the breaker was open.
        direct = [r for r in during if r["reason"] == "primary-circuit-open"]
        last_per_req = max((r["t"] for r in per_req), default=fault_t)
        first_direct = min((r["t"] for r in direct), default=None)
        # Recovery: first request after recover_t served by the primary, and from
        # when on every request is served by the primary.
        back = [r for r in after if r["upstream"] == "primary"]
        first_back = min((r["t"] for r in back), default=None)
        last_fb = max((r["t"] for r in after if r["upstream"] == "fallback"), default=recover_t)
        reasons = {}
        for r in during:
            reasons[r["reason"] or "-"] = reasons.get(r["reason"] or "-", 0) + 1
        o = {
            "requests": len(rows), "client_errors": len(errors),
            "error_statuses": sorted({r["status"] for r in errors}),
            "fault_at_s": round(fault_t, 3), "recover_at_s": round(recover_t, 3),
            "baseline": lat(before), "outage_all": lat(during),
            "outage_per_request_failover": lat(per_req), "outage_breaker_open": lat(direct),
            "per_request_failovers": len(per_req), "breaker_open_requests": len(direct),
            "reasons_during_outage": reasons,
            "ms_fault_to_first_breaker_open_route": round((first_direct - fault_t) * 1000, 1) if first_direct else None,
            "ms_fault_to_last_per_request_failover": round((last_per_req - fault_t) * 1000, 1),
            "ms_recover_to_first_primary": round((first_back - recover_t) * 1000, 1) if first_back else None,
            "ms_recover_to_all_primary": round((last_fb - recover_t) * 1000, 1),
            "after_recovery": lat(after),
        }
        out[kind] = o
        b, pr, d = o["baseline"], o["outage_per_request_failover"], o["outage_breaker_open"]
        print(f"  [{kind}] {o['requests']} requests, {o['client_errors']} client errors; baseline p50/p99 "
              f"{b['p50']:.1f}/{b['p99']:.1f} ms")
        print(f"     {o['per_request_failovers']} per-request failovers p50/p99/max {pr['p50']:.1f}/{pr['p99']:.1f}/"
              f"{pr['max']:.1f} ms; {o['breaker_open_requests']} breaker-open routes p50/p99 {d['p50']:.1f}/"
              f"{d['p99']:.1f} ms")
        print(f"     fault -> last per-request failover {o['ms_fault_to_last_per_request_failover']} ms; "
              f"recover -> first primary {o['ms_recover_to_first_primary']} ms, all primary "
              f"{o['ms_recover_to_all_primary']} ms; reasons {reasons}")
    return {"workers": args.workers, "concurrency": args.fo_concurrency, "duration_s": args.duration,
            "breaker": {"failure_threshold": 5, "open_ms": 1000, "max_open_ms": 30000, "primary_ttfb_timeout_ms": 300},
            "kinds": out}


# ------------------------------------------------------------------ restore --
def snapshot_now(admin):
    st, acc = http_json(admin, "POST", "/admin/v1/snapshot", token=ADMIN)
    assert st == 202, acc
    deadline = time.time() + 120
    while time.time() < deadline:
        s = http_json(admin, "GET", "/admin/v1/snapshot", token=ADMIN)[1]
        if s["saveCompleted"] >= acc["request"]:
            return s["lastSave"]
        time.sleep(0.05)
    raise RuntimeError("snapshot did not complete")


def section_restore(args, root):
    base = args.base_port + 40
    res = {}
    for n in args.entries:
        log = open(os.path.join(root, f"restore-{n}.log"), "a")
        up_port = base + 90
        up = mock(up_port, "llm", 1, 3, tokens=args.tokens, log=log)
        texts = [f"support question {i}: how do I fix issue {i * 7919 % 100003}?" for i in range(n)]
        r = {"entries": n}
        px = None
        try:
            for mode in ("warm", "cold"):
                vol = os.path.join(root, f"vol-{n}-{mode}.raw")
                with open(vol, "wb") as f:
                    f.truncate(args.volume_mb << 20)
                env = proxy_env(base, base + 1, up_port, WORKERS=args.workers, CACHE_MAX_MB=2048,
                                SNAPSHOT_PATH=vol, SNAPSHOT_MODE="block", SNAPSHOT_INTERVAL_S=0)
                px = start_proxy(args.binary, env, log)
                if mode == "warm":
                    fill = asyncio.run(run_ids(base, texts, 64))
                    bad = {s for s, _, _ in fill if s != 200}
                    assert not bad, f"fill failed: statuses {bad}"
                    r["save"] = snapshot_now(base + 1)
                stop(px, signal.SIGKILL)  # crash: no shutdown snapshot
                c0 = mock_requests(up_port)
                t = time.perf_counter()
                px = subprocess.Popen([args.binary], env=env, stdout=log, stderr=subprocess.STDOUT)
                assert wait_port_fast(base), "restart failed"
                ready_ms = (time.perf_counter() - t) * 1000
                restore = http_json(base + 1, "GET", "/admin/v1/snapshot", token=ADMIN)[1]["lastRestore"]
                t = time.perf_counter()
                replay = asyncio.run(run_ids(base, texts, 64))
                replay_s = time.perf_counter() - t
                stop(px)
                hits = sum(1 for _, x, _ in replay if x == "HIT")
                r[mode] = {"ready_ms": round(ready_ms, 1), "restore": restore, "replay_hits": hits,
                           "replay_errors": sum(1 for s, _, _ in replay if s != 200),
                           "upstream_calls_during_replay": mock_requests(up_port) - c0,
                           "replay_seconds": round(replay_s, 2), "replay": lat([{"ms": m} for _, _, m in replay])}
                m = r[mode]
                print(f"  [{n} entries, {mode}] ready {m['ready_ms']:.0f} ms (restore {restore['durationMs']:.1f} ms, "
                      f"loaded {restore['loaded']}); replay {hits}/{n} hits, {m['upstream_calls_during_replay']} "
                      f"upstream calls, p50/p99 {m['replay']['p50']:.2f}/{m['replay']['p99']:.2f} ms")
            if "save" in r:
                print(f"     snapshot: {r['save']['entries']} entries, {r['save']['bytes'] / 1e6:.1f} MB, "
                      f"saved in {r['save']['durationMs']:.1f} ms")
        finally:
            stop(px)
            stop(up)
        res[str(n)] = r
    return {"workers": args.workers, "response_tokens": args.tokens, "runs": res}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--sections", nargs="+", default=["load", "failover", "restore"])
    ap.add_argument("--base-port", type=int, default=21000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[32, 500, 1000])
    ap.add_argument("--hey-seconds", type=int, default=10)
    ap.add_argument("--kinds", nargs="+", default=["crash", "error", "hang"])
    ap.add_argument("--fo-concurrency", type=int, default=32)
    ap.add_argument("--duration", type=float, default=20)
    ap.add_argument("--fault-at", type=float, default=5)
    ap.add_argument("--recover-at", type=float, default=12)
    ap.add_argument("--entries", type=int, nargs="+", default=[10000, 100000])
    ap.add_argument("--tokens", type=int, default=200, help="mock answer length (words) for the restore section")
    ap.add_argument("--volume-mb", type=int, default=2048)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    nofile = raise_nofile()
    root = tempfile.mkdtemp(prefix="vg-gaps-")
    env = {"date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
           "kernel": platform.release(), "cpus": os.cpu_count(), "python": platform.python_version(),
           "nofile": nofile}
    try:
        env["cpu_model"] = next(ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                                 if ln.startswith("model name"))
    except (OSError, StopIteration):
        pass
    report = {"env": env, "params": vars(args)}
    print(f"logs in {root}")
    for s in args.sections:
        print(f"\n==> {s}")
        report[s] = {"load": section_load, "failover": section_failover, "restore": section_restore}[s](args, root)
        if args.out:
            json.dump(report, open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
