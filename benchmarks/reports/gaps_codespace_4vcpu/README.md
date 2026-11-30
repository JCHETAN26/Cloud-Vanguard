# Load at high concurrency, failover timing, warm restore at scale

Three runs of `benchmarks/bench_gaps.py` (2026-11-30, GitHub Codespace, 4 vCPU AMD EPYC 7763, kernel 6.8, Release
build, 2 gateway workers):

```
python3 benchmarks/bench_gaps.py --binary proxy-cpp/build-release/vanguard-proxy \
  --duration 30 --fault-at 5 --recover-at 15 --entries 10000 100000 --out runN.json
```

`runN.json` holds the full record and `runN.txt` the console output. Summary tables are in the top-level README
under *Results*.

How to read the failover fields:

- `ms_fault_to_first_breaker_open_route`: time from the injected fault to the first request the gateway sent
  straight to the fallback because the primary's breaker was open.
- `per_request_failovers`: requests that tried the primary, failed, and were retried on the fallback before any byte
  reached the client. That includes the breaker's half-open probes during the outage, which is why
  `ms_fault_to_last_per_request_failover` (about 7–8 s) is the last failed probe, not the time to stabilize.
- `ms_recover_to_first_primary`: time from the primary coming back to the first request it served. This is set by
  the breaker's backoff (1 s, doubling after each failed probe, capped at 30 s).

Limits: single gateway node; mock LLMs (Python) instead of vLLM; `hey` runs on the same 4 vCPUs as the gateway; the
failover load is closed-loop at 32 connections.
