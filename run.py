#!/usr/bin/env python3
"""AI Benchmark Lab entry point.

Usage:
    python3 run.py                # serve on configured host/port (127.0.0.1:8787)
    python3 run.py --host 0.0.0.0 --port 9000
    python3 run.py --detect       # print detected hardware and exit
    python3 run.py --selftest     # run a quick live self-test
"""
from __future__ import annotations

import argparse
import json
import sys

from backend import server
from backend.config import APP_NAME, APP_VERSION, settings


def main(argv=None):
    ap = argparse.ArgumentParser(description=f"{APP_NAME} {APP_VERSION}")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--detect", action="store_true", help="print detected hardware and exit")
    ap.add_argument("--selftest", action="store_true", help="run a live self-test and exit")
    args = ap.parse_args(argv)

    if args.detect:
        from backend import hardware
        print(json.dumps(hardware.detect_all(), indent=2, default=str))
        return 0

    if args.selftest:
        return selftest()

    server.serve(args.host, args.port)
    return 0


def selftest() -> int:
    from backend import (benchmark, capabilities, db, discovery, hardware,
                         recommend)
    db.init_db()
    print(f"== {APP_NAME} {APP_VERSION} self-test ==")
    prof = hardware.detect_all()
    print(f"[hardware] {prof['cpu']['model']} | {prof['ram']['total_gb']}GB RAM | "
          f"{prof['gpu_count']} GPU(s) | fp={prof['fingerprint']}")
    for g in prof["gpu"]:
        print(f"           GPU{g['index']} {g['name']} {g['vram_total_mb']}MB")
    print("[discover] querying sources...")
    disc = discovery.discover_all(include_hf=True, hf_query="qwen3", include_ollama_lib=False)
    print(f"           HF={len(disc['huggingface'])} ollama={len(disc['ollama'])} "
          f"lmstudio={len(disc['lmstudio'])}")
    models = disc["ollama"] + disc["lmstudio"] + disc["huggingface"]
    recs = recommend.recommend(models, prof, priority="general", context=4096, limit=5)
    print("[recommend] top candidates:")
    for r in recs:
        print(f"           {r['model']['name']} -> {r['classification']['label']} "
              f"(score {r['rank_score']})")
    installed = disc["ollama"]
    if installed:
        m = installed[0]["name"]
        print(f"[benchmark] running real inference on {m} ...")
        res = benchmark.run_benchmark(m, "ollama", {"max_tokens": 80, "context": 2048}, prof,
                                      trials=1, do_cold=False)
        mm = res["metrics"]
        print(f"           status={res['status']} gen={mm.get('gen_tokens_per_s')} tok/s "
              f"ttft={mm.get('ttft_s')}s vram_peak={res['telemetry']['per_gpu_vram_peak_mb']}")
        print("[capabilities] running subset...")
        cap = capabilities.run_suite(m, "ollama", {"max_tokens": 200, "temperature": 0.0}, prof,
                                     categories=["factual_accuracy", "structured_json"])
        print(f"           objective={cap['objective_pct']}% ({cap['passed']}/{cap['total_objective']})")
    print("== self-test complete ==")
    return 0


if __name__ == "__main__":
    sys.exit(main())