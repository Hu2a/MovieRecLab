"""Day03 run orchestration; no alternative implementation of learner algorithms."""

import os
import time
from datetime import datetime, timezone

from .artifacts import PreparedRun, run_directory, runtime_versions, write_json
from .itemcf_store import load_itemcf
from .model_store import load_model
from .recsys.evaluation.protocol import evaluate
from .recsys.recall.itemcf import ItemCF


def peak_working_set_bytes() -> int | None:
    """Windows OS peak working set, including native allocations; unsupported -> null."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return int(counters.PeakWorkingSetSize)
    return None


def execute(args, config) -> int:
    if not args.prepare_run:
        raise ValueError("--prepare-run is required; never implicitly selects latest")
    prepared = PreparedRun(config, args.prepare_run)
    expected = {**prepared.identity, **runtime_versions(), "dataset_id": config.dataset.name,
                "positive_threshold": config.positive_threshold}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.command == "train":
        run_id = f"itemcf-{stamp}"
        output = run_directory(config.artifacts.root, run_id)
        manifest = {**expected, "run_id": run_id, "prepare_run": args.prepare_run,
                    "kind": "itemcf_model", "seed": config.seed,
                    "config": config.model_dump(mode="json"),
                    "created_at": datetime.now(timezone.utc).isoformat()}
        start, cpu = time.perf_counter(), time.process_time()
        status = "failed"
        try:
            model = ItemCF.fit(prepared.window("A"), config)
            model.save(output, manifest)
            status = "success"
        except Exception as exc:
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / "manifest.json", {**manifest, "status": "failed",
                       "error_code": "learning_incomplete" if isinstance(exc, NotImplementedError)
                       else "training_failed"})
            raise
        finally:
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / "resources.json", {
                "status": status, "wall_seconds": time.perf_counter() - start,
                "cpu_seconds": time.process_time() - cpu,
                "process_peak_working_set_bytes": peak_working_set_bytes(),
                "memory_scope": "whole process lifetime; includes native allocations on Windows",
                "neighbor_limit": config.itemcf.neighbor_limit,
                "history_limit": config.itemcf.history_limit,
            })
        print(f"ItemCF model saved: {run_id}")
        return 0
    if args.command != "evaluate" or not args.model_run:
        raise ValueError("ItemCF evaluation requires --model-run")
    model, manifest = load_itemcf(run_directory(config.artifacts.root, args.model_run),
                                  {**expected, "run_id": args.model_run})
    baseline = None
    if args.baseline_model_run:
        baseline, _ = load_model(run_directory(config.artifacts.root, args.baseline_model_run),
                                 {**expected, "run_id": args.baseline_model_run})
    run_id = f"itemcf-evaluation-{stamp}"
    output = run_directory(config.artifacts.root, run_id)
    output.mkdir(parents=True, exist_ok=False)
    record = {**manifest, "kind": "itemcf_evaluation", "run_id": run_id, "status": "running",
              "model_run": args.model_run, "baseline_model_run": args.baseline_model_run,
              "split": "C", "fallback": "none"}
    write_json(output / "manifest.json", record)
    start = time.perf_counter()
    try:
        split = prepared.split()
        summary, per_user = evaluate(model, split, config.positive_threshold)
        write_json(output / "metrics.json", summary)
        write_json(output / "per-user.json", per_user)
        if baseline is not None:
            baseline_summary, baseline_users = evaluate(baseline, split, config.positive_threshold)
            write_json(output / "baseline-metrics.json", baseline_summary)
            write_json(output / "baseline-per-user.json", baseline_users)
            write_json(output / "comparison.json", {
                "split": "C", "itemcf": summary, "popularity": baseline_summary,
                "delta_itemcf_minus_popularity": {
                    key: None if summary[key] is None or baseline_summary[key] is None
                    else summary[key] - baseline_summary[key]
                    for key in ("recall@10", "recall@20", "ndcg@10", "ndcg@20")}})
    except Exception:
        write_json(output / "manifest.json", {**record, "status": "failed"})
        raise
    write_json(output / "resources.json", {"wall_seconds": time.perf_counter() - start,
                                           "process_peak_working_set_bytes": peak_working_set_bytes()})
    write_json(output / "manifest.json", {**record, "status": "success"})
    print(f"ItemCF C-window evaluation: {run_id}")
    return 0
