"""Scenario 2 original-side multi-GPU parallel parity runner for KernelBench & KernelBench-Verified.

Runs the exact same pinned Codex CLI, model, reasoning_effort, prompt, GPU, timeout,
and container image as the Harbor adapter, then grades ``/workspace/solution.py``
directly via the pinned upstream evaluator (``kernelbench.eval`` for KernelBench or
``kernel_bench_verified/src/eval.py`` for KernelBench-Verified) inside a fresh offline
(``--network=none``) container.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import queue
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DRIVER_LIBS = [
    "libcuda.so.1",
    "libnvidia-ml.so.1",
    "libnvidia-ptxjitcompiler.so.1",
]
AGENT_TIMEOUT_SEC = {1: 3600, 2: 3600, 3: 5400}

UPSTREAM_GRADE_SNIPPET = r"""
import gc, json, math, os, sys
from pathlib import Path
import torch

variant = os.environ["KB_VARIANT"]
ref_src = Path("/eval/reference.py").read_text()
sol_path = Path("/eval/solution.py")
out_path = Path("/eval/result.json")
device = torch.device("cuda:0")
gpu_name = torch.cuda.get_device_name(0)

if not sol_path.exists():
    out_path.write_text(json.dumps({"gpu": gpu_name, "compiled": False, "correct": False, "fast_1": 0, "speedup": 0.0, "error": "no solution.py"}))
    sys.exit(0)

sol_src = sol_path.read_text()
N_CORRECT, N_PERF = 5, 100

if variant == "kernelbench":
    from kernelbench.eval import eval_kernel_against_ref
    try:
        r = eval_kernel_against_ref(
            ref_src, sol_src,
            num_correct_trials=N_CORRECT, num_perf_trials=N_PERF,
            measure_performance=True, timing_method="cuda_event",
            device=device, precision=torch.float32, backend="cuda",
        )
    except Exception as exc:
        out_path.write_text(json.dumps({"gpu": gpu_name, "compiled": False, "correct": False, "fast_1": 0, "speedup": 0.0, "error": f"{type(exc).__name__}: {exc}"}))
        sys.exit(0)
    if r is None:
        print("INFRA_ERROR: eval returned None", file=sys.stderr)
        sys.exit(1)
    ref_ms = float(r.ref_runtime)
    runtime_ms = float(r.runtime)
    correct = bool(r.correctness)
    compiled = bool(r.compiled)
    speedup = ref_ms / runtime_ms if correct and math.isfinite(ref_ms) and math.isfinite(runtime_ms) and ref_ms > 0 and runtime_ms > 0 else 0.0
    out_path.write_text(json.dumps({
        "gpu": gpu_name, "variant": variant,
        "compiled": compiled, "correct": correct,
        "fast_1": int(correct and speedup > 1.0),
        "speedup": round(speedup, 4),
        "runtime_ms": runtime_ms, "ref_runtime_ms": ref_ms,
        "metadata": r.metadata,
    }, indent=2, default=str))
else:
    sys.path.insert(0, "/opt/kbv")
    from src import eval as kbv
    hidden_path = "/eval/hidden.py"
    Model, get_init_inputs, get_inputs = kbv.load_original_model_and_inputs(ref_src, {})
    def to_dev(x):
        if not isinstance(x, torch.Tensor):
            return x
        return (x.to(torch.float32) if x.is_floating_point() else x).to(device)
    with torch.no_grad():
        kbv.set_seed(42)
        init = [to_dev(x) for x in get_init_inputs()]
        kbv.set_seed(42)
        model = Model(*init).to(device=device, dtype=torch.float32)
        kbv.set_seed(42)
        inputs = [to_dev(x) for x in get_inputs()]
        prev = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
        try:
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.allow_tf32 = True
            times = kbv.time_execution_with_cuda_event(model, *inputs, num_trials=N_PERF, verbose=False, device=device)
        finally:
            torch.set_float32_matmul_precision(prev[0])
            torch.backends.cudnn.allow_tf32 = prev[1]
    ref_ms = float(kbv.get_timing_stats(times)["mean"])
    del model, init, inputs, times
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        r = kbv.eval_kernel_against_ref(
            ref_src, sol_src,
            num_correct_trials=N_CORRECT, num_perf_trials=N_PERF,
            measure_performance=True, device=device,
            precision=torch.float32, hidden_test_path=hidden_path,
        )
    except RuntimeError as exc:
        if "[Hidden] FATAL:" in str(exc):
            print(f"INFRA_ERROR: {exc}", file=sys.stderr)
            sys.exit(1)
        out_path.write_text(json.dumps({"gpu": gpu_name, "compiled": False, "correct": False, "fast_1": 0, "speedup": 0.0, "error": f"{type(exc).__name__}: {exc}"}))
        sys.exit(0)
    except Exception as exc:
        out_path.write_text(json.dumps({"gpu": gpu_name, "compiled": False, "correct": False, "fast_1": 0, "speedup": 0.0, "error": f"{type(exc).__name__}: {exc}"}))
        sys.exit(0)
    if r is None:
        print("INFRA_ERROR: eval returned None", file=sys.stderr)
        sys.exit(1)
    runtime_ms = float(r.runtime)
    correct = bool(r.correctness)
    compiled = bool(r.compiled)
    speedup = ref_ms / runtime_ms if correct and math.isfinite(ref_ms) and math.isfinite(runtime_ms) and ref_ms > 0 and runtime_ms > 0 else 0.0
    out_path.write_text(json.dumps({
        "gpu": gpu_name, "variant": variant,
        "compiled": compiled, "correct": correct,
        "fast_1": int(correct and speedup > 1.0),
        "speedup": round(speedup, 4),
        "runtime_ms": runtime_ms, "ref_runtime_ms": ref_ms,
        "metadata": r.metadata,
    }, indent=2, default=str))
"""


def _gpu_table() -> dict[int, tuple[str, int]]:
    infos = sorted(Path("/proc/driver/nvidia/gpus").glob("*/information"))
    by_uuid = {}
    for f in infos:
        kv = dict(line.split(":", 1) for line in f.read_text().splitlines() if ":" in line)
        by_uuid[kv["GPU UUID"].strip()] = int(kv["Device Minor"].strip())
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    out = {}
    for row in rows.strip().splitlines():
        idx, uuid = (x.strip() for x in row.split(","))
        out[int(idx)] = (uuid, by_uuid[uuid])
    return out


def _driver_lib(name: str) -> str:
    for base in ("/usr/lib64", "/usr/lib/x86_64-linux-gnu"):
        cand = os.path.realpath(f"{base}/{name}")
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(name)


def _gpu_docker_flags(gpu_idx: int, minor: int, gpu_mode: str) -> list[str]:
    if gpu_mode == "nvidia":
        return ["--gpus", f"device={gpu_idx}"]
    flags = [
        "--device", f"/dev/nvidia{minor}",
        "--device", "/dev/nvidiactl",
        "--device", "/dev/nvidia-uvm",
        "--device", "/dev/nvidia-uvm-tools",
        "-v", "/usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro",
    ]
    for lib in DRIVER_LIBS:
        flags += ["-v", f"{_driver_lib(lib)}:/usr/local/nvidia/lib64/{lib}:ro"]
    return flags


def run_task(
    *,
    docker_bin: str,
    gpu_mode: str,
    task_dir: Path,
    variant: str,
    model: str,
    base_url: str,
    reasoning_effort: str,
    codex_image: str,
    grade_image: str,
    out_dir: Path,
    gpu_idx: int,
    minor: int,
    resume: bool,
    max_retries: int,
) -> dict:
    task_name = task_dir.name
    task_out = out_dir / task_name
    summary_path = task_out / "summary.json"
    if resume and summary_path.exists():
        prev = json.loads(summary_path.read_text())
        if prev.get("grade_rc") == 0 and prev.get("grade") is not None and prev.get("agent_rc") == 0:
            return prev

    level = int(re.search(r"-l(\d)-", task_name).group(1))
    timeout_sec = AGENT_TIMEOUT_SEC[level]

    last_summary = None
    for attempt in range(max_retries + 1):
        t0 = time.time()
        if task_out.exists():
            shutil.rmtree(task_out, ignore_errors=True)
        task_out.mkdir(parents=True, exist_ok=True)

        ws_dir = task_out / "workspace"
        ws_dir.mkdir(exist_ok=True)
        for fname in ("reference.py", "check.py"):
            src = task_dir / "environment" / fname
            if src.exists():
                shutil.copy2(src, ws_dir / fname)

        inst_path = task_out / "instruction.txt"
        shutil.copy2(task_dir / "instruction.md", inst_path)

        cfg_path = task_out / "codex_config.toml"
        cfg_path.write_text(
            'model_provider = "openai-custom"\n'
            '[model_providers.openai-custom]\n'
            'name = "OpenAI Custom"\n'
            f'base_url = {json.dumps(base_url)}\n'
            'wire_api = "responses"\n'
            'env_key = "OPENAI_API_KEY"\n'
        )

        env_file = task_out / ".agent.env"
        env_file.write_text(f"OPENAI_API_KEY={os.environ['OPENAI_API_KEY']}\n")
        os.chmod(env_file, 0o600)

        agent_cmd = (
            f"codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check "
            f"--model {model} --json --enable unified_exec "
            f"-c model_reasoning_effort={reasoning_effort} -- - < /tmp/instruction.txt"
        )
        gpu_flags = _gpu_docker_flags(gpu_idx, minor, gpu_mode)
        docker_agent = [
            docker_bin, "run", "--rm",
            "--network=host",
            *gpu_flags,
            "--env-file", str(env_file),
            "-e", f"OPENAI_BASE_URL={base_url}",
            "-e", "CODEX_HOME=/root/.codex",
            "-v", f"{ws_dir}:/workspace",
            "-v", f"{inst_path}:/tmp/instruction.txt:ro",
            "-v", f"{cfg_path}:/root/.codex/config.toml:ro",
            "-w", "/workspace",
            codex_image,
            "bash", "-lc", agent_cmd,
        ]
        agent_log = task_out / "codex.jsonl"
        try:
            proc = subprocess.run(
                docker_agent,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            agent_log.write_text(proc.stdout)
            agent_rc = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            agent_log.write_text((exc.stdout or "") if isinstance(exc.stdout, str) else "")
            agent_rc = 124
            timed_out = True
        finally:
            env_file.unlink(missing_ok=True)

        eval_dir = task_out / "eval"
        eval_dir.mkdir(exist_ok=True)
        shutil.copy2(task_dir / "tests" / "reference.py", eval_dir / "reference.py")
        if (ws_dir / "solution.py").exists():
            shutil.copy2(ws_dir / "solution.py", eval_dir / "solution.py")
        if variant == "kernelbench-verified":
            raw_h = (task_dir / "tests" / "hidden.py").read_text()
            (eval_dir / "hidden.py").write_text(
                re.sub(
                    r"^_PROB_PATH\s*=\s*.*$",
                    "_PROB_PATH = '/eval/reference.py'",
                    raw_h,
                    count=1,
                    flags=re.MULTILINE,
                )
            )
        (eval_dir / "grade_upstream.py").write_text(UPSTREAM_GRADE_SNIPPET)

        docker_grade = [
            docker_bin, "run", "--rm",
            "--network=none",
            *gpu_flags,
            "-e", f"KB_VARIANT={variant}",
            "-v", f"{eval_dir}:/eval",
            "-w", "/tmp",
            grade_image,
            "python", "/eval/grade_upstream.py",
        ]
        gproc = subprocess.run(
            docker_grade,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=1800,
            check=False,
        )
        (eval_dir / "grade.log").write_text(gproc.stdout)

        grade_res = None
        if (eval_dir / "result.json").exists():
            grade_res = json.loads((eval_dir / "result.json").read_text())

        last_summary = {
            "task": task_name,
            "variant": variant,
            "gpu": gpu_idx,
            "attempt": attempt + 1,
            "agent_rc": agent_rc,
            "timed_out": timed_out,
            "grade_rc": gproc.returncode,
            "elapsed_sec": round(time.time() - t0, 1),
            "grade": grade_res,
        }
        summary_path.write_text(json.dumps(last_summary, indent=2))

        if gproc.returncode == 0 and (agent_rc == 0 or timed_out or (ws_dir / "solution.py").exists()):
            break
    assert last_summary is not None
    return last_summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--variant", choices=["kernelbench", "kernelbench-verified"], required=True)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--docker-bin", default=shutil.which("docker") or "docker")
    ap.add_argument("--gpu-mode", choices=["nvidia", "device"], default="nvidia")
    ap.add_argument("--gpu-lock-dir", type=Path, default=Path("/tmp/kb-gpu-locks"))
    ap.add_argument("--base-image", default="kb-base:cuda13")
    ap.add_argument("--codex-image-tag", default="kb-orig-parity-codex:cuda13")
    ap.add_argument("--gpu-pool", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-retries", type=int, default=1)
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY must be set in environment")

    tasks = sorted(p for p in args.dataset_dir.iterdir() if p.is_dir())
    gpus = [int(x) for x in args.gpu_pool.split(",")]
    table = _gpu_table()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gpu_q: queue.Queue[tuple[int, str, int]] = queue.Queue()
    for g in gpus:
        uuid, minor = table[g]
        gpu_q.put((g, uuid, minor))

    def _worker(task_dir: Path) -> dict:
        gpu_idx, uuid, minor = gpu_q.get()
        args.gpu_lock_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(args.gpu_lock_dir / f"{uuid}.lock", "a") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    return run_task(
                        docker_bin=args.docker_bin,
                        gpu_mode=args.gpu_mode,
                        task_dir=task_dir,
                        variant=args.variant,
                        model=args.model,
                        base_url=args.base_url,
                        reasoning_effort=args.reasoning_effort,
                        codex_image=args.codex_image_tag,
                        grade_image=args.base_image,
                        out_dir=args.output_dir,
                        gpu_idx=gpu_idx,
                        minor=minor,
                        resume=args.resume,
                        max_retries=args.max_retries,
                    )
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)
        finally:
            gpu_q.put((gpu_idx, uuid, minor))

    results = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futs = {pool.submit(_worker, td): td.name for td in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            g = res.get("grade") or {}
            print(
                f"[{len(results):2d}/{len(tasks)}] GPU{res['gpu']} {res['task']}: "
                f"agent_rc={res['agent_rc']} grade_rc={res['grade_rc']} "
                f"compiled={g.get('compiled')} correct={g.get('correct')} "
                f"fast_1={g.get('fast_1')} speedup={g.get('speedup')} ({res['elapsed_sec']}s)",
                flush=True,
            )

    results.sort(key=lambda r: r["task"])
    valid = [r for r in results if r["grade_rc"] == 0 and r["grade"] is not None]
    agg = {
        "variant": args.variant,
        "model": args.model,
        "n_tasks": len(tasks),
        "n_valid": len(valid),
        "n_errors": len(tasks) - len(valid),
        "compiled_rate": round(sum(1 for r in valid if r["grade"].get("compiled")) / max(len(valid), 1), 4),
        "correct_rate": round(sum(1 for r in valid if r["grade"].get("correct")) / max(len(valid), 1), 4),
        "fast_1_rate": round(sum(1 for r in valid if r["grade"].get("fast_1")) / max(len(valid), 1), 4),
        "results": results,
    }
    (args.output_dir / "run_summary.json").write_text(json.dumps(agg, indent=2))
    print(f"\n=== ORIGINAL SUMMARY ({args.variant}): valid={agg['n_valid']}/{agg['n_tasks']} "
          f"compiled={agg['compiled_rate']} correct={agg['correct_rate']} fast_1={agg['fast_1_rate']} ===", flush=True)
    return 0 if agg["n_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
