"""Runs jobs for the desktop app: one JSON object per line on stdin and stdout.

A separate process keeps the window responsive and survives a GPU driver reset.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from pathlib import Path

from . import media, nr_weights, pipeline
from .errors import EnhancerError
from .gpu import choose_gpu
from .settings import Settings


def serve(gpu_name: str = "auto") -> int:
    # Only events may reach the real stdout.
    out, sys.stdout = sys.stdout, sys.stderr
    lock = threading.Lock()

    def send(**event) -> None:
        with lock:
            out.write(json.dumps(event) + "\n")
            out.flush()

    try:
        gpu = choose_gpu(gpu_name)
    except EnhancerError as error:
        send(event="fatal", message=str(error))
        return 1
    enhancer = pipeline.Enhancer(
        gpu, lambda name, done, total: send(event="download", name=name, done=done, total=total)
    )
    send(event="ready", gpu=gpu.name, amd=gpu.is_amd, neural=nr_weights.find_dll() is not None)

    jobs: queue.Queue = queue.Queue()
    cancelled: set[int] = set()
    current = [None]

    def read() -> None:
        for line in sys.stdin:
            message = json.loads(line)
            if "cancel" in message:
                cancelled.add(message["cancel"])
                if current[0] == message["cancel"]:
                    enhancer.cancel.set()
            else:
                jobs.put(message)
        enhancer.cancel.set()
        jobs.put(None)

    threading.Thread(target=read, daemon=True).start()
    while (job := jobs.get()) is not None:
        number = job["id"]
        enhancer.cancel.clear()
        current[0] = number
        try:
            if number in cancelled:
                raise pipeline.Cancelled
            send(id=number, event="done", **_run(enhancer, job, _reporter(send, number)))
        except pipeline.Cancelled:
            send(id=number, event="cancelled")
        except EnhancerError as error:
            send(id=number, event="error", message=str(error))
        except Exception as error:  # keep serving; the next job may be fine
            send(id=number, event="error", message=f"{type(error).__name__}: {error}")
        current[0] = None
    return 0


def _reporter(send, number):
    started = last = time.monotonic()

    def report(done: int, total: int, unit: str) -> None:
        nonlocal last
        now = time.monotonic()
        if done == total or now - last > 0.1:
            last = now
            send(id=number, event="progress", done=done, total=total, unit=unit, rate=done / max(now - started, 1e-3))

    return report


def _run(enhancer: pipeline.Enhancer, job: dict, report) -> dict:
    settings = Settings.from_dict(job["settings"])
    source = Path(job["input"])
    if job["job"] == "preview":
        if pipeline.is_image(source):
            frame = pipeline.load_image(source)[0]
        else:
            frame = media.extract_frame(source, job.get("seconds", 0.0), settings, enhancer.gpu)
        result = enhancer.frame(frame, settings, report)
        for pixels, name in ((frame, "before"), (result, "after")):
            pipeline.save_image(pixels, None, {}, Path(job[name]), 100)
        return {"before": job["before"], "after": job["after"]}
    folder = Path(job["folder"]) if job.get("folder") else None
    output = pipeline.default_output(source, settings, folder)
    if pipeline.is_image(source):
        result = enhancer.image(source, output, settings, report)
    else:
        result = enhancer.video(source, output, settings, report)
    return {"output": str(result.output), "seconds": result.seconds, "warnings": result.warnings,
            "encoder": result.encoder}  # fmt: skip
