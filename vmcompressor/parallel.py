"""Run the model on several graphics cards at once: every card has its own process with its own copy of the model."""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from queue import Queue
from typing import Iterator

_model = None  # in the process of a card


def _start(card: int, model_class, options: dict) -> None:
    global _model
    allowed = [c for c in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if c]
    os.environ["CUDA_VISIBLE_DEVICES"] = allowed[card] if card < len(allowed) else str(card)
    _model = model_class(**options)


def _call(method: str, job: tuple):
    return getattr(_model, method)(*job)


class Cards:
    """``run`` gives (number of the job, result) as soon as a job is ready. A free card takes the next job."""

    def __init__(self, model_class, options: dict, gpus: int) -> None:
        self.workers = [ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), _start, (i, model_class, options)) for i in range(gpus)]

    def run(self, method: str, jobs: list[tuple]) -> Iterator[tuple[int, object]]:
        free: Queue = Queue()
        for worker in self.workers:
            free.put(worker)

        def one(job: tuple):
            worker = free.get()
            try:
                return worker.submit(_call, method, job).result()
            finally:
                free.put(worker)

        with ThreadPoolExecutor(len(self.workers)) as threads:
            started = {threads.submit(one, job): i for i, job in enumerate(jobs)}
            try:
                for done in as_completed(started):
                    yield started[done], done.result()
            except BaseException:
                threads.shutdown(wait=False, cancel_futures=True)
                raise

    def close(self) -> None:
        for worker in self.workers:
            worker.shutdown(cancel_futures=True)


class OneCard:
    """The same in this process, one job after the other."""

    def __init__(self, model) -> None:
        self.model = model

    def run(self, method: str, jobs: list[tuple]) -> Iterator[tuple[int, object]]:
        for i, job in enumerate(jobs):
            yield i, getattr(self.model, method)(*job)

    def close(self) -> None:
        pass
