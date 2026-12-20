"""Independent source-pair processes with immutable attempts and atomic commits."""
from __future__ import annotations
import dataclasses, importlib, importlib.metadata, importlib.util
import multiprocessing as mp
import os, queue, re, sys, time, traceback, uuid
from pathlib import Path
from .._paths import validate_output_path
from .config import PairJob, RuntimeConfig, WorkerContext
from .io import atomic_json, content_fingerprint, file_sha256, read_json, save_arrays
from .locks import (
    OwnershipLock,
    OwnershipError,
    owner_is_alive,
    process_identity,
    utc_now,
)
from .resources import (
    configure_worker,
    gpu_lease_path,
    gpu_memory,
    plan_resources,
    require_gpu_cohort,
)


class PairExecutionError(RuntimeError):
    def __init__(self, message, summary):
        super().__init__(message)
        self.summary = summary


def validate_output_directory(path):
    return validate_output_path(path)


def _progress(path, value):
    try:
        atomic_json(path, value)
    except PermissionError:
        # A reader-held Windows handle cannot turn a successful model into a
        # failed task. Receipts, not this derived view, govern recovery.
        atomic_json(
            path.parent
            / "progress_updates"
            / (path.name + "." + uuid.uuid4().hex + ".json"),
            value,
        )


def _paused(config, output):
    return (output / "PAUSE_REQUEST.json").exists() or (
        config.pause_file is not None and Path(config.pause_file).exists()
    )


def _factory_name(factory):
    if isinstance(factory, str):
        if ":" not in factory:
            raise ValueError("Factory must be module:callable")
        return factory
    if "<locals>" in factory.__qualname__:
        raise ValueError("Factory must be importable by spawned workers")
    return factory.__module__ + ":" + factory.__qualname__


def _load_factory(name):
    module, attribute = name.split(":", 1)
    value = importlib.import_module(module)
    for part in attribute.split("."):
        value = getattr(value, part)
    return value


def _code_bindings(factory, extra):
    package = Path(__file__).resolve().parents[1]
    paths = set(package.rglob("*.py"))
    spec = importlib.util.find_spec(factory.split(":", 1)[0])
    if spec and spec.origin and spec.origin.endswith(".py"):
        paths.add(Path(spec.origin))
    paths.update(Path(path).resolve() for path in extra)
    return {str(path.resolve()): file_sha256(path) for path in sorted(paths)}


def _check_code(bindings):
    for path, expected in bindings.items():
        if file_sha256(path) != expected:
            raise RuntimeError("Execution source changed: " + path)


def _scope(jobs, factory, config, device, code_files):
    versions = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "scikit-learn", "torch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    files = {}
    pairs = []
    for job in jobs:
        for source in job.source_files:
            path = str(Path(source).resolve())
            if path not in files:
                files[path] = file_sha256(path)
        pairs.append(
            {
                "pair_id": job.pair_id,
                "payload_sha256": content_fingerprint(job.payload),
                "queries_sha256": content_fingerprint(job.queries),
                "source_fingerprint": job.source_fingerprint,
                "source_files": {
                    str(Path(p).resolve()): files[str(Path(p).resolve())]
                    for p in job.source_files
                },
            }
        )
    numeric = {
        name: getattr(config, name)
        for name in (
            "threads_per_worker",
            "candidate_rows",
            "diagnostic_rows",
            "inference_batch",
            "mls_batch",
            "solver_time_limit_seconds",
            "gpu_index",
        )
    }
    numeric["device"] = device
    if device == "cuda":
        from .resources import gpu_selector

        numeric["visible_gpu_selector"] = gpu_selector(config.gpu_index)
    value = {
        "schema": "stmls_pair_runtime_v1",
        "pairs": pairs,
        "factory": factory,
        "numeric_resources": numeric,
        "versions": versions,
        "code": _code_bindings(factory, code_files),
    }
    return {"sha256": content_fingerprint(value), "scope": value}


def _timing(value):
    return (
        dataclasses.asdict(value)
        if dataclasses.is_dataclass(value)
        else dict(value or {})
    )


def _seconds(value):
    value = _timing(value).get("algorithm_seconds")
    if value is None:
        return None
    value = float(value)
    if not 0 <= value < float("inf"):
        raise ValueError("Algorithm time must be finite and nonnegative")
    return value


def _adopt(output, jobs, digest):
    completed = {}
    for job in jobs:
        for query_job in job.queries:
            path = (
                output
                / "pairs"
                / job.pair_id
                / "queries"
                / query_job.query_id
                / "receipt.json"
            )
            if not path.exists():
                continue
            record = read_json(path)
            if (
                record.get("status") != "complete"
                or record.get("scope_sha256") != digest
            ):
                raise RuntimeError("Invalid or mismatched receipt: " + str(path))
            if record.get("query_sha256") != content_fingerprint(query_job.payload):
                raise RuntimeError("Query changed on resume: " + str(path))
            for item in record["files"]:
                artifact = Path(item["path"]).resolve()
                if (
                    not artifact.is_relative_to(output)
                    or artifact.stat().st_size != item["bytes"]
                    or file_sha256(artifact) != item["sha256"]
                ):
                    raise RuntimeError(
                        "Output integrity check failed: " + str(artifact)
                    )
            completed[job.pair_id + "/" + query_job.query_id] = record
    return completed


def _attempts(output):
    records = {}
    patterns = ("*/fit_attempts/*/attempt.json", "*/queries/*/attempts/*/attempt.json")
    for pattern in patterns:
        for path in (output / "pairs").glob(pattern):
            start = read_json(path)
            end = path.with_name("native_end.json")
            records[start["attempt_id"]] = {
                **start,
                **(read_json(end) if end.exists() else {}),
            }
    return records


def _summary(completed, attempts, expected, started, plan, status, errors):
    known = successful = 0.0
    unknown = 0
    committed = {record["attempt_id"] for record in completed.values()}
    for key, attempt in attempts.items():
        seconds = _seconds(attempt.get("timing"))
        if seconds is not None:
            known += seconds
            if attempt["kind"] == "fit" or key in committed:
                successful += seconds
        elif not owner_is_alive(attempt["owner"]):
            unknown += 1
    return {
        "status": status,
        "utc": utc_now(),
        "expected_queries": expected,
        "completed_queries": len(completed),
        "source_fit_attempts": sum(v["kind"] == "fit" for v in attempts.values()),
        "known_total_algorithm_seconds": known,
        "successful_algorithm_seconds": successful,
        "unknown_native_time_attempts": unknown,
        "all_native_time_exact": unknown == 0,
        "coordinator_wall_seconds": time.perf_counter() - started,
        "resources": plan,
        "errors": errors,
        "automation_enabled": False,
        "timing_note": "Summed worker algorithm costs are not parallel elapsed wall time.",
    }


def _worker(
    index, tasks, events, gate, stop, cohort, factory, config, plan, output_text, scope
):
    output = Path(output_text)
    cpus = tuple(plan["cpu_masks"][index])
    configure_worker(config.threads_per_worker, cpus)
    context = WorkerContext(
        f"worker{index:02d}", plan["device"], config.threads_per_worker, cpus, config
    )
    owner = process_identity()
    progress = output / "workers" / context.worker_id / "progress.json"
    engine = None

    def status(phase, **extra):
        _progress(progress, {"phase": phase, "owner": owner, "utc": utc_now(), **extra})

    def gpu_check():
        if plan["device"] == "cuda" and config.external_gpu_policy == "forbid":
            require_gpu_cohort(list(cohort), config.gpu_index)

    def begin(kind, pair_id, directory, query_id=None):
        record = {
            "attempt_id": directory.name,
            "kind": kind,
            "pair_id": pair_id,
            "owner": owner,
            "utc": utc_now(),
            "directory": str(directory),
        }
        if query_id is not None:
            record["query_id"] = query_id
        atomic_json(directory / "attempt.json", record)
        events.put(("attempt", record))
        return record

    def end(record, timing, wall):
        result = {**record, "timing": _timing(timing), "native_call_wall_seconds": wall}
        atomic_json(Path(record["directory"]) / "native_end.json", result)
        events.put(("attempt", result))

    try:
        status("waiting")
        gate.wait()
        _check_code(scope["scope"]["code"])
        if plan["device"] == "cuda":
            import torch

            torch.cuda.set_device(config.gpu_index)
        factory_function = _load_factory(factory)
        while not stop.is_set() and not _paused(config, output):
            item = tasks.get()
            if item is None:
                break
            job, queries = item
            pair_root = output / "pairs" / job.pair_id
            with OwnershipLock(pair_root / "owner.lock"):
                expected = next(
                    v for v in scope["scope"]["pairs"] if v["pair_id"] == job.pair_id
                )
                if (
                    content_fingerprint(job.payload) != expected["payload_sha256"]
                    or content_fingerprint(job.queries) != expected["queries_sha256"]
                ):
                    raise RuntimeError("Scientific payload changed after scope freeze")
                for path, digest in expected["source_files"].items():
                    if file_sha256(path) != digest:
                        raise RuntimeError("Source file changed: " + path)
                gpu_check()
                fit = begin(
                    "fit", job.pair_id, pair_root / "fit_attempts" / uuid.uuid4().hex
                )
                status("fitting", pair_id=job.pair_id)
                clock = time.perf_counter()
                try:
                    engine = factory_function(job.payload, context)
                except BaseException as error:
                    if getattr(error, "native_timing", None) is not None:
                        end(fit, error.native_timing, time.perf_counter() - clock)
                    raise
                end(fit, getattr(engine, "fit_timing", {}), time.perf_counter() - clock)
                for query_job in queries:
                    if stop.is_set() or _paused(config, output):
                        stop.set()
                        break
                    import psutil

                    if (
                        psutil.virtual_memory().available / 2**30
                        < config.min_available_ram_gib
                    ):
                        status("paused_low_memory")
                        events.put(("paused", {"reason": "low_RAM"}))
                        stop.set()
                        break
                    gpu_check()
                    query_root = pair_root / "queries" / query_job.query_id
                    attempt = begin(
                        "query",
                        job.pair_id,
                        query_root / "attempts" / uuid.uuid4().hex,
                        query_job.query_id,
                    )
                    status(
                        "generating", pair_id=job.pair_id, query_id=query_job.query_id
                    )
                    clock = time.perf_counter()
                    try:
                        prediction = engine.predict(query_job.payload)
                    except BaseException as error:
                        if getattr(error, "native_timing", None) is not None:
                            end(
                                attempt,
                                error.native_timing,
                                time.perf_counter() - clock,
                            )
                        raise
                    timing = _timing(prediction.timing)
                    end(attempt, timing, time.perf_counter() - clock)
                    directory = Path(attempt["directory"])
                    prediction_file = save_arrays(
                        directory / "prediction.npz",
                        prediction.arrays,
                        compress=config.compress_outputs,
                    )
                    audit_path = directory / "audit.json"
                    atomic_json(audit_path, prediction.audit)
                    audit_file = {
                        "path": str(audit_path.resolve()),
                        "bytes": audit_path.stat().st_size,
                        "sha256": file_sha256(audit_path),
                    }
                    receipt = {
                        "status": "complete",
                        "scope_sha256": scope["sha256"],
                        "pair_id": job.pair_id,
                        "query_id": query_job.query_id,
                        "query_sha256": content_fingerprint(query_job.payload),
                        "attempt_id": attempt["attempt_id"],
                        "fit_attempt_id": fit["attempt_id"],
                        "files": [prediction_file, audit_file],
                        "timing": timing,
                        "worker": owner,
                        "utc": utc_now(),
                    }
                    atomic_json(query_root / "receipt.json", receipt)
                    events.put(("committed", receipt))
                    del prediction
                    status(
                        "committed", pair_id=job.pair_id, query_id=query_job.query_id
                    )
                engine.close()
                engine = None
            status("pair_finished", pair_id=job.pair_id)
        status("stopped" if stop.is_set() or _paused(config, output) else "finished")
    except BaseException as error:
        stop.set()
        failure = {
            "worker": context.worker_id,
            "owner": owner,
            "utc": utc_now(),
            "error": repr(error),
            "traceback": traceback.format_exc(),
        }
        _progress(progress.with_name("failure.json"), failure)
        events.put(("failed", failure))
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        events.put(("exited", {"worker": context.worker_id, "owner": owner}))


def run_pair_jobs(
    jobs, *, output_dir, config=None, code_files=(),
    engine_factory="stmls.api:_runtime_engine_factory",
):
    """Spawn persistent workers; each worker fits a source pair only once.

    engine_factory is an importable module:callable taking (pair payload,
    WorkerContext). Its engine exposes fit_timing, predict(query), and close().
    Predictions expose arrays, timing and audit. Large inputs should be file
    references listed explicitly in PairJob.source_files.
    """
    started = time.perf_counter()
    config = config or RuntimeConfig()
    jobs = list(jobs)
    seen = set()
    for job in jobs:
        if not isinstance(job, PairJob) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", job.pair_id
        ):
            raise ValueError("Invalid path-safe PairJob ID")
        if job.pair_id in seen or not job.queries:
            raise ValueError("Pair IDs must be unique and have queries")
        seen.add(job.pair_id)
        local = set()
        for query_job in job.queries:
            if (
                not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", query_job.query_id
                )
                or query_job.query_id in local
            ):
                raise ValueError("Query IDs must be path-safe and unique per pair")
            local.add(query_job.query_id)
    if not jobs:
        raise ValueError("No source pairs supplied")
    output = validate_output_directory(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if _paused(config, output):
        return {
            "status": "paused",
            "workers_started": 0,
            "reason": "pause requested before execution",
        }
    factory = _factory_name(engine_factory)
    expected = sum(len(job.queries) for job in jobs)
    with OwnershipLock(output / "coordinator.lock"):
        for path in (output / "pairs").glob("*/owner.lock"):
            if owner_is_alive(read_json(path)):
                raise OwnershipError("A previous worker still owns " + str(path))
        scope_path = output / "run_scope.json"
        if not scope_path.exists() and any(
            p.name != "coordinator.lock" for p in output.iterdir()
        ):
            raise FileExistsError(
                "Unscoped nonempty output directory; choose a new one"
            )
        previous = read_json(scope_path) if scope_path.exists() else None
        if previous is not None and not config.resume:
            raise FileExistsError("Resume disabled; choose a new output directory")
        device = (
            previous["scope"]["numeric_resources"]["device"]
            if config.device == "auto" and previous
            else "cpu"
            if config.device == "cpu"
            else "cuda"
            if config.device == "cuda" or gpu_memory(config.gpu_index) is not None
            else "cpu"
        )
        scope = _scope(jobs, factory, config, device, code_files)
        if previous is not None and previous["sha256"] != scope["sha256"]:
            raise RuntimeError(
                "Scientific scope, dependencies or numeric execution changed"
            )
        if previous is None:
            atomic_json(scope_path, scope)
        completed, attempts = _adopt(output, jobs, scope["sha256"]), _attempts(output)
        pending = [
            (
                job,
                [
                    q
                    for q in job.queries
                    if job.pair_id + "/" + q.query_id not in completed
                ],
            )
            for job in jobs
        ]
        pending = [(job, queries) for job, queries in pending if queries]
        if not pending:
            result = _summary(
                completed, attempts, expected, started, {}, "complete", []
            )
            result["workers_started"] = 0
            _progress(output / "aggregate.json", result)
            return result
        effective = dataclasses.replace(config, device=device)
        plan = plan_resources(effective, len(pending)).to_dict()
        atomic_json(
            output / ("execution." + uuid.uuid4().hex + ".json"),
            {"utc": utc_now(), "resources": plan, "config": dataclasses.asdict(config)},
        )
        context = mp.get_context("spawn")
        tasks, events = context.Queue(), context.Queue()
        gate, stop = context.Event(), context.Event()
        cohort = context.Array("i", plan["workers"] + 1)
        # Include the coordinator because CV may have initialized CUDA here.
        cohort[plan["workers"]] = os.getpid()
        for item in pending:
            tasks.put(item)
        for _ in range(plan["workers"]):
            tasks.put(None)
        processes, errors = [], []
        lease = (
            OwnershipLock(gpu_lease_path(config.gpu_index))
            if device == "cuda"
            else None
        )
        if lease is not None:
            lease.__enter__()
        interrupted = False

        def consume(kind, value):
            if kind == "attempt":
                attempts[value["attempt_id"]] = value
            elif kind == "committed":
                completed[value["pair_id"] + "/" + value["query_id"]] = value
            elif kind == "failed":
                errors.append(value)
                stop.set()
            elif kind == "paused":
                stop.set()

        try:
            if device == "cuda" and config.external_gpu_policy == "forbid":
                require_gpu_cohort([os.getpid()], config.gpu_index)
            for index in range(plan["workers"]):
                process = context.Process(
                    target=_worker,
                    name=f"stmls-worker-{index:02d}",
                    args=(
                        index,
                        tasks,
                        events,
                        gate,
                        stop,
                        cohort,
                        factory,
                        effective,
                        plan,
                        str(output),
                        scope,
                    ),
                )
                process.start()
                processes.append(process)
                cohort[index] = process.pid
            gate.set()
            while any(p.is_alive() for p in processes):
                if _paused(config, output):
                    stop.set()
                changed = False
                try:
                    kind, value = events.get(timeout=config.progress_interval_seconds)
                    consume(kind, value)
                    changed = True
                except queue.Empty:
                    pass
                if changed:
                    _progress(
                        output / "aggregate.json",
                        _summary(
                            completed,
                            attempts,
                            expected,
                            started,
                            plan,
                            "running",
                            errors,
                        ),
                    )
            for process in processes:
                process.join()
            while True:
                try:
                    consume(*events.get_nowait())
                except queue.Empty:
                    break
            errors.extend(
                {"pid": p.pid, "exitcode": p.exitcode} for p in processes if p.exitcode
            )
        except BaseException:
            interrupted = True
            stop.set()
            raise
        finally:
            gate.set()
            if interrupted or any(p.is_alive() for p in processes):
                stop.set()
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                for process in processes:
                    process.join()
            if lease is not None:
                lease.__exit__(None, None, None)
            # A pause can leave queued source payloads unread. Joining that
            # queue's feeder at interpreter exit would otherwise hang.
            tasks.cancel_join_thread()
            tasks.close()
            events.close()
            if interrupted:
                attempts.update(_attempts(output))
                _progress(
                    output / "aggregate.json",
                    _summary(
                        completed,
                        attempts,
                        expected,
                        started,
                        plan,
                        "interrupted",
                        errors,
                    ),
                )
        if errors:
            # A killed child may have committed its immutable clock before its
            # event reached the parent. Recover ledger records once on error.
            attempts.update(_attempts(output))
        status = (
            "failed"
            if errors
            else "complete"
            if len(completed) == expected
            else "paused"
            if stop.is_set() or _paused(config, output)
            else "incomplete"
        )
        result = _summary(completed, attempts, expected, started, plan, status, errors)
        result.update(workers_started=len(processes), all_workers_exited=True)
        _progress(output / "aggregate.json", result)
        if status in ("failed", "incomplete"):
            raise PairExecutionError("Source-pair execution did not complete", result)
        return result
