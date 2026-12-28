"""Parse bytes in a time-limited interpreter with a clean environment and temporary cwd."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from app.vault.extract import Extraction, ExtractionError

MEMORY_BYTES = 768 * 1024**2
CPU_SECONDS = 40


def _limit_windows_parser():
    """Attach only the disposable parser to a private job before reading any bytes."""
    import ctypes as ct
    from ctypes import wintypes as wt

    class BasicLimits(ct.Structure):
        _fields_ = [
            ("process_time", ct.c_int64),
            ("job_time", ct.c_int64),
            ("flags", wt.DWORD),
            ("working_min", ct.c_size_t),
            ("working_max", ct.c_size_t),
            ("active", wt.DWORD),
            ("affinity", ct.c_size_t),
            ("priority", wt.DWORD),
            ("scheduling", wt.DWORD),
        ]

    class ExtendedLimits(ct.Structure):
        _fields_ = [
            ("basic", BasicLimits),
            ("io_counters", ct.c_uint64 * 6),
            ("process_memory", ct.c_size_t),
            ("job_memory", ct.c_size_t),
            ("peak_process", ct.c_size_t),
            ("peak_job", ct.c_size_t),
        ]

    api = ct.WinDLL("kernel32", use_last_error=True)

    def bind(name, result, *args):
        fn = getattr(api, name)
        fn.argtypes = args
        fn.restype = result
        return fn

    create = bind("CreateJobObjectW", wt.HANDLE, ct.c_void_p, wt.LPCWSTR)
    current = bind("GetCurrentProcess", wt.HANDLE)
    attach = bind("AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
    configure = bind("SetInformationJobObject", wt.BOOL, wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD)
    limits = ExtendedLimits()
    limits.basic.flags = 0x100 | 0x02 | 0x08  # Process memory, user CPU time, active processes.
    limits.basic.active = 1
    limits.basic.process_time = CPU_SECONDS * 10_000_000
    limits.process_memory = MEMORY_BYTES
    # Keep the job handle alive for the lifetime of this short-lived child.
    job = create(None, None)
    if (
        not job
        or not configure(job, 9, ct.byref(limits), ct.sizeof(limits))
        or not attach(job, current())
    ):
        raise OSError("Parser limits unavailable")


def _run():
    def restrict(event, args):
        if event.startswith(("socket.", "subprocess.")) or event in {"os.system", "os.exec", "os.spawn"}:
            raise PermissionError("Parser cannot initiate connections or launch commands")

    sys.addaudithook(restrict)
    if os.name == "posix":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    elif os.name == "nt":
        try:
            _limit_windows_parser()
        except OSError:
            sys.stdout.buffer.write(b"parser_limits_unavailable")
            sys.exit(2)
    from app.vault.extract import extract

    try:
        result = extract(sys.argv[1], sys.stdin.buffer.read(), int(sys.argv[2]))
        sys.stdout.buffer.write(result.model_dump_json().encode())
    except ExtractionError as error:
        sys.stdout.buffer.write(str(error).encode())
        sys.exit(2)


def isolated_extract(kind: str, data: bytes, pages: int, timeout: float = 45) -> Extraction:
    root = Path(__file__).resolve().parents[2]
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "SystemRoot", "WINDIR", "PATH") if k in os.environ}
    command = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import sys;sys.path.insert(0,sys.argv.pop(1));from app.vault.parser_process import _run;_run()",
        str(root),
        kind,
        str(pages),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = subprocess.run(
                command,
                input=data,
                cwd=tmp,
                env={**env, "TEMP": tmp, "TMP": tmp},
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise ExtractionError("parser_timeout") from None
    if result.returncode == 2 and result.stdout in {
        b"parser_limits_unavailable",
        b"page_limit",
        b"no_extractable_text",
        b"needs_ocr",
        b"encrypted_pdf",
        b"invalid_document",
        b"extraction_limit",
        b"invalid_text",
        b"unsupported_format",
        b"table_limit",
    }:
        raise ExtractionError(result.stdout.decode())
    if result.returncode:
        raise ExtractionError("parser_failed")
    return Extraction.model_validate_json(result.stdout)
