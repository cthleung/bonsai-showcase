"""Small process helpers: is a pid still the same process, and stop it.

A pid alone isn't enough, because Windows and Unix both reuse pids. Each process is identified by
(pid, start token), where the start token is its creation time (Windows: GetProcessTimes; elsewhere:
`ps -o lstart=`). A process counts as alive only when both match, and nothing is ever killed
without that check.
"""
from __future__ import annotations

import os
import subprocess
import sys


def start_token(pid: int) -> str | None:
    """Return the process's creation time as a string, or None when no such process is running."""
    if pid <= 0:
        return None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetProcessTimes.argtypes = ([wintypes.HANDLE]
                                             + [ctypes.POINTER(wintypes.FILETIME)] * 4)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            code = wintypes.DWORD()
            # 259 is STILL_ACTIVE.
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
                return None
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel32.GetProcessTimes(handle,
                                            *[ctypes.byref(filetime) for filetime in times]):
                return None
            created = times[0]
            return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
        finally:
            kernel32.CloseHandle(handle)
    result = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True)
    return result.stdout.strip() or None


def alive(pid: int, token: str | None) -> bool:
    """Say whether `pid` is running and is the same process that had `token`."""
    return token is not None and start_token(pid) == token


def kill(pid: int, token: str | None) -> bool:
    """Stop the process if it's still the one with `token`, and say whether it was stopped."""
    if not alive(pid, token):
        return False
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
    else:
        os.kill(pid, 15)
    import time
    for _ in range(40):
        if not alive(pid, token):
            return True
        time.sleep(0.25)
    if sys.platform != "win32":
        os.kill(pid, 9)
    return True


_this_process: list | None = None


def identify_this_process() -> list:
    """Return [pid, start token] for this process, worked out once per process."""
    global _this_process
    if _this_process is None or _this_process[0] != os.getpid():
        _this_process = [os.getpid(), start_token(os.getpid())]
    return list(_this_process)


_jobs: dict = {}   # The job object handle that ties each pid to this process.


def _win():
    """Return ctypes, kernel32 with the job object calls typed, and the extended limit structure."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        """Lay out JOBOBJECT_BASIC_LIMIT_INFORMATION."""

        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        """Lay out JOBOBJECT_EXTENDED_LIMIT_INFORMATION."""

        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                 wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    return ctypes, kernel32, Extended


def _kill_on_close(job, enabled: bool) -> bool:
    """Set or clear a job object's kill-on-close flag, and say whether Windows took it."""
    ctypes_module, kernel32, Extended = _win()
    info = Extended()
    # 0x2000 is JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
    info.BasicLimitInformation.LimitFlags = 0x2000 if enabled else 0
    # 9 is JobObjectExtendedLimitInformation.
    return bool(kernel32.SetInformationJobObject(job, 9, ctypes_module.byref(info),
                                                 ctypes_module.sizeof(info)))



def tie_to_me(pid: int) -> bool:
    """Tie a process to this one on Windows, so it dies with it, and say whether that worked.

    The process goes in a job object of its own that only this process holds, with
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, so Windows kills it even when this process is killed
    outright. Each process gets its own job, so untie() can let one go and keep the rest. Other
    systems have no such thing, so it returns False there and the caller's own cleanup is all
    there is.
    """
    if sys.platform != "win32" or pid <= 0:
        return False
    # An entry left for an earlier process with this pid (reused) isn't a tie to this one.
    untie(pid)
    _, kernel32, _ = _win()
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return False
    handle = None
    try:
        if not _kill_on_close(job, True):
            return False
        # 0x0100 | 0x0001 is PROCESS_SET_QUOTA | PROCESS_TERMINATE.
        handle = kernel32.OpenProcess(0x0100 | 0x0001, False, pid)
        if not handle or not kernel32.AssignProcessToJobObject(job, handle):
            return False
        _jobs[pid], job = job, None
        return True
    finally:
        if handle:
            kernel32.CloseHandle(handle)
        if job:
            kernel32.CloseHandle(job)


def untie(pid: int | None = None) -> bool:
    """Let a process tie_to_me() tied outlive this one after all, and say whether one was untied.

    It's for a server another run is using now: the job's kill flag is cleared and its handle
    closed. `pid=None` unties every one.
    """
    if sys.platform != "win32":
        return False
    _, kernel32, _ = _win()
    done = False
    for tied_pid in [pid] if pid is not None else list(_jobs):
        job = _jobs.pop(tied_pid, None)
        if job is None:
            continue
        _kill_on_close(job, False)
        kernel32.CloseHandle(job)
        done = True
    return done


def kill_tied(pid: int) -> bool:
    """Stop a process tie_to_me() tied, and everything it started, and say whether one was tied.

    It closes the job object's handle while the kill-on-close flag is still set, so Windows ends
    every process in the job, grandchildren whose parent already exited included. Other systems
    have no such thing, so it returns False there.
    """
    if sys.platform != "win32":
        return False
    job = _jobs.pop(pid, None)
    if job is None:
        return False
    _, kernel32, _ = _win()
    kernel32.CloseHandle(job)
    return True
