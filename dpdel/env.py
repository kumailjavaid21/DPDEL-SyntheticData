"""Thread/priority guards. Call setup() BEFORE importing numpy/scipy/sklearn."""
import os

_VARS = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]


def limit_threads():
    for v in _VARS:
        os.environ[v] = "1"


def lower_priority():
    """BELOW_NORMAL (0x4000) on Windows. Returns the class actually set."""
    try:
        if os.name == "nt":
            import ctypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.SetPriorityClass.restype = ctypes.c_int
            k32.GetPriorityClass.argtypes = [ctypes.c_void_p]
            k32.GetPriorityClass.restype = ctypes.c_uint32
            h = k32.GetCurrentProcess()
            if not k32.SetPriorityClass(h, 0x00004000):
                raise OSError(ctypes.get_last_error())
            return hex(k32.GetPriorityClass(h))
        os.nice(10)
        return "nice+10"
    except Exception as e:  # pragma: no cover
        print(f"[env] priority lowering failed: {e}")
        return "FAILED"


def setup():
    limit_threads()
    return lower_priority()
