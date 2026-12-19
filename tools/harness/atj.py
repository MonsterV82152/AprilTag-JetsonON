"""ctypes wrapper for the atj detector plugin contract (include/atj/atj.h)."""
import ctypes as C

import numpy as np


class Detection(C.Structure):
    _fields_ = [
        ("id", C.c_int16),
        ("corners", C.c_float * 8),
        ("decision_margin", C.c_float),
        ("hamming", C.c_uint8),
    ]


class Result(C.Structure):
    _fields_ = [
        ("dets", C.POINTER(Detection)),
        ("capacity", C.c_uint32),
        ("count", C.c_uint32),
    ]


class Frame(C.Structure):
    _fields_ = [
        ("frame_id", C.c_uint64),
        ("timestamp_ns", C.c_int64),
        ("width", C.c_uint16),
        ("height", C.c_uint16),
        ("gray", C.POINTER(C.c_uint8)),
    ]


class Config(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("max_detections", C.c_int)]


class Detector:
    def __init__(self, lib_path, max_detections=64):
        self.lib = C.CDLL(str(lib_path))
        self.lib.atj_create.restype = C.c_void_p
        self.lib.atj_create.argtypes = [C.POINTER(Config)]
        self.lib.atj_detect.restype = None
        self.lib.atj_detect.argtypes = [
            C.c_void_p,
            C.POINTER(Frame),
            C.POINTER(Result),
        ]
        self.lib.atj_destroy.restype = None
        self.lib.atj_destroy.argtypes = [C.c_void_p]
        cfg = Config(struct_size=C.sizeof(Config), max_detections=int(max_detections))
        self._handle = self.lib.atj_create(C.byref(cfg))
        if not self._handle:
            raise RuntimeError(f"atj_create failed for {lib_path}")
        self.max_detections = int(max_detections)
        self._buf = (Detection * self.max_detections)()

    def detect(self, gray, frame_id=0, timestamp_ns=0):
        gray = np.ascontiguousarray(gray, dtype=np.uint8)
        if gray.ndim != 2:
            raise ValueError("expected 2-D grayscale frame")
        h, w = gray.shape
        frame = Frame(
            int(frame_id),
            int(timestamp_ns),
            w,
            h,
            gray.ctypes.data_as(C.POINTER(C.c_uint8)),
        )
        res = Result(self._buf, self.max_detections, 0)
        self.lib.atj_detect(self._handle, C.byref(frame), C.byref(res))
        out = []
        for i in range(int(res.count)):
            d = self._buf[i]
            out.append(
                {
                    "id": int(d.id),
                    "corners": np.ctypeslib.as_array(d.corners)
                    .reshape(4, 2)
                    .astype(np.float32)
                    .copy(),
                    "decision_margin": float(d.decision_margin),
                    "hamming": int(d.hamming),
                }
            )
        return out

    def close(self):
        if getattr(self, "_handle", None):
            self.lib.atj_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
