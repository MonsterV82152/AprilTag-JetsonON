"""ctypes wrapper for the custom tag36h11 decoder (src/detector/custom)."""
import ctypes as C

import numpy as np


class DecodeResult(C.Structure):
    _fields_ = [
        ("ok", C.c_int),
        ("id", C.c_int),
        ("hamming", C.c_int),
        ("corner_shift", C.c_int),
        ("decision_margin", C.c_float),
    ]


class Decoder:
    def __init__(self, lib_path):
        self.lib = C.CDLL(str(lib_path))
        self.lib.atj_decode_tag.restype = C.c_int
        self.lib.atj_decode_tag.argtypes = [
            C.POINTER(C.c_uint8),
            C.c_int,
            C.c_int,
            C.POINTER(C.c_float),
            C.c_int,
            C.POINTER(DecodeResult),
        ]

    def decode(self, gray, corners, max_hamming=1):
        gray = np.ascontiguousarray(gray, dtype=np.uint8)
        if gray.ndim != 2:
            raise ValueError("expected 2-D grayscale frame")
        corners = np.ascontiguousarray(corners, dtype=np.float32).reshape(-1)
        if corners.size != 8:
            raise ValueError("corners must be 4x2")
        h, w = gray.shape
        out = DecodeResult()
        ok = self.lib.atj_decode_tag(
            gray.ctypes.data_as(C.POINTER(C.c_uint8)),
            w,
            h,
            corners.ctypes.data_as(C.POINTER(C.c_float)),
            int(max_hamming),
            C.byref(out),
        )
        return {
            "ok": bool(ok),
            "id": int(out.id),
            "hamming": int(out.hamming),
            "corner_shift": int(out.corner_shift),
            "decision_margin": float(out.decision_margin),
        }
