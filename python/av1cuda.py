"""ctypes binding over libav1cuda. Takes NumPy uint8 arrays (host memory).
Device-pointer input (CuPy/PyTorch via __cuda_array_interface__) lands with the
stage-2 API once frames can stay resident on the GPU."""
import ctypes as C, os, numpy as np

_lib = C.CDLL(os.environ.get("AV1CUDA_LIB", "libav1cuda.so"))

class _Cfg(C.Structure):
    _fields_ = [(n, C.c_int) for n in ("width", "height", "fps_num", "fps_den", "qindex", "use_cuda", "keyint", "me_range", "debug_random_mv", "bitrate", "disable_deblock", "disable_cdef", "disable_lr")]
class _Frame(C.Structure):
    _fields_ = [("plane", C.c_void_p * 3), ("stride", C.c_int * 3)]
class _Stats(C.Structure):          # must mirror av1c_stats in include/av1cuda.h field for field
    _fields_ = [("psnr_y", C.c_double), ("psnr_u", C.c_double), ("psnr_v", C.c_double), ("nonzero_coeffs", C.c_uint64),
                ("bytes", C.c_size_t), ("is_key", C.c_int), ("qindex", C.c_int), ("lf_level", C.c_int * 4), ("cdef", C.c_int * 5), ("lr", C.c_int * 5),
                ("inter_blocks", C.c_uint64), ("skip_blocks", C.c_uint64), ("newmv_blocks", C.c_uint64),
                ("nearest_blocks", C.c_uint64), ("zero_blocks", C.c_uint64), ("large_blocks", C.c_uint64),
                ("me_ms", C.c_double), ("enc_ms", C.c_double),
                ("backend", C.c_char_p)]

_lib.av1c_abi_size.restype = C.c_size_t
_lib.av1c_abi_size.argtypes = [C.c_int]
for _i, _t in enumerate((_Cfg, _Frame, _Stats)):          # fail loudly if the mirrors drift from the C header
    assert _lib.av1c_abi_size(_i) == C.sizeof(_t), f"ctypes layout of {_t.__name__} != C struct size"
_lib.av1c_create.restype = C.c_void_p
_lib.av1c_create.argtypes = [C.POINTER(_Cfg)]
_lib.av1c_destroy.argtypes = [C.c_void_p]
_lib.av1c_encode_frame.argtypes = [C.c_void_p, C.POINTER(_Frame), C.POINTER(_Stats)]
_lib.av1c_receive_packet.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t)]
_lib.av1c_free.argtypes = [C.c_void_p]
_lib.av1c_get_recon.restype = C.c_void_p
_lib.av1c_get_recon.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_int)]

class Encoder:
    def __init__(self, width, height, qindex=100, fps=(30, 1), cuda=True, keyint=0, me_range=16, bitrate=0, deblock=True, cdef=True, lr=True, random_mv=False):
        self._h = _lib.av1c_create(C.byref(_Cfg(width, height, fps[0], fps[1], qindex, int(cuda), keyint, me_range, int(random_mv), bitrate, int(not deblock), int(not cdef), int(not lr))))
        if not self._h: raise RuntimeError("encoder init failed")
        self.w, self.h = width, height

    def encode_frame(self, y, u, v):
        planes = [np.ascontiguousarray(p, dtype=np.uint8) for p in (y, u, v)]
        f = _Frame()
        for i, p in enumerate(planes):
            f.plane[i] = p.ctypes.data; f.stride[i] = p.shape[1]
        s = _Stats()
        r = _lib.av1c_encode_frame(self._h, C.byref(f), C.byref(s))
        if r: raise RuntimeError(f"av1c_encode_frame failed: {r}")
        d, n = C.c_void_p(), C.c_size_t()
        if _lib.av1c_receive_packet(self._h, C.byref(d), C.byref(n)): raise RuntimeError("no packet")
        data = C.string_at(d.value, n.value); _lib.av1c_free(d)
        return {"psnr_y": s.psnr_y, "psnr_u": s.psnr_u, "psnr_v": s.psnr_v, "nonzero": s.nonzero_coeffs, "backend": s.backend.decode(),
                "key": bool(s.is_key), "qindex": s.qindex, "inter_blocks": s.inter_blocks, "me_ms": s.me_ms, "enc_ms": s.enc_ms, "packet": data}

    def recon(self):
        """Encoder-side reconstruction of the last frame as (Y, U, V) uint8 arrays cropped to the picture size."""
        out = []
        for p in range(3):
            st = C.c_int(); ptr = _lib.av1c_get_recon(self._h, p, C.byref(st))
            pw, ph = (self.w, self.h) if p == 0 else ((self.w + 1) // 2, (self.h + 1) // 2)
            buf = np.frombuffer(C.string_at(ptr, st.value * ph), np.uint8).reshape(ph, st.value)
            out.append(buf[:, :pw].copy())
        return out

    def close(self):
        if self._h: _lib.av1c_destroy(self._h); self._h = None
    __del__ = close
