"""Small OpenCL 1.2 backend. One work group reduces one dot product."""
import ctypes as c
from ctypes.util import find_library
import os

import numpy as np

P, U, Z, L, I = c.c_void_p, c.c_uint, c.c_size_t, c.c_uint64, c.c_int
SOURCE = b"""
__kernel void project(__global const float *w, __global const float *x,
                      __global float *y, int width, int rows) {
    int j=get_local_id(0), r=get_group_id(0), b=get_group_id(1);
    __local float part[64];
    float s=0;
    for(int k=j;k<width;k+=64) s+=w[r*width+k]*x[b*width+k];
    part[j]=s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int step=32;step>0;step/=2){
        if(j<step) part[j]+=part[j+step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!j) y[b*rows+r]=part[0];
}
"""


def check(code):
    if code:
        raise RuntimeError(f"OpenCL error {code}")


class GPU:
    def __init__(self):
        self.objects = []
        self.lib = c.WinDLL("OpenCL.dll") if os.name == "nt" else c.CDLL(find_library("OpenCL") or "libOpenCL.so.1")
        declarations = {
            "GetPlatformIDs": (I,U,P,P), "GetDeviceIDs": (I,P,L,U,P,P),
            "GetDeviceInfo": (I,P,U,Z,P,P), "CreateContext": (P,P,U,P,P,P,P),
            "CreateCommandQueue": (P,P,P,L,P), "CreateProgramWithSource": (P,P,U,P,P,P),
            "BuildProgram": (I,P,U,P,P,P,P), "CreateKernel": (P,P,c.c_char_p,P),
            "CreateBuffer": (P,P,L,Z,P,P), "SetKernelArg": (I,P,U,Z,P),
            "EnqueueNDRangeKernel": (I,P,P,U,P,P,P,U,P,P),
            "EnqueueReadBuffer": (I,P,P,U,Z,Z,P,U,P,P)
        }
        for name, types in declarations.items():
            fn = getattr(self.lib, "cl"+name)
            fn.restype, fn.argtypes = types[0], list(types[1:])
            setattr(self, name, fn)
        platforms, device, count = (P*16)(), P(), U()
        check(self.GetPlatformIDs(16, platforms, c.byref(count)))
        for platform in platforms[:count.value]:
            if self.GetDeviceIDs(platform, 4, 1, c.byref(device), None) == 0:
                break
        else:
            raise RuntimeError("No OpenCL GPU")
        name = c.create_string_buffer(512)
        check(self.GetDeviceInfo(device, 0x102b, 512, name, None))
        self.name = name.value.decode(errors="replace")
        try:
            self.ctx = self.create("Context", None, 1, c.byref(device), None, None)
            self.queue = self.create("CommandQueue", self.ctx, device, 0)
            program = self.create("ProgramWithSource", self.ctx, 1, c.byref(c.c_char_p(SOURCE)), None)
            check(self.BuildProgram(program, 1, c.byref(device), None, None, None))
            self.kernel = self.create("Kernel", program, b"project")
        except Exception:
            self.close()
            raise

    def create(self, name, *args):
        err = I()
        handle = getattr(self, "Create"+name)(*args, c.byref(err))
        check(err.value)
        if name != "Buffer":
            self.objects.append((name.split("With")[0], handle))
        return handle

    def upload(self, data):
        return self.create("Buffer", self.ctx, 4 | 32, data.nbytes, data.ctypes.data)

    def release(self, handle):
        self.lib.clReleaseMemObject(P(handle))

    def dot(self, weight, x, rows):
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty((len(x), rows), np.float32)
        inp = self.upload(x)
        dest = None
        try:
            dest = self.create("Buffer", self.ctx, 2, out.nbytes, None)
            args = (P(weight), P(inp), P(dest), I(x.shape[1]), I(rows))
            for i, arg in enumerate(args):
                check(self.SetKernelArg(self.kernel, i, c.sizeof(arg), c.byref(arg)))
            check(self.EnqueueNDRangeKernel(self.queue, self.kernel, 2, None,
                  (Z*2)(rows*64, len(x)), (Z*2)(64,1), 0, None, None))
            check(self.EnqueueReadBuffer(self.queue, dest, 1, 0, out.nbytes, out.ctypes.data, 0, None, None))
            return out
        finally:
            self.release(inp)
            if dest:
                self.release(dest)

    def close(self):
        while self.objects:
            name, handle = self.objects.pop()
            getattr(self.lib, "clRelease"+name)(P(handle))
