"""Isolated C388 comparison. Requires an H100 SXM and CUDA 13.2, no model files."""
import ctypes as ct
import csv
import contextlib
import sys

from build import build


def call(name, *args):
    rc = getattr(cuda, "cu" + name)(*args)
    if rc:
        raise RuntimeError(name, rc)


def handle(name, *args):
    out = ct.c_void_p()
    call(name, ct.byref(out), *args)
    return out


def arguments(args):
    return (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))


def measure(n, rows, count, separate=False):
    sp = (rows + 127) // 128 * 128
    ld = (n + 7) // 8 * 8
    buffers = []

    def alloc(size, poison=0x5A):
        p = handle("MemAlloc_v2", ct.c_size_t(size + 512))
        buffers.append(p)
        call("MemsetD8_v2", p, poison, ct.c_size_t(size + 512))
        return p

    def rand(size, dtype=0):
        p = alloc(size * (2 if dtype == 1 else 4))
        args = [p, ct.c_int(size), ct.c_int(dtype), ct.c_int(len(buffers) + rows + n)]
        call("LaunchKernel", fill, (size + 255) // 256, 1, 1, 256, 1, 1, 0, None, arguments(args), None)
        return p

    msa = rand(n * rows * 64)
    ns, no, ns1, no1 = [rand(64) for _ in range(4)]
    wl, wr, wv, wg = [rand(size, 1) for size in (2048, 2048, 4096, 4096)]
    mask = rand(n * rows, 2)
    sizes = [ld * sp * 32, n * sp * 32, ld * rows * 128, n * rows * 128]
    ref = [alloc(size) for size in sizes]
    test = [alloc(size, 0xB4) for size in sizes]
    ln = alloc(n * rows * 128)

    def kernel(fn, grid_y, smem, args):
        table = arguments(args)

        # Keep the arguments alive as long as the pointer table.
        def launch(keep=args):
            call("LaunchKernel", fn, ld // 4, grid_y, 1, 128, 1, 1, smem, None, table, None)

        return launch

    def common(out):
        return [msa, ns, no, wl, wr, mask, *out[:2], ct.c_int(rows), ct.c_int(sp),
                ct.c_int(n), ct.c_int(ld), ct.c_float(0.5), ct.c_float(0.125)]

    stock = [kernel(op, sp // 128, 30720, common(ref) + [ln, ns1, no1]),
             kernel(vg, (rows + 63) // 64, 46080,
                    [ln, wv, wg, *ref[2:], ct.c_int(rows), ct.c_int(n), ct.c_int(ld)])]
    fused = [kernel(joint, sp // 128, 56320, common(test) + [wv, wg, *test[2:], ns1, no1])]

    def check():
        for name, size, a, b in zip(("L", "R", "V", "gate"), sizes, ref, test):
            def copy(p, tag):
                host = ct.create_string_buffer(size + 512)
                call("MemcpyDtoH_v2", host, p, ct.c_size_t(size + 512))
                assert host[size:] == bytes([tag]) * 512, ("overrun", name)
                return host[:size]

            left, right = copy(a, 0x5A), copy(b, 0xB4)
            assert left == right, ("mismatch", n, rows, name)
            assert left.count(b"\x00") != size
            del left, right

    for run in stock + fused:
        run()
    check()
    if separate:
        noise = alloc(192 << 20)

    def timed(stages):
        total = 0.0
        repeats = 1 if separate else 4
        for group in ([[fn] for fn in stages] if separate else [stages]):
            if separate:
                call("MemsetD8Async", noise, 73, ct.c_size_t(192 << 20), None)
            call("EventRecord", start, None)
            for _ in range(repeats):
                for run in group:
                    run()
            call("EventRecord", end, None)
            call("EventSynchronize", end)
            t = ct.c_float()
            call("EventElapsedTime", ct.byref(t), start, end)
            total += t.value * 1000 / repeats
        return total

    if count:
        for _ in range(2):
            timed(stock)
            timed(fused)
        result = []
        for i in range(count):
            if i % 2:
                b, a = timed(fused), timed(stock)
            else:
                a, b = timed(stock), timed(fused)
            result.append(("separated" if separate else "warm", n, rows, i, a, b))
        check()
        writer.writerows(result)
    print("exact", n, rows, count, file=sys.stderr)
    for p in buffers:
        call("MemFree_v2", p)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Checks require Python assertions")
    cuda = ct.CDLL("libcuda.so.1")
    call("Init", 0)
    ctx = handle("DevicePrimaryCtxRetain", 0)
    call("CtxSetCurrent", ctx)
    for key, expected in ((75, 9), (76, 0), (16, 132)):
        v = ct.c_int()
        call("DeviceGetAttribute", ct.byref(v), key, 0)
        assert v.value == expected, "Expected SM90 with 132 SMs"
    with contextlib.redirect_stdout(sys.stderr):
        mod = handle("ModuleLoadData", build())
    fill, op, vg, joint = [handle("ModuleGetFunction", mod, name)
                           for name in (b"testFill", b"inK8TiledTrans", b"vgToHeadsK", b"dualVG")]
    call("FuncSetAttribute", joint, 8, 56320)
    for fn, sm in ((op, 30720), (vg, 46080), (joint, 56320)):
        v = ct.c_int()
        call("OccupancyMaxActiveBlocksPerMultiprocessor", ct.byref(v), fn, 128, sm)
        print("active CTA cap", sm, v.value, file=sys.stderr)
    start, end = [handle("EventCreate", 0) for _ in range(2)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("mode", "n", "S", "pair", "stock_us", "joint_us"))
    for n, rows in ((201, 129), (397, 511), (1001, 257)):
        measure(n, rows, 0)
    for n in range(200, 1401, 200):
        measure(n, 1024, 24)
    for n in (400, 1000, 1400):
        measure(n, 512, 12)
    for n in (400, 1000, 1400):
        measure(n, 1024, 16, separate=True)
    for event in (start, end):
        call("EventDestroy_v2", event)
    call("ModuleUnload", mod)
    call("DevicePrimaryCtxRelease_v2", 0)
