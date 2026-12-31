"""Check projection probe extraction against the checkout without CUDA or a split."""
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
q = runpy.run_path(str(HERE / "warp-quick.py"))
files = q["snapshot"](HERE.parents[2])
TIN = "tin90K<false,2,tin90::Params,true>"
GOUT = "goutTrans3F16K<gout90::ParamsTE,true,true,false,true,true,true,true,true>"
E8 = "atomAttentionWg90E8K<6,false,true>"


class ProjectionProbes(unittest.TestCase):
    def test_live_specializations(self):
        jobs = q["probe_jobs"](files, [TIN, GOUT, E8])
        self.assertEqual(set(jobs), {TIN, GOUT, E8})
        self.assertEqual(jobs[E8], q["probe_jobs"](files, [E8])[E8])
        for label, ns, param in ((TIN, "tin90", "Params"), (GOUT, "gout90", "ParamsTE")):
            with self.subTest(label=label):
                code, tag = jobs[label]
                name = label.replace(",", ", ")
                inst = f"template __global__ void {ns}::{name}(const __grid_constant__ {ns}::{param});"
                self.assertEqual(code.count(inst), 1)
                self.assertEqual(code.count("template __global__ void "), 1)
                body = q["kernel"](files[f"af3/src/{ns}.cuh"].decode(), label.split("<")[0])
                self.assertEqual(bool(tag), label == GOUT)
                if tag:
                    body = body.replace("&fl90::LF_FL_PVOVF", "qb_ptr.flag")
                self.assertEqual(code.count(body), 1, "Missing kernel body")

    def test_split_declarations(self):
        jobs = q["probe_jobs"](files, [TIN, GOUT])
        kern = files["af3/src/kern_dev.cuh"].decode()
        gout = files["af3/src/gout90_dev.cuh"].decode()
        for label in (TIN, GOUT):
            code = jobs[label][0]
            self.assertEqual(code.count(q["block"](kern, "constexpr float LOG2E", ";")), 1)
            self.assertIn("namespace tr90 {", code)
            self.assertIn("namespace gin90 {", code)
            for helper in ("float lnR(", "float lnM(", "uint32_t lnQ16("):
                decl = q["block"](kern, "template <bool ON>\n__device__ __forceinline__ " + helper, "\n}")
                self.assertEqual(code.count(decl), 1, (label, helper))
        ptr = q["block"](kern, "__device__ __forceinline__ uint32_t pTrim16FxC(", "\n}")
        self.assertEqual(jobs[TIN][0].count(ptr), 1)
        self.assertIn("void pfTmaps(", jobs[TIN][0])
        for struct in ("struct ParamsT {", "struct ParamsTE : ParamsT {", "struct LayT3 {"):
            self.assertEqual(jobs[GOUT][0].count(q["block"](gout, struct)), 1, struct)

    def test_ambiguous_namespace(self):
        path = "af3/src/gout90_dev.cuh"
        changed = files[path] + b"\nnamespace gout90 {}\n"
        with self.assertRaisesRegex(ValueError, "Unexpected namespace"):
            q["probe_jobs"]({**files, path: changed}, [TIN, GOUT])

    def test_unexpected_kernel(self):
        path = "af3/src/gin90_dev.cuh"
        start = b"namespace gin90 {"
        changed = files[path].replace(start, start + b"\n__global__ void extra() {}", 1)
        with self.assertRaisesRegex(ValueError, "Unexpected kernel"):
            q["probe_jobs"]({**files, path: changed}, [TIN])

    def test_trim_edit(self):
        path = "af3/src/kern_dev.cuh"
        marker = b"#define AF3_LNTRIM16_T "
        edit = marker + b"/* probe edit */ "
        changed = files[path].replace(marker, edit, 1)
        self.assertNotEqual(changed, files[path])
        jobs = q["probe_jobs"]({**files, path: changed}, [TIN, GOUT])
        for label in (TIN, GOUT):
            self.assertEqual(jobs[label][0].count(edit.decode()), 1, label)


if __name__ == "__main__":
    unittest.main()
