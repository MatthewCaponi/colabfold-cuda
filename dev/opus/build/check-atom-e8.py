"""Check native E8 probe extraction against the checkout without CUDA or a split."""
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
q = runpy.run_path(str(HERE / "warp-quick.py"))
files = q["snapshot"](HERE.parents[2])
atom = "af3/src/atom.cuh"
kernel = "atomAttentionWg90E8K"


class AtomE8(unittest.TestCase):
    def test_both_orders(self):
        labels = [f"{kernel}<6,{order}{kda}>" for order in ("true", "false") for kda in ("", ",true", ",false")]
        h2 = "atomAttentionMMA1WH2<32,128,false>"
        jobs = q["probe_jobs"](files, labels + [kernel + "<6, true>", kernel + "<6, false, true>", h2])
        self.assertEqual(set(jobs), {*labels, h2})
        self.assertNotIn(kernel, jobs[h2][0])
        for label in labels:
            code, tag = jobs[label]
            self.assertFalse(tag)
            self.assertIn("atomicExch(&fl90::LF_FL_PVOVF,", code)
            self.assertNotIn("qb_ptr", code)
            self.assertNotIn("atomAttentionWg90K(", code)
            self.assertNotIn("atomAttentionWg90E8Dec16K", code)
            self.assertEqual(code.count("template __global__ void "), 1)
            name = label.replace(",", ", ")
            self.assertIn(f"atomwg::{name}(const __grid_constant__ atomwg::ParamsE8);", code)

    def test_body_edit(self):
        label = kernel + "<6,true,true>"
        marker = b"  if constexpr (KDA) {"
        changed = files[atom].replace(marker, b"  // probe edit\n" + marker, 1)
        code, _ = q["probe_jobs"]({**files, atom: changed}, [label])[label]
        self.assertEqual(code.count("// probe edit"), 1)

    def test_reject_new_specializations(self):
        for args in ("<6>", "<5,true>", "<6,1>", "<5,true,false>", "<6,false,1>", "<6,false,true,false>"):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "Native E8"):
                q["probe_jobs"](files, [kernel + args])

    def test_reject_defaulted_toggle(self):
        marker = b"bool KDA = false>"
        for replacement in (b"bool KDA = true>", b"bool KDA = false, bool VT_ONLY = false>"):
            changed = files[atom].replace(marker, replacement, 1)
            self.assertNotEqual(changed, files[atom])
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, "full split"):
                q["probe_jobs"]({**files, atom: changed}, [kernel + "<6,true>"])

    def test_reject_extra_kernel(self):
        changed = files[atom].replace(b"namespace atomwg {", b"namespace atomwg {\n__global__ void extra() {}", 1)
        with self.assertRaisesRegex(ValueError, "Unexpected kernel"):
            q["atom_e8_probe"]({**files, atom: changed})


if __name__ == "__main__":
    unittest.main()
