#!/usr/bin/env python3
"""Check actual launcher extraction and cache handling with no CUDA tools or split."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import os
import re
import runpy
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent


class FlashLaunchers(unittest.TestCase):
    def test_short_bias_callers(self):
        launcher = runpy.run_path(str(HERE / "warp-quick.py"))["FLASH_LAUNCHER"]
        for last in (16, 32, 48, 64):
            suffix = f"ILi{last}EEEvRKNS_6ParamsEj"
            for name in ("12shortBias200", "14shortBias200_8"):
                with self.subTest(name=name, last=last):
                    self.assertRegex("_ZN4fl90" + name + suffix, launcher)
            self.assertNotRegex("_ZN4fl9014shortBias200_9" + suffix, launcher)
            self.assertNotRegex("_ZN4fl9012shortBias200_8" + suffix, launcher)


class Fp8Launchers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = runpy.run_path(str(HERE / "warp-quick.py"))
        cls.files = cls.q["snapshot"](HERE.parents[2])

    def test_denoise_trim_probe(self):
        labels = ["fp8ZeroYTileK<2,96,5,768>", "f16ZeroY2WgN96K<6,768,true,6>"]
        jobs = self.q["probe_jobs"](self.files, labels)
        for label in labels:
            with self.subTest(label=label):
                code, _ = jobs[label]
                self.assertEqual(code.count("struct DTrim16 {"), 1)
                self.assertLess(code.index("struct DTrim16 {"), code.index("const DTrim16 "))

    def test_zy8_policy(self):
        dispatch = self.q["stage_dispatch"]
        host, split = dispatch(self.files, "zy8")
        key = "af3/src/denoisegemm90.cuh"
        source = self.files[key]
        code = re.sub(r"//[^\n]*", "", host)
        for width in ("96", "128"):
            name = "zy8N" + width
            if width == "128" and b"zy8N128(int M)" not in source:
                continue
            self.assertIn("warp_stage_" + name + "(int M)", code)
            self.assertEqual(code.count("warp_stage_" + name + "(M)"), 2)
            self.assertNotRegex(code, r"\b" + name + r"\(")
            # A selector edit changes the generated unit but can reuse the same split.
            flag = b"AF3_ZY8_N" + width.encode()
            edited = source.replace(flag, b"TEST_" + flag)
            other, signature = dispatch({**self.files, key: edited}, "zy8")
            self.assertNotEqual(host, other)
            self.assertEqual(split, signature)
        anchor = b"inline void runFp8OutZy("
        for extra in (b"int extra;\n", b"inline int zy8N96(int M) {\n  return 0;\n}\n"):
            with self.assertRaises(ValueError):
                dispatch({**self.files, key: source.replace(anchor, extra + anchor)}, "zy8")

    def test_up_cluster_helper(self):
        src = self.q["get"](self.files, "upswiglu90")
        extract = self.q["up_cluster_helper"]
        if "upPdlLaunchCl2D" not in src:
            self.assertEqual(extract(src), "")
            return
        start = "template <typename F, typename... A>\ninline void upPdlLaunchCl2D("
        helper = self.q["block"](src, start, "\n}")
        host, _ = self.q["stage_dispatch"](self.files, "up8")
        cold, active = self.q["split"](self.files)
        lifted = self.q["upsplit"](self.files, cold, active)
        for unit in (host, lifted):
            self.assertEqual(unit.count(helper), 1)
            self.assertLess(unit.index(helper), unit.index("void launchCtE8("))
            self.assertIn("upPdlLaunchCl2D(", unit.split("void launchCtE8(", 1)[1])
        for broken in (src.replace(helper, ""), src + helper):
            with self.assertRaisesRegex(ValueError, "upPdlLaunchCl2D"):
                extract(broken)

    def test_up_wres_stubs(self):
        host, _ = self.q["stage_dispatch"](self.files, "up8")
        cold, active = self.q["split"](self.files)
        lifted = self.q["upsplit"](self.files, cold, active)
        src = self.q["get"](self.files, "upswiglu90")
        signature = r"template <bool HACC8 = false[^\n]*>\n__global__[^\n]*\nupSwigluE8WResK\("
        template = re.search(signature, src)
        self.assertIsNotNone(template)
        for unit in (host, lifted):
            self.assertIn(template[0], unit)
        calls = set(re.findall(r"upSwigluE8WResK<([^>]+)>", host))
        driver = cold["af3/src/af3.cu"].decode()
        stubs = re.findall(r"template __global__ void upsw90::upSwigluE8WResK<([^>]+)>", driver)
        self.assertTrue(calls)
        self.assertCountEqual(stubs, calls)
        with self.assertRaises(ValueError):
            self.q["up_wres"](src.replace("upSwigluE8WResK<true", "upSwigluE8WResK<unknown", 1))


class LauncherCache(unittest.TestCase):
    def test_all_routes(self):
        main = runpy.run_path(str(HERE / "check-launchers.py"))["main"]
        q = runpy.run_path(str(HERE / "warp-quick.py"))
        src = HERE.parents[2]
        files = q["snapshot"](src)
        moved = q.get("moved_to_tu", lambda *_: None)
        routes = [r for r in sorted(q["STAGE_ROUTES"]) if not moved(files, r)]
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "objects"
            header = Path(tmp) / "stub.h"
            header.write_text("valid")
            compiled, listed = [], []

            def compiler(cmd, log=None):
                unit = Path(cmd[cmd.index("-c") + 1])
                compiled.append(unit.read_bytes())
                if log:
                    log.write_text("stub diagnostic")
                if header.read_text() != "valid":
                    raise RuntimeError("compile failed")
                if "-MF" in cmd:
                    deps = shlex.join([str(unit), str(header)])
                    Path(cmd[cmd.index("-MF") + 1]).write_text(f"qb-unit : {deps}\n")
                Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELFstub")
                return 0

            def listing(cmd, **kwargs):
                self.assertIn("--list", cmd)
                self.assertEqual(cmd[cmd.index("--object-cache") + 1], str(cache))
                listed.append(cmd[cmd.index("--dispatcher") + 1])
                return subprocess.CompletedProcess(cmd, int(len(listed) == 1), "listing failed")

            def check(*args, status=0):
                output = StringIO()
                with patch.object(sys, "argv", ["check-launchers.py", *map(str, args)]), \
                        redirect_stdout(output), redirect_stderr(output):
                    self.assertEqual(main(), status, output.getvalue())
                return output.getvalue()

            tool = SimpleNamespace(nvcc="stub", flags=[], identity="test")
            q.update(capture=compiler, Toolchain=SimpleNamespace(detect=lambda: tool))
            stub = SimpleNamespace(run_path=lambda path: q)
            extract = Mock(wraps=main.__globals__["extract"])
            with patch.dict(os.environ, {}, clear=True), \
                    patch.dict(main.__globals__, runpy=stub, extract=extract), \
                    patch.dict(q["ObjectBank"].compile.__globals__, call=compiler), \
                    patch.object(subprocess, "run", listing):
                check("--compile")
                self.assertEqual(len(compiled), len(routes))
                expected = set(compiled)
                compiled.clear()
                opts = ["--object-cache", cache]
                check("--compile", *opts)
                self.assertCountEqual(compiled, expected)
                compiled.clear()
                extract.reset_mock()
                self.assertIn(f"Reused {len(routes)} of {len(routes)}", check("--compile", *opts))
                self.assertEqual([call.args[-1] for call in extract.call_args_list], routes)
                self.assertFalse(compiled)
                header.write_text("invalid")
                unit = ["--compile", "--dispatcher", routes[0], *opts]
                self.assertIn("stub diagnostic", check(*unit, status=1))
                self.assertIn("stub diagnostic", check(*unit, status=1))
                self.assertEqual(len(compiled), 2)
                header.write_text("valid")
                check(*unit)
                self.assertEqual(len(compiled), 2)
                self.assertIn("listing failed", check("--relink", src, *opts, status=1))
                self.assertEqual(listed, routes)
                with self.assertRaises(SystemExit) as error:
                    check(*opts)
                self.assertEqual(error.exception.code, 2)


class TinLaunchers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = runpy.run_path(str(HERE / "warp-quick.py"))
        cls.files = cls.q["snapshot"](HERE.parents[2])

    def test_edge_window(self):
        key = "af3/src/tin90.cuh"
        source = self.files[key]
        dispatch = self.q["stage_dispatch"]
        host, split = dispatch(self.files, "tin")
        if b"edgeWindow(" not in source:
            self.assertNotIn("edgeWindow(", host)
            return
        self.assertIn("edgeWindow(L, tinFast)", host)
        for name in ("edge513", "edge257", "edgeWindow"):
            marker = "inline bool " + name + "("
            body = self.q["block"](source.decode(), marker, "\n}")
            self.assertEqual(host.count(body), 1)
            for replacement in ("", body + body):
                edited = source.replace(body.encode(), replacement.encode())
                with self.assertRaisesRegex(ValueError, "host helper"):
                    dispatch({**self.files, key: edited}, "tin")
        # The driver also uses the predicate. A change must invalidate the split.
        edited = source.replace(b"AF3_TIN_EDGE257", b"TEST_TIN_EDGE257")
        other, signature = dispatch({**self.files, key: edited}, "tin")
        self.assertNotEqual(host, other)
        self.assertNotEqual(split, signature)

    def test_multiplier(self):
        key = "af3/src/common.cuh"
        decl = b"inline LF_TLS const float* TOMA_MULT_SQRT = nullptr;"
        dispatch = self.q["stage_dispatch"]
        host, _ = dispatch(self.files, "tin")
        if b"TOMA_MULT_SQRT" not in self.files["af3/src/tin90.cuh"]:
            self.assertNotIn("TOMA_MULT_SQRT", host)
            return
        self.assertIn("extern LF_TLS const float* TOMA_MULT_SQRT;", host)
        self.assertEqual(host.count("p.multSqrt = TOMA_MULT_SQRT;"), 2)
        self.assertNotIn("TOMA_MULT_SQRT =", host)
        for replacement in (b"", decl + b"\n" + decl, decl.replace(b"LF_TLS ", b"")):
            edited = self.files[key].replace(decl, replacement)
            with self.assertRaisesRegex(ValueError, "tin multiplier"):
                dispatch({**self.files, key: edited}, "tin")

    def test_multiplier_ownership(self):
        check = self.q["tin90_state"]
        common = ["STREAM", "FORGET_HOOKS", "_ZN5tin903LNHE"]
        current = common + ["TOMA_MULT_SQRT"]

        def verify(used, shared, expected=True):
            nm = Mock(side_effect=[" ".join(used), "\n".join("0 u " + s for s in shared)])
            with patch.dict(check.__globals__, capture=nm):
                check("launcher.o", "driver.o", expected)

        verify(current, current)
        verify(common, current, False)  # Older tin launcher with no multiplier.
        for used, shared in ((common, current), (current, common)):
            with self.assertRaisesRegex(ValueError, "shared tin job state"):
                verify(used, shared)


if __name__ == "__main__":
    unittest.main()
