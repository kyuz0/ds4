#!/usr/bin/env python3
"""Offline downloader checks with small, genuinely hashed artifact fixtures."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
Q2 = "DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf"
Q4 = "DeepSeek-V4.1-Flash-Q4.gguf"
PART1, PART2 = Q4 + ".part1", Q4 + ".part2"
VISION = "DeepSeek-V4.1-Flash-Vision.gguf"
QWEN_Q2 = "Qwen3.8-Flash-Next-Q2.gguf"
QWEN_Q4 = "Qwen3.8-Flash-Next-Q4.gguf"
MISTRAL5_TARGETS = {
    "mistral5-nano-best": "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf",
    "mistral5-nano-balanced": "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf",
    "mistral5-nano-compact": "NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2_K.gguf",
    "mistral5-nano-smallest": "NemoChonk-Nano-95B-A7B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf",
    "mistral5-flash-best": "NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf",
    "mistral5-flash-balanced": "NemoChonk-Flash-422B-A24B-Preview-Q8_0-Q2_K.gguf",
    "mistral5-flash-smallest": "NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf",
}
ARTIFACTS = {
    MISTRAL5_TARGETS["mistral5-nano-best"]: (58510837120, "e48b54426894d4eb86e13927a19609d6bfef94aacf197681c86a90a049e66d6b"),
    MISTRAL5_TARGETS["mistral5-nano-balanced"]: (49023321472, "e935991be58f1984d767266063a83bf953249ddfc07d1a5d473ca23afb7dd42a"),
    MISTRAL5_TARGETS["mistral5-nano-compact"]: (39535805824, "24db6b0a66070b27be69cdd73a6a8604e86de53a7bc2af3f26129d45223ba2b2"),
    MISTRAL5_TARGETS["mistral5-nano-smallest"]: (36251665792, "9c5a7cecf1d1e9fa289a086d7d9408991cb4bfe457b981a2d6983582dfe2d6cb"),
    MISTRAL5_TARGETS["mistral5-flash-best"]: (243008308608, "2014790432c82d61df1ee5089be0dfc91ac8685097d6c4e8cdfa54726241b519"),
    MISTRAL5_TARGETS["mistral5-flash-balanced"]: (158274979200, "83381daff64de58265787abe2f41cb5ce6aac0e5bd5daba342931fcb008ea470"),
    MISTRAL5_TARGETS["mistral5-flash-smallest"]: (143609595264, "82751e3a9b1fb5b5f7520e633ebb6ec414adb2e40539d7017aecdfc0e2b7e5f6"),
    QWEN_Q2: (147207127040, "b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9"),
    QWEN_Q4: (177280286720, "680944460a8cbe93ba8b6d7b6107213ffb7e22320bd913000e563ca0a0f25a8a"),
    Q2: (365713686528, "1ce6a8f8806205c13330d7ca287bd198331dc5ca35ccc5d8a9a92a188a6f6f42"),
    Q4: (518596067328, "a5e2e2c3ada4b2e98d9f9e4b50f6d9c2a12c2c96f5da165c07e13aff9264984e"),
    PART1: (480000000000, "6442b1f9224079662c02003c0ef9ef6be6e2aff509510f681dab9e6cc41df246"),
    PART2: (38596067328, "7c3e10646c918eeaffbc39305a75ec96117450262c61454ff194cef00d7617f0"),
    VISION: (970555552, "cc283f032b3e8b8d78aeb5fccaa14e97b859b0c53aae3cd6bffa690ddf0e9e15"),
}


def payload(name):
    if name == Q4:
        return payload(PART1) + payload(PART2)
    return (name + "\n").encode()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / "source tree"
        self.root.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.out = self.root / "gguf files"
        self.script = self.root / "download_model.sh"
        text = (ROOT / "download_model.sh").read_text()
        for name, (size, sha) in ARTIFACTS.items():
            data = payload(name)
            self.assertIn("expected_bytes=" + str(size), text)
            self.assertIn("expected_sha=" + sha, text)
            text = text.replace("expected_bytes=" + str(size), "expected_bytes=" + str(len(data)))
            text = text.replace("expected_sha=" + sha, "expected_sha=" + hashlib.sha256(data).hexdigest())
        self.script.write_text(text)
        hf = self.bin / "hf"
        hf.write_text("""#!/usr/bin/env python3
import os
from pathlib import Path
import sys
args = sys.argv[1:]
assert args[0] == 'download'
if args[2].startswith('NemoChonk-Nano-'):
    assert args[1] == 'antirez/mistral-5-nano-gguf'
elif args[2].startswith('NemoChonk-Flash-'):
    assert args[1] == 'antirez/mistral-5-flash-gguf'
elif args[2].startswith('Qwen3.8-'):
    assert args[1] == 'antirez/qwen3.8-flash-next-gguf'
else:
    assert args[1] == 'antirez/deepseek-v4.1-flash-gguf'
if os.environ.get('FAIL_DOWNLOAD') or os.environ.get('FAIL_FILE') == args[2]:
    sys.exit(7)
out = Path(args[args.index('--local-dir') + 1])
out.mkdir(parents=True, exist_ok=True)
(out / args[2]).write_bytes((args[2] + '\\n').encode())
""")
        hf.chmod(0o755)
        self.env = dict(os.environ, HOME=str(self.root / "home"), HF_TOKEN="",
                        PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        DS4_GGUF_DIR=str(self.out))

    def run_download(self, target, ok=True):
        result = subprocess.run(["sh", str(self.script), target], env=self.env,
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_quants_vision_and_existing(self):
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-q2"))
        link = self.root / "ds4flash.gguf"
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertIn("Already downloaded", self.run_download("ds41f-q2"))
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-q4"))
        self.assertEqual(link.resolve(), self.out / Q4)
        self.assertEqual((self.out / Q4).read_bytes(), payload(Q4))
        for name in (PART1, PART2, Q4 + ".assembling"):
            self.assertFalse((self.out / name).exists())
        self.assertIn("Already downloaded", self.run_download("ds41f-q4"))
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-vision"))
        self.assertEqual(link.resolve(), self.out / Q4)

    def test_truncated_and_corrupt_artifacts(self):
        self.out.mkdir()
        for target, name in (("ds41f-q2", Q2), ("ds41f-q4", Q4), ("ds41f-vision", VISION),
                             ("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4), *MISTRAL5_TARGETS.items()):
            with self.subTest(target=target):
                path = self.out / name
                path.write_bytes(b"short")
                self.assertIn("Incorrect file size", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())
                path.write_bytes(b"x" * len(payload(name)))
                self.assertIn("Checksum mismatch", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_mistral5_guide_and_downloads(self):
        guide = self.run_download("mistral5")
        self.assertIn(guide.strip(), self.run_download("--help"))
        self.assertIn("64 GB", guide)
        self.assertIn("--ssd-streaming", guide)
        self.assertIn("Unknown model", self.run_download("mistral5-flash-compact", ok=False))
        self.assertFalse(self.out.exists())
        link = self.root / "ds4flash.gguf"
        for target, name in MISTRAL5_TARGETS.items():
            with self.subTest(target=target):
                size, _ = ARTIFACTS[name]
                self.assertIn("./download_model.sh " + target, guide)
                self.assertIn(f"{size / (1 << 30):.2f} GiB", guide)
                text = self.run_download(target)
                advice, download = text.split("Downloading ", 1)
                self.assertIn(advice.strip(), guide)
                self.assertIn(target, advice)
                self.assertIn("Verifying SHA-256", download)
                self.assertIn("--ssd-streaming" if "-flash-" in target else "--mtp", download)
                self.assertEqual(link.resolve(), self.out / name)
                self.assertEqual(link.read_bytes(), payload(name))
                self.assertIn("Already downloaded", self.run_download(target))
        self.assertEqual({p.name for p in self.out.iterdir()}, set(MISTRAL5_TARGETS.values()))

    def test_qwen_is_one_verified_file(self):
        for target, name in (("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4)):
            self.assertIn("Verifying SHA-256", self.run_download(target))
            self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / name)
            self.assertEqual((self.out / name).read_bytes(), payload(name))
        self.assertEqual({p.name for p in self.out.iterdir()}, {QWEN_Q2, QWEN_Q4})
        self.assertIn("Already downloaded", self.run_download("qwen38-iq2"))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / QWEN_Q2)
        self.assertNotIn("--ple", self.run_download("--help"))

    def test_failure_does_not_replace_link(self):
        self.run_download("ds41f-q2")
        self.env["FAIL_DOWNLOAD"] = "1"
        self.run_download("ds41f-q4", ok=False)
        self.run_download("ds41f-vision", ok=False)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)

    def test_partial_requires_explicit_cleanup(self):
        self.out.mkdir()
        (self.out / (Q2 + ".part")).write_bytes(b"partial")
        self.assertIn("cannot resume", self.run_download("ds41f-q2", ok=False))
        self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_q4_resumes_interrupted_assembly(self):
        self.run_download("ds41f-q2")
        self.env["FAIL_DOWNLOAD"] = "1"
        pending = self.out / (Q4 + ".assembling")
        for tail in (b"", payload(PART2)[:7], payload(PART2)):
            with self.subTest(tail=len(tail)):
                pending.write_bytes(payload(PART1) + tail)
                (self.out / PART2).write_bytes(payload(PART2))
                self.run_download("ds41f-q4")
                self.assertEqual((self.out / Q4).read_bytes(), payload(Q4))
                self.assertFalse(pending.exists())
                self.assertFalse((self.out / PART2).exists())
                (self.out / Q4).unlink()

    def test_q4_rejects_corrupt_parts_and_assembly(self):
        self.run_download("ds41f-q2")
        link = self.root / "ds4flash.gguf"
        for name in (PART1, PART2):
            with self.subTest(part=name):
                for other in (PART1, PART2):
                    (self.out / other).write_bytes(payload(other))
                (self.out / name).write_bytes(b"x" * len(payload(name)))
                self.assertIn("Checksum mismatch", self.run_download("ds41f-q4", ok=False))
                self.assertEqual(link.resolve(), self.out / Q2)
                self.assertFalse((self.out / Q4).exists())
        (self.out / PART1).unlink()
        (self.out / PART2).write_bytes(payload(PART2))
        pending = self.out / (Q4 + ".assembling")
        pending.write_bytes(b"x" * len(payload(PART1)))
        self.env["FAIL_DOWNLOAD"] = "1"
        self.assertIn("Checksum mismatch", self.run_download("ds41f-q4", ok=False))
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertFalse((self.out / Q4).exists())
        self.assertTrue(pending.exists())

    def test_q4_no_space_preserves_resumable_parts(self):
        self.run_download("ds41f-q2")
        for name in (PART1, PART2):
            (self.out / name).write_bytes(payload(name))
        (self.bin / "sitecustomize.py").write_text(
            "import shutil\nfrom collections import namedtuple\n"
            "shutil.disk_usage = lambda _: namedtuple('usage', 'total used free')(1, 1, 0)\n")
        self.env["PYTHONPATH"] = str(self.bin)
        self.assertIn("Not enough disk space", self.run_download("ds41f-q4", ok=False))
        self.assertEqual((self.out / (Q4 + ".assembling")).read_bytes(), payload(PART1))
        self.assertEqual((self.out / PART2).read_bytes(), payload(PART2))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)
        del self.env["PYTHONPATH"]
        self.env["FAIL_DOWNLOAD"] = "1"
        self.run_download("ds41f-q4")
        self.assertEqual((self.out / Q4).read_bytes(), payload(Q4))

    def test_help_and_invalid_target(self):
        help_text = self.run_download("--help")
        self.assertIn("ds41f-q2", help_text)
        self.assertIn("ds41f-q4", help_text)
        self.assertIn("ds41f-vision", help_text)
        self.assertIn("Unknown model", self.run_download("nonexistent", ok=False))
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
