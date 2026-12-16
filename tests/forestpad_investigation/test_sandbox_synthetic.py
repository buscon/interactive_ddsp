import importlib.util
from pathlib import Path
import sys
import unittest


path = Path(__file__).resolve().parents[2] / "scripts/forestpad_investigation/sandbox/run.py"
spec = importlib.util.spec_from_file_location("synthetic", path)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class SupervisorTests(unittest.TestCase):
    def run_child(self, code, **kwargs):
        return probe.capture([sys.executable, "-ISB", "-c", code], **kwargs)

    def test_exact_status_and_streams(self):
        result = self.run_child("import sys; print('ok'); sys.stderr.write('err'); sys.exit(7)")
        self.assertEqual(result, (7, "ok\n", "err", "exit"))

    def test_output_is_combined_and_bounded(self):
        rc, out, err, reason = self.run_child(
            "import os,time; os.write(1,b'x'*40); os.write(2,b'y'*40); time.sleep(2)",
            cap=64,
        )
        self.assertEqual((rc, len(out + err), reason), (-9, 64, "output"))

    def test_timeout_even_after_pipe_close(self):
        result = self.run_child("import os,time; os.close(1); os.close(2); time.sleep(2)",
                                wall=0.2)
        self.assertEqual(result, (-9, "", "", "wall"))

    def test_no_payload_arguments(self):
        self.assertEqual(probe.main(["unexpected"]), 2)
