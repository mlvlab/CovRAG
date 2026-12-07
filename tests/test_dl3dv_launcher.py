import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from tools import run


class DemoLauncherTests(unittest.TestCase):
    def test_preview_needs_no_downloads_or_inputs(self):
        with tempfile.TemporaryDirectory(prefix="covrag checkout ") as temp:
            checkout = Path(temp) / "project"
            script = Path("generate_script/generate_coverage_maximizing_dl3dv.sh")
            for relative in (script, Path("tools/run.py")):
                (checkout / relative.parent).mkdir(parents=True)
                shutil.copyfile(run.ROOT / relative, checkout / relative)
            env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHON_BIN=sys.executable)
            result = subprocess.run(["bash", str(checkout / script), "--dry-run", "--debug"],
                                    cwd=temp, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = json.loads(result.stdout)["overrides"]
            self.assertIn("+checkpoint_path=" + json.dumps(str(checkout / "checkpoints/covrag_dl3dv10k.ckpt")), args)
            self.assertIn("experiment.validation.limit_batch=3", args)
            self.assertIn("debug=true", args)
            self.assertFalse((checkout / "checkpoints").exists())

    def test_fetches_checkpoint_once_and_prepares_default_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoints/covrag_dl3dv10k.ckpt"
            checkpoint.parent.mkdir()

            def download(repo_id, filename, local_dir):
                self.assertEqual(repo_id, "zoomkinseok/CovRAG-Checkpoints")
                self.assertEqual(Path(local_dir) / filename, checkpoint)
                checkpoint.touch()
                return str(checkpoint)

            prep = ModuleType("tools.prepare_dl3dv_demo")
            prepare = Mock()
            prep.prepare_dl3dv_demo = prepare
            argv = ["run.py", "--dataset", "dl3dv", "--output-dir", str(root / "out")]
            with patch.object(run, "ROOT", root), patch.object(sys, "argv", argv), \
                    patch("huggingface_hub.hf_hub_download", side_effect=download) as fetch, \
                    patch.dict(sys.modules, {prep.__name__: prep}), \
                    patch.object(run.os, "chdir"), patch.object(run.os, "execve") as execute:
                run.main()
                run.main()
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(execute.call_count, 2)
                self.assertEqual(prepare.call_count, 2)
                prepare.assert_called_with(root / "checkpoints/examples/dl3dv10k")

                checkpoint.unlink()
                local_weights = root / "custom.ckpt"
                local_weights.touch()
                argv.extend(["--data-root", temp, "--checkpoint", str(local_weights)])
                run.main()
                self.assertEqual(prepare.call_count, 2)
                self.assertEqual(fetch.call_count, 1)

                argv[-1] = str(root / "absent.ckpt")
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    run.main()
                self.assertEqual(fetch.call_count, 1)
