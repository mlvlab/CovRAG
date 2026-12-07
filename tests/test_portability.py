import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PortabilityTests(unittest.TestCase):
    def test_re10k_script_requires_local_data_and_runs_the_readme_command(self):
        with tempfile.TemporaryDirectory(prefix='covrag checkout ') as temp:
            checkout = Path(temp) / 'CovRAG'
            script = Path('generate_script/generate_coverage_maximizing_re10k.sh')
            for path in (script, Path('tools/run.py')):
                (checkout / path.parent).mkdir(parents=True)
                shutil.copy(ROOT / path, checkout / path)
            checkpoint = checkout / 'checkpoints/covrag_re10k.ckpt'
            env = dict(os.environ, PYTHON_BIN=sys.executable, HF_HUB_OFFLINE='1')
            env['RE10K_ROOT'] = str(Path(temp) / 'other evaluation data')
            result = subprocess.run(['bash', str(checkout / script), '--dry-run'],
                                    cwd=temp, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--data-root', result.stderr)
            self.assertFalse((checkout / 'checkpoints').exists())

            prepared = Path(temp) / 'evaluation split'
            prepared.mkdir()
            result = subprocess.run(['bash', str(checkout / script), '--data-root', str(prepared),
                                     '--num-samples', '3', '--dry-run'],
                                    cwd=temp, env=env, check=True, capture_output=True, text=True)
            overrides = json.loads(result.stdout)['overrides']
            self.assertIn('recipe=realestate10k_infer', overrides)
            self.assertIn('dataset.save_dir=' + json.dumps(str(prepared)), overrides)
            self.assertIn('experiment.validation.limit_batch=3', overrides)
            self.assertIn('+checkpoint_path=' + json.dumps(str(checkpoint)), overrides)
            self.assertIn('hydra.run.dir=' + json.dumps(str(checkout / 'runs/re10k')), overrides)
            self.assertFalse(any(arg.startswith('+demo_inputs=') for arg in overrides))

    def test_inference_batch_size_is_one(self):
        with tempfile.TemporaryDirectory() as temp:
            ckpt = Path(temp) / 'model.ckpt'
            ckpt.touch()
            command = [sys.executable, str(ROOT / 'tools/run.py'), '--data-root', temp,
                       '--checkpoint', str(ckpt), '--output-dir', temp, '--dry-run', '--batch-size']
            valid = subprocess.run(command + ['1'], check=True, capture_output=True, text=True)
            self.assertIn('experiment.validation.batch_size=1', json.loads(valid.stdout)['overrides'])
            invalid = subprocess.run(command + ['2'], capture_output=True, text=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn('--batch-size', invalid.stderr)

    def test_inference_rejects_disabled_video_logging(self):
        with tempfile.TemporaryDirectory() as temp:
            ckpt = Path(temp)/'model.ckpt'; ckpt.touch()
            result = subprocess.run([sys.executable, str(ROOT/'tools/run.py'), '--mode','infer',
                '--dataset','realestate10k','--data-root',temp,'--checkpoint',str(ckpt),
                '--output-dir',temp+'/out','--wandb-mode','disabled','--dry-run'],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('offline', result.stderr)

    def test_runtime_import_does_not_require_external_geometry_checkout(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
        env.pop('VGGT_ROOT', None)
        env.pop('CUT3R_ROOT', None)
        result = subprocess.run([sys.executable, '-c',
            'import main; from experiments import build_experiment; '
            'from algorithms.dfot import retrieval; print("import-ok")'],
            cwd=ROOT, env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('import-ok', result.stdout)

    def test_inference_dry_run_preserves_paths_and_protocol(self):
        with tempfile.TemporaryDirectory(prefix='covrag paths ') as temp:
            data = Path(temp) / 'data'; data.mkdir()
            ckpt = Path(temp) / 'model.ckpt'; ckpt.touch()
            result = subprocess.run([sys.executable, str(ROOT/'tools/run.py'),
                '--mode','infer','--dataset','realestate10k','--data-root',str(data),
                '--checkpoint',str(ckpt),'--output-dir',str(Path(temp)/'out'),
                '--seed','7','--dry-run'], cwd='/tmp', capture_output=True, text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            payload=json.loads(result.stdout)
            args=payload['overrides']
            self.assertIn('recipe_common=inference',args)
            self.assertIn('recipe=realestate10k_infer',args)
            self.assertNotIn('+algorithm.vggt_input_window=10',args)
            self.assertNotIn('+algorithm.mask_memory_external_conditions=false',args)
            self.assertIn('algorithm.logging.deterministic=7',args)
            self.assertEqual(payload['cwd'],str(ROOT))
            self.assertIn(str(data), '\n'.join(args))
            self.assertEqual(payload['seed'], 7)

    def test_inference_rejects_missing_explicit_checkpoint_before_loading_models(self):
        with tempfile.TemporaryDirectory() as temp:
            result=subprocess.run([sys.executable,str(ROOT/'tools/run.py'),
                '--mode','infer','--dataset','realestate10k','--data-root',temp,
                '--checkpoint',temp+'/absent.ckpt','--output-dir',temp+'/out','--dry-run'],
                capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('checkpoint',result.stderr.lower())

    def test_both_inference_recipes_compose(self):
        with tempfile.TemporaryDirectory(prefix='covrag config ') as temp:
            checkpoint = Path(temp) / 'model.ckpt'
            checkpoint.touch()
            for dataset in ('realestate10k', 'dl3dv'):
                with self.subTest(dataset=dataset):
                    command = [sys.executable, str(ROOT / 'tools/run.py'), '--dataset', dataset,
                               '--data-root', temp, '--checkpoint', str(checkpoint),
                               '--output-dir', temp, '--num-workers', '0', '--print-config']
                    result = subprocess.run(command, cwd='/tmp', capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('mask_memory_external_conditions: false', result.stdout)


if __name__ == '__main__':
    unittest.main()
