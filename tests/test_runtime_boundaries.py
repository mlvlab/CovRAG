from types import SimpleNamespace
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from algorithms.dfot.dfot_video import DFoTVideo
from experiments.data_modules.base_data_module import BaseDataModule
from experiments.base_exp import load_custom_checkpoint, BaseLightningExperiment


class RuntimeBoundaryTests(unittest.TestCase):
    def test_resume_passes_checkpoint_to_trainer(self):
        cfg = OmegaConf.create({'training': {'compile': False, 'max_steps': -1,
            'max_epochs': -1, 'max_time': None, 'batch_size': 1, 'precision': '32-true',
            'optim': {'gradient_clip_val': 0, 'accumulate_grad_batches': 1}},
            'validation': {'val_every_n_step': 1, 'limit_batch': 1,
                'val_every_n_epoch': None, 'num_sanity_val_steps': 1},
            'num_nodes': 1, 'find_unused_parameters': False, 'reload_dataloaders_every_n_epochs': 0})
        experiment = SimpleNamespace(cfg=cfg, algo=torch.nn.Linear(1, 1),
            logger=None, ckpt_path=Path('resume.ckpt'),
            _should_resume_training_state=lambda: True,
            _build_common_callbacks=lambda: [], data_module=object())
        with patch('experiments.base_exp.pl.Trainer') as trainer:
            BaseLightningExperiment.training(experiment)
        self.assertEqual(trainer.return_value.fit.call_args.kwargs['ckpt_path'], 'resume.ckpt')

    def test_warm_start_loads_compiled_parameter_names(self):
        module = torch.nn.Module()
        module.diffusion_model = torch.nn.Linear(1, 1, bias=False)
        module.cfg = SimpleNamespace(checkpoint=SimpleNamespace(strict=True))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'test.ckpt'
            torch.save({'state_dict': {'diffusion_model._orig_mod.weight': torch.tensor([[7.]])}}, path)
            load_custom_checkpoint(module, path)
        self.assertEqual(module.diffusion_model.weight.item(), 7.)

    def test_wrong_checkpoint_must_not_report_success(self):
        module = torch.nn.Module()
        module.diffusion_model = torch.nn.Linear(1, 1, bias=False)
        module.cfg = SimpleNamespace(checkpoint=SimpleNamespace(strict=False))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'test.ckpt'
            torch.save({'state_dict': {'unrelated': torch.tensor([7.])}}, path)
            with self.assertRaises(ValueError):
                load_custom_checkpoint(module, path)

    def test_zero_workers_training_loader(self):
        cfg = OmegaConf.create({'experiment': {'training': {
            'batch_size': 1, 'data': {'num_workers': 0, 'shuffle': True}}}})
        module = BaseDataModule(cfg, {})
        with patch.object(module, '_build_dataset', return_value=torch.arange(3)):
            loader = module.train_dataloader()
            self.assertFalse(loader.persistent_workers)
            self.assertEqual(len(list(loader)), 3)

    def test_resume_keys_follow_actual_model_not_compile_flag(self):
        model = SimpleNamespace(cfg=SimpleNamespace(compile=True),
                                diffusion_model=torch.nn.Linear(1, 1))
        checkpoint = {'state_dict': {'diffusion_model.model.weight': torch.ones(1)}}
        DFoTVideo._compile_checkpoint(model, checkpoint)
        self.assertIn('diffusion_model.model.weight', checkpoint['state_dict'])

    def test_compiled_checkpoint_can_load_uncompiled_model(self):
        model = SimpleNamespace(cfg=SimpleNamespace(compile=False),
                                diffusion_model=torch.nn.Linear(1, 1))
        checkpoint = {'state_dict': {'diffusion_model._orig_mod.model.weight': torch.ones(1)}}
        DFoTVideo._compile_checkpoint(model, checkpoint)
        self.assertIn('diffusion_model.model.weight', checkpoint['state_dict'])

    def test_compiled_checkpoint_normalization_is_idempotent(self):
        model = SimpleNamespace(cfg=SimpleNamespace(compile=True),
                                diffusion_model=SimpleNamespace(_orig_mod=object()))
        checkpoint = {'state_dict': {'diffusion_model._orig_mod.model.weight': torch.ones(1)}}
        DFoTVideo._compile_checkpoint(model, checkpoint)
        self.assertEqual(list(checkpoint['state_dict']), ['diffusion_model._orig_mod.model.weight'])


if __name__ == '__main__':
    unittest.main()
