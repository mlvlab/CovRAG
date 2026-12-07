"""
Custom progress bar callbacks for PyTorch Lightning.
"""
from lightning.pytorch.callbacks import TQDMProgressBar


class StepBasedProgressBar(TQDMProgressBar):
    """
    Custom progress bar that shows progress toward max_steps instead of per-epoch progress.
    This is useful when training with max_steps instead of max_epochs.
    """
    
    def __init__(self, refresh_rate: int = 1, process_position: int = 0):
        super().__init__(refresh_rate=refresh_rate, process_position=process_position)
        self.max_steps = None
        
    def on_train_start(self, trainer, pl_module):
        # Set max_steps before parent callback creates/initializes tqdm.
        self.max_steps = trainer.max_steps if trainer.max_steps != -1 else None
        super().on_train_start(trainer, pl_module)
        if getattr(self, "train_progress_bar", None) is not None and self.max_steps is not None:
            self.train_progress_bar.reset(total=self.max_steps)
            self.train_progress_bar.n = trainer.global_step
            self.train_progress_bar.refresh()

    @property
    def total_train_batches(self):
        """Return step target so Lightning does not fallback to per-epoch totals."""
        if self.max_steps is not None:
            return self.max_steps
        return super().total_train_batches
        
    def init_train_tqdm(self):
        """Override to set total to max_steps instead of num_training_batches"""
        bar = super().init_train_tqdm()
        if self.max_steps is not None and bar is not None:
            bar.reset(total=self.max_steps)
        return bar
    
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Update progress bar based on global_step"""
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if getattr(self, "train_progress_bar", None) is not None and self.max_steps is not None:
            self.train_progress_bar.n = trainer.global_step
            self.train_progress_bar.refresh()

    def on_train_epoch_start(self, trainer, pl_module):
        """Keep max_steps as total when Lightning enters a new epoch."""
        super().on_train_epoch_start(trainer, pl_module)
        if getattr(self, "train_progress_bar", None) is not None and self.max_steps is not None:
            self.train_progress_bar.reset(total=self.max_steps)
            self.train_progress_bar.n = trainer.global_step
            self.train_progress_bar.refresh()
    
    def on_train_epoch_end(self, trainer, pl_module):
        """Override to prevent resetting the progress bar at the end of each epoch"""
        # Don't call super() to avoid closing/resetting the progress bar
        if getattr(self, "train_progress_bar", None) is not None and self.max_steps is not None:
            self.train_progress_bar.n = trainer.global_step
            self.train_progress_bar.refresh()
