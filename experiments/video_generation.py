from datasets.video import DL3DVVideoDataset, RealEstate10KAdvancedVideoDataset
from algorithms.dfot import DFoTVideoPose
from .base_exp import BaseLightningExperiment


class VideoGenerationExperiment(BaseLightningExperiment):
    """
    A video generation experiment
    """

    compatible_algorithms = dict(
        dfot_video_pose=DFoTVideoPose,
    )

    compatible_datasets = dict(
        dl3dv=DL3DVVideoDataset,
        realestate10k=RealEstate10KAdvancedVideoDataset,
    )
