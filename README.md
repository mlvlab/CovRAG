<p align="center">
  <img src="assets/banner.png" alt="Retrieve What's Missing: Coverage-Maximizing Retrieval for Consistent Long Video Generation (NeurIPS 2026)" width="100%">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.02479"><img src="https://img.shields.io/badge/arXiv-2606.02479-7b1e2e?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://mlv.kaist.ac.kr/CovRAG/"><img src="https://img.shields.io/badge/Project-Page-d4561f?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://mlv.kaist.ac.kr/CovRAG/static/CovRAG_poster.pdf"><img src="https://img.shields.io/badge/Poster-PDF-b5651d?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Poster"></a>
  <a href="https://neurips.cc/"><img src="https://img.shields.io/badge/NeurIPS-2026-1e1916?style=flat-square" alt="NeurIPS 2026"></a>
  <br>
  <a href="#installation"><img src="https://img.shields.io/badge/Code-Quickstart-8a7f75?style=flat-square" alt="Code quickstart"></a>
  <a href="https://huggingface.co/zoomkinseok/CovRAG-Checkpoints"><img src="https://img.shields.io/badge/Hugging%20Face-Checkpoints-946516?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD21E" alt="CovRAG checkpoints on Hugging Face"></a>
  <a href="https://www.linkedin.com/posts/minseokjoo553_neurips2026-neurips2026-videogeneration-activity-7534070100505636864-c8uR"><img src="https://img.shields.io/badge/LinkedIn-Teaser-0A66C2?style=flat-square" alt="Watch the CovRAG teaser on LinkedIn"></a>
</p>

<p align="center">
  <a href="https://zoomkinseok.github.io/"><b>Minseok Joo</b></a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://dogyunpark.github.io/"><b>Dogyun Park</b></a><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?hl=ko&user=VXyBknIAAAAJ"><b>Taehoon Lee</b></a><sup>2</sup> &nbsp;·&nbsp;
  <b>Kyujin Lee</b><sup>2</sup> &nbsp;·&nbsp;
  <a href="https://mlvlab.github.io/#/home"><b>Hyunwoo J. Kim</b></a><sup>2,†</sup>
  <br>
  <sup>1</sup>Korea University &nbsp;&nbsp; <sup>2</sup>KAIST &nbsp;&nbsp; <sup>†</sup>Corresponding author
</p>

<p align="center">
  <a href="https://mlv.kaist.ac.kr/CovRAG/static/videos/dl3dv_000.mp4"><img src="https://github.com/mlvlab/CovRAG/releases/download/website-media-v1/dl3dv-walkway.webp" alt="WorldMem, VMem, Spatia, CovRAG and ground truth on a covered walkway in DL3DV10K" width="100%"></a>
  <br>
  <sub>DL3DV10K retrieval comparison with a shared backbone and memory module.</sub>
</p>

CovRAG retrieves past frames that cover parts of the target view missing from recent frames. This helps keep scenes consistent when the camera revisits them.

## Release plan

- [x] RealEstate10K and DL3DV10K inference
- [x] [RealEstate10K and DL3DV10K checkpoints](https://huggingface.co/zoomkinseok/CovRAG-Checkpoints)
- [ ] RealEstate10K and DL3DV10K training code
- [ ] Evaluation for RealEstate10K and DL3DV10K

## Installation

Tested on Linux with an NVIDIA GPU, Python 3.10 and PyTorch 2.4.0 (CUDA 11.8).

```bash
git clone https://github.com/mlvlab/CovRAG.git
cd CovRAG
conda create -y -n covrag python=3.10 pip setuptools=80.9.0 wheel
conda activate covrag
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-build-isolation -c constraints-linux-cu118.txt -e .
```

Install VGGT in the same checkout. Inference downloads the VGGT-1B and CovRAG weights on first use.

```bash
git clone https://github.com/facebookresearch/vggt.git third_party/vggt
git -C third_party/vggt checkout --quiet 44b3afbd1869d8bde4894dd8ea1e293112dd5eba
export VGGT_ROOT="$PWD/third_party/vggt"
```

## Generate video

### RealEstate10K

Prepare the 256×256 RealEstate10K test split using [DFoT’s preprocessing pipeline](https://github.com/kwsong0113/diffusion-forcing-transformer/blob/530f8bf4db91a21964993f214fa4050dbd529591/datasets/video/realestate10k.py#L59-L80). Pass the directory containing `test_256/` and `test_poses/`.

```bash
bash generate_script/generate_coverage_maximizing_re10k.sh --data-root /path/to/real-estate-10k --num-samples 3
```

The command uses the first three available scenes in evaluation order from your local test split. It saves GIFs in `runs/re10k/wandb/latest-run/files/media/videos/raw_video/`.

**Selected scenes from the project page**

<table>
  <tr>
    <td align="center" width="33%">
      <a href="https://mlv.kaist.ac.kr/CovRAG/static/videos/gal_re_13.mp4"><img src="https://github.com/mlvlab/CovRAG/releases/download/website-media-v1/re10k-scene_01.webp" alt="The camera moves past a white sofa toward the dining area and returns." width="100%"></a>
    </td>
    <td align="center" width="33%">
      <a href="https://mlv.kaist.ac.kr/CovRAG/static/videos/gal_re_17.mp4"><img src="https://github.com/mlvlab/CovRAG/releases/download/website-media-v1/re10k-scene_02.webp" alt="The camera approaches the pool deck from the lawn and pulls back." width="100%"></a>
    </td>
    <td align="center" width="33%">
      <a href="https://mlv.kaist.ac.kr/CovRAG/static/videos/gal_re_09.mp4"><img src="https://github.com/mlvlab/CovRAG/releases/download/website-media-v1/re10k-scene_03.webp" alt="The camera pulls back through a doorway, then returns to the black fireplace wall and white front door." width="100%"></a>
    </td>
  </tr>
</table>

### DL3DV10K

Request access to the [official DL3DV dataset](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) and sign in with `hf auth login`. The launcher downloads three fixed scenes and generates 100 frames per scene from 200 observed frames and a camera path.

```bash
bash generate_script/generate_coverage_maximizing_dl3dv.sh
```

The generated MP4s are in `runs/dl3dv10k/`.

**Project previews of the three demo scenes**

<table>
  <tr>
    <td align="center" width="33%">
      <a href="https://mlv.kaist.ac.kr/CovRAG/static/videos/gal_dl_17.mp4"><img src="https://github.com/mlvlab/CovRAG/releases/download/website-media-v1/dl3dv-scene_01.webp" alt="The camera moves among round outdoor tables and wooden chairs." width="100%"></a>
    </td>
    <td align="center" width="33%">
      <a href="https://mlv.kaist.ac.kr/CovRAG/static/videos/gal_dl_13.mp4"><img src="https://github.com/mlvlab/CovRAG/releases/download/website-media-v1/dl3dv-scene_02.webp" alt="The camera passes outdoor tables and turns toward a sunlit courtyard." width="100%"></a>
    </td>
    <td align="center" width="33%">
      <a href="https://mlv.kaist.ac.kr/CovRAG/static/videos/gal_dl_15.mp4"><img src="https://github.com/mlvlab/CovRAG/releases/download/website-media-v1/dl3dv-scene_03.webp" alt="The camera circles a stone table and stools in a park." width="100%"></a>
    </td>
  </tr>
</table>

## Citation

```bibtex
@inproceedings{joo2026covrag,
  title     = {Retrieve What's Missing: Coverage-Maximizing Retrieval for Consistent Long Video Generation},
  author    = {Joo, Minseok and Park, Dogyun and Lee, Taehoon and Lee, Kyujin and Kim, Hyunwoo J.},
  booktitle = {Advances in Neural Information Processing Systems, NeurIPS},
  year      = {2026}
}
```

## Acknowledgements

CovRAG builds on [DFoT](https://github.com/kwsong0113/diffusion-forcing-transformer) and [WorldMem](https://github.com/xizaoqu/WorldMem) and uses [VGGT](https://github.com/facebookresearch/vggt) to estimate depth.
For our comparisons, we adapted the retrieval modules from [VMem](https://github.com/runjiali-rl/vmem) and [Spatia](https://github.com/ZhaoJingjing713/Spatia).

This repo is forked from [Boyuan Chen](https://boyuan.space/)'s research template [repo](https://github.com/buoyancy99/research-template). By its license, you must keep the above sentence in `README.md` and the `LICENSE` file to credit the author.

## License

For research and non-commercial use. See [LICENSE](LICENSE) and the [third-party notices](THIRD_PARTY_NOTICES.md) for component-specific terms.
