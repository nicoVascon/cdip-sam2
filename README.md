# cdip-sam2 — YOLO-SAM 2 for Compressed-Domain Image Processing (CDIP)

Modified version of [YOLO-SAM 2](https://github.com/sajjad-sh33/YOLO_SAM2) (upstream commit `d86e375`), which
bundles [SAM 2](https://github.com/facebookresearch/sam2) (`sam2/`, `sam2_configs/`), used by the CDIP projects to
segment directly from learned-codec (JPEG AI) latent representations.

The first commit of this repository is the upstream code without `YOLO_Checkpoints/` (fine-tuned YOLO weights,
255 MB; download them from upstream); the CDIP modifications are in the following commits.

**Licence:** Apache-2.0 ([`LICENSE`](LICENSE)) for all files, except `sam2/csrc/connected_components.cu`
(adapted from Connected_components_PyTorch: BSD-3-Clause, [`LICENSE_cctorch`](LICENSE_cctorch)). The SAM 2 code
(`sam2/`, `sam2_configs/`) is © Meta Platforms, Inc. and affiliates (Apache-2.0, from
[facebookresearch/sam2](https://github.com/facebookresearch/sam2)). The YOLO-SAM 2 code is from
[sajjad-sh33/YOLO_SAM2](https://github.com/sajjad-sh33/YOLO_SAM2); if you use it, please cite:

```bibtex
@misc{mansoori2024yolosam2,
  title         = {Self-Prompting Polyp Segmentation in Colonoscopy using Hybrid Yolo-SAM 2 Model},
  author        = {Mansoori, Mobina and Shahabodini, Sajjad and Abouei, Jamshid and Plataniotis, Konstantinos N. and Mohammadi, Arash},
  year          = {2024},
  eprint        = {2409.09484},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2409.09484}
}
```

`Test.py` uses Ultralytics YOLO (cdip-yolo), which is AGPL-3.0.

## Modifications

- `sam2/sam2_image_predictor.py`: `set_image` / `set_image_batch` accept latent-representation tensors
  (160 or 256 channels) and an optional original image size (`orig_hw`).
- `sam2/modeling/backbones/hieradet.py`: optional `skip_embed` attribute that skips the patch and position
  embeddings (used when a CDIP `DomainTranslator` provides the trunk input).
- `sam2/build_sam.py`: also loads checkpoints that store the state dict directly (not under `"model"`).
- `sam2/automatic_mask_generator.py`, `sam2/modeling/position_encoding.py`: `@torch.no_grad()` removed (for training).
- `sam2/utils/transforms.py`: comment only.
- `Test.py`: YOLO + SAM 2 evaluation on latent representations (`--use_latRep`, `--DT_weights`, `--SAM2_weights`,
  `--bpp`) or on the decoded images (`--use_imgDom`); the `DomainTranslator` comes from cdip-segmentation
  (`cdip_segmentation.SAM2.Models.DomainTranslator`).
- `Creat_YAML.py`: runs as a plain Python script (no notebook `!mkdir`).
- `run_Test.sh` (one run per rate), `run_Test_MultiRun.{sh,py}` (the 5 data-loader-seed runs of an experiment): YOLO +
  SAM 2 tests on CVC-ClinicDB with box prompts from YOLO; fill their model lists with your cdip-detection YOLO and
  cdip-segmentation SAM 2 checkpoints (comments at the top). They activate `venvs/venv_SAM2_py3.8` of the cdip root
  (`../../venvs`) and run from this folder.
- `venv_requirements.txt`: packages of the Python 3.11 environment used with this code.

## Use in CDIP

The CDIP code does not install this repository: it adds its folder to `sys.path` (`CDIP_YOLO_SAM2` /
`YOLO_SAM2` in `cdip_paths.yaml`) and imports `sam2` from it. The SAM 2 weights go in `checkpoints/`
(`checkpoints/download_ckpts.sh`). Scripts that load `./checkpoints/...` must be run from this folder.

---

# Self-Prompting Polyp Segmentation in Colonoscopy Using Hybrid YOLO-SAM 2 Model

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/self-prompting-polyp-segmentation-in/video-polyp-segmentation-on-sun-seg-easy)](https://paperswithcode.com/sota/video-polyp-segmentation-on-sun-seg-easy?p=self-prompting-polyp-segmentation-in)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/self-prompting-polyp-segmentation-in/video-polyp-segmentation-on-sun-seg-hard)](https://paperswithcode.com/sota/video-polyp-segmentation-on-sun-seg-hard?p=self-prompting-polyp-segmentation-in)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/self-prompting-polyp-segmentation-in/polyp-segmentation-on-polypgen)](https://paperswithcode.com/sota/polyp-segmentation-on-polypgen?p=self-prompting-polyp-segmentation-in)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/self-prompting-polyp-segmentation-in/medical-image-segmentation-on-cvc-clinicdb)](https://paperswithcode.com/sota/medical-image-segmentation-on-cvc-clinicdb?p=self-prompting-polyp-segmentation-in)

<p align="center">
    <img src="imgs/Model.png"/> <br />
</p>



#### Abstract
Early diagnosis and treatment of polyps during colonoscopy are essential for reducing the incidence and mortality of Colorectal Cancer (CRC). However, the variability in polyp characteristics and the presence of artifacts in colonoscopy images and videos pose significant challenges for accurate and efficient polyp detection and segmentation. This paper presents a novel approach to polyp segmentation by integrating the Segment Anything Model (SAM 2) with the YOLOv8 model. Our method leverages YOLOv8’s bounding box predictions to autonomously generate input prompts for SAM 2, thereby reducing the need for manual annotations. We conducted exhaustive tests on five benchmark colonoscopy image datasets and two colonoscopy video datasets, demonstrating that our method exceeds state-of-the-art models in both image and video segmentation tasks. Notably, our approach achieves high segmentation accuracy using only bounding box annotations, significantly reducing annotation time and effort. This advancement holds promise for enhancing the efficiency and scalability of polyp detection in clinical settings


## Train
### 1. Download Datasets
In this paper, we evaluate seven different datasets. You can download the required datasets using the following links: [Kvasir](https://www.kaggle.com/datasets/debeshjha1/kvasirseg), [CVC-ColonDB](https://www.kaggle.com/datasets/nourabentaher/cvc-colondb), [CVC-ClinicDB](https://www.kaggle.com/datasets/balraj98/cvcclinicdb), [ETIS](https://www.kaggle.com/datasets/nguyenvoquocduong/etis-laribpolypdb), [CVC-300](https://www.kaggle.com/datasets/nourabentaher/cvc-300), [PolypGen](https://drive.google.com/file/d/1wBgGO9c9aeb211GhaSmOA0lSgFpfBeXN/view?usp=drive_link), [SUN-SEG](https://github.com/GewelsJI/VPS/blob/main/docs/DATA_PREPARATION.md#step-1-request-and-download). 



### 3. Create YAML File

```bash
pip install ultralytics

python Creat_YAML.py --dataset 'Kvasir'
```
--dataset choices=['Kvasir', 'CVC-ColonDB', 'CVC-ClinicDB', 'ETIS', 'CVC-300', 'PolypGen', 'SUN-SEG']

### 2. Fine-tune YOLOv8

```bash
yolo task=detect mode=train model=yolov8l.pt imgsz=640 data=./YAML/Kvasir.yaml epochs=50 batch=0.90 name=Kvasir 
```

You can find the fine-tuned checkpoints under **./YOLO_Checkpoints**. For the SUN_SEG dataset use this [link](https://drive.google.com/file/d/1xgibNKIcDCzpXLjtFRn9HZwWDvqgReAT/view?usp=drive_link).
## Test

```bash
python Test.py --dataset 'Kvasir' --checkpoint_add './runs/detect/yolov8l/weights/best.pt'
```


