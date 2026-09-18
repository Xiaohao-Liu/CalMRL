<div align="center">

<h1><a color="red" href="https://arxiv.org/pdf/2511.12034">Calibrated Multimodal Representation Learning with Missing Modalities</a></h1>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![License](https://img.shields.io/badge/Accepted-ICML'2026-red)

*Multimodal representation learning under partial-modality settings*

</div>

## ✨ Overview

<p align="center">
  <img src="img/anchor_shift.jpg" alt="Anchor shift" width="420" />
</p>

**CalMRL** is a multimodal representation learning framework designed for alignment calibration when some modalities are missing.
CalMRL combines two complementary goals:
- **Cross-modal alignment** for robust shared representations
- **Missing-modality calibration** through posterior inference and learned generative parameters

---

## Update

- (2026/05/09) The data used by CalMRL is released in HF.
- (2026/05/08) The code of CalMRL is released.
- (2026/05/01) CalMRL is accepted by ICML 2026.
- (2025/11/15) The preprint of CalMRL is on arXiv.

---

## 🎯 Key Features

🔄 **Partial-Modality Learning**
- Handles missing video, audio, text, or subtitle signals
- Supports posterior-based feature completion with learned modality-specific parameters

🎯 **Multimodal Retrieval**
- Joint training over text-video, text-audio, text-video-audio, and subtitle-aware setups
- Config-driven recipes for pretraining, finetuning, and evaluation

🧠 **Feature Calibration**
- Uses latent posterior inference for modality completion
- Includes a warmup pipeline to estimate `W`, `mu`, and `log_sigma`

---

## 🏗️ Architecture

![](img/framework.png)

The current codebase is organized around three main stages:

1. **🔧 Multimodal Encoding**: Video, audio, text, and subtitle features are extracted with VAST-style encoders.
2. **🧮 Representation Calibration**: Shared embeddings are aligned while latent posterior inference estimates missing information.
3. **🔄 Downstream Evaluation**: Retrieval and other tasks are executed through a unified config-driven pipeline.

---

## 🔧 Installation

### Prerequisites

- **Python** 3.8 or higher
- **CUDA** 11.0 or higher for GPU training
- **PyTorch Distributed** support via `torchrun`

### Preinstallation

```bash
git clone https://github.com/Xiaohao-Liu/CalMRL.git
cd CalMRL
bash preinstall.sh
pip install wandb tqdm librosa pillow
```

### Download base encoder checkpoints

The encoder stack follows the VAST-style setup used in the code.
Create a `pretrained_weights` directory under the repo root and place checkpoints there.

1. Download EVA-CLIP weights:

```bash
mkdir -p pretrained_weights/clip
wget -P pretrained_weights/clip/ https://huggingface.co/QuanSun/EVA-CLIP/resolve/main/EVA01_CLIP_g_14_psz14_s11B.pt
```

2. Download BEATs weights from the official Microsoft BEATs repository and place them under:

```text
pretrained_weights/beats/BEATs_iter3_plus_AS2M.pt
```

3. Download BERT weights and tokenizer:

```python
from transformers import BertModel, BertTokenizer

bert = BertModel.from_pretrained("bert-base-uncased")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

bert.save_pretrained("pretrained_weights/bert/bert-base-uncased")
tokenizer.save_pretrained("pretrained_weights/bert/bert-base-uncased")
```

The resulting layout should look like:

```text
pretrained_weights/
├── beats/
│   └── BEATs_iter3_plus_AS2M.pt
├── bert/
│   └── bert-base-uncased/
└── clip/
    └── EVA01_CLIP_g_14_psz14_s11B.pt
```

Datasets can be downloaded from provided links of [xhLiu/MM_eval](https://huggingface.co/datasets/xhLiu/MM_eval) and [xhLiu/PMRL_data](https://huggingface.co/datasets/xhLiu/PMRL_data).

If you use the warmup pipeline in `model/warmup.py`, make sure the exported file is moved or renamed to the path above. If you want to use the given features for warmup, see [xhLiu/PMRL_data/pretrain_pmrl_train_feature](https://huggingface.co/datasets/xhLiu/PMRL_data/blob/main/data/pretrain_pmrl_train_feature.pt).

---

## 🚦 Usage

### Training

The main entrypoint is `run.py`.
You can use the provided launch script, but first make sure its config path matches the current `config/calmrl/` layout:

```bash
bash scripts/calmrl/train_calmrl.sh
```

Recommended launch command:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
  --nnodes 1 \
  --node_rank 0 \
  --nproc_per_node 4 \
  --master_port 9834 \
  ./run.py \
  --learning_rate 1e-5 \
  --checkpointing true \
  --first_eval true \
  --save_best true \
  --config ./config/calmrl/finetune_cfg/retrieval-audiocaps_msrvtt.json \
  --pretrain_dir ./pretrain_vast \
  --output_dir outputs/calmrl \
  --checkpoint model/weights/PMRL/base.pt \
  --model_type calmrl \
  --tau1 0.05 \
  --tau2 0.1 \
  --lambda_itm 0.1 \
  --log_name calmrl \
  --feature_inference false
```

### Feature Warmup

```bash
python model/warmup.py
```

This script estimates modality-specific generative parameters used later for feature completion: `W`, `mu` and `log_sigma`.

---

## 📁 Project Structure

```text
CalMRL/
├── README.md
├── run.py
├── preinstall.sh
├── config/
│   └── calmrl/
│       ├── default_model_cfg.json
│       ├── default_run_cfg.json
│       ├── evaluate_cfg/
│       ├── finetune_cfg/
│       └── pretrain_cfg/
├── data/
│   ├── IndexAnno.py
│   ├── IndexSrc.py
│   ├── audio_mapper.py
│   ├── loader.py
│   └── vision_mapper.py
├── evaluation/
│   └── evaluation_mm.py
├── evaluation_tools/
├── img/
│   ├── anchor_shift.jpg
│   └── framework.png
├── model/
│   ├── calmrl.py
│   ├── general_module.py
│   └── warmup.py
├── scripts/
│   └── calmrl/
│       └── train_calmrl.sh
└── utils/
    ├── args.py
    ├── build_dataloader.py
    ├── build_model.py
    ├── build_optimizer.py
    ├── impute.py
    ├── initialize.py
    └── pipeline.py
```

---

## ⚙️ Configuration

### Run Configuration

[`config/calmrl/default_run_cfg.json`](config/calmrl/default_run_cfg.json) controls optimization and runtime behavior.

```json
{
  "learning_rate": 1e-4,
  "fp16": true,
  "scheduler": "warmup_linear",
  "valid_freq": 10,
  "first_eval": true,
  "use_ddp": true,
  "mode": "training",
  "log_steps": 100
}
```

---

## Citation

If this project is useful for your research, you can cite the work as:

```bibtex
@article{liu2025calibrated,
  title={Calibrated Multimodal Representation Learning with Missing Modalities},
  author={Liu, Xiaohao and Xia, Xiaobo and Wei, Jiaheng and Yang, Shuo and Su, Xiu and Ng, See-Kiong and Chua, Tat-Seng},
  journal={arXiv preprint arXiv:2511.12034},
  year={2025}
}
```

<div align="center">

**[🔝 Back to Top](#-overview)**

</div>
