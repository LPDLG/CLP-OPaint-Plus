# CLP-OPaint+: Layout to Brushwork via Structure-Guided Self-Reference Outpainting for Chinese Landscape Paintings

Official repository for **CLP-OPaint+**, submitted to the **IEEE Transactions on Multimedia (TMM)** Fast Track (*"Multimedia in the era of AI"*, dedicated to ICME 2026) as a substantial journal extension of our ICME 2026 paper [**CLP-OPaint**](https://github.com/LPDLG/CLP-OPaint).

**Authors:** Qiyao Hu, Tengfei Li, Xianlin Peng*, Xiang Zhang, Rui Cao, Moncef Gabbouj, and Jinye Peng  
**Affiliations:** Northwest University (Xi'an, China) & Tampere University (Tampere, Finland)  
**Corresponding Author:** Xianlin Peng (`pxl@nwu.edu.cn`)

---

## Framework Overview

![CLP-OPaint+ Framework](assets/framework.png)

**CLP-OPaint+** proceeds from coarse landscape layout to local brushwork in a single feed-forward pass at inference:

- **Large-Kernel Query Expansion (LKQE & LSCA)** (`models/lkqe.py`): Initializes surrounding queries from boundary context, applies modulated deformable alignment, and aggregates multiscale context via $1\times1$, $2\times2$, and $4\times4$ pooling with serial $7\times7$ depthwise separable convolutions.
- **Dual-Branch Structure–Texture Decoder**: Four parallel decoder blocks separate long-range structural reasoning (global + sparse self-attention) from local brushwork aggregation (window self-attention + visible-context cross-attention).
- **Structure-Conditioned Texture Attention (SCTA)** (`models/scta.py`): In the final decoder block, predicts a shared coarse RGB layout that updates structural tokens via residual feedback and guides confidence-gated self-reference brushwork retrieval directly from the visible crop.
- **Progressive Training & UPSM** (`models/upsm.py`, `losses/progressive_loss.py`): Expands the internal canvas across three 200-epoch stages ($16 \to 32 \to 48$ px per side with outer-buffer trimming in Stage 3) and removes patch seams via overlapping U-Net patch smoothing while keeping observed pixels exact.

---

## Main Results on CLP-9k

| Method | FID ↓ | IS ↑ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| IOH | 143.320 | 2.221 | 23.452 | 0.5159 | 0.6294 |
| U-Transformer | 116.325 | 2.585 | 22.273 | 0.4497 | 0.6340 |
| QueryOTR | 98.829 | 2.696 | 23.844 | 0.6132 | 0.5297 |
| Neural ODE | 86.266 | 2.995 | 23.977 | 0.6438 | 0.4937 |
| PQDiff | 70.149 | 2.902 | 22.365 | 0.4785 | 0.5229 |
| VIP | 78.954 | 3.018 | 19.474 | 0.4788 | 0.5185 |
| **CLP-OPaint+ (Ours)** | **56.436** | **3.160** | **25.382** | **0.6580** | **0.4522** |

![Qualitative Comparisons on CLP-9k](assets/qualitative_results.png)

---

## CLP-9k Dataset & Samples

**CLP-9k** contains **9,059** digitized traditional Chinese landscape paintings split into **8,859** training images and **200** test images (normalized with $\mu = 0.609$, $\sigma = 0.198$).

Eight representative samples are provided in [`dataset_samples/`](dataset_samples/) for preview:

![Representative CLP-9k Samples](assets/clp9k_samples.png)

For non-commercial academic access to the full **CLP-9k** dataset and official train/test splits, please contact the corresponding author at **`pxl@nwu.edu.cn`** with your name, institutional affiliation, and brief research purpose. See [`dataset_samples/README.md`](dataset_samples/README.md) for details.

---

## Repository Structure

```text
CLP-OPaint-Plus/
├── assets/
│   ├── framework.png             # Architecture overview (Fig. 1)
│   ├── qualitative_results.png   # Qualitative comparison on CLP-9k (Fig. 2)
│   └── clp9k_samples.png         # Preview grid of CLP-9k samples
├── dataset_samples/              # 8 representative Chinese landscape samples + access notes
├── models/
│   ├── lkqe.py                   # Large-Kernel Query Expansion (LKQE & LSCA, Eqs. 1-3)
│   ├── scta.py                   # Structure-Conditioned Texture Attention (SCTA, Eqs. 6-10)
│   └── upsm.py                   # U-Net Patch Smoothing Module (UPSM, Eqs. 11-12)
├── losses/
│   └── progressive_loss.py       # Three-stage progressive loss schedule (Eqs. 13-15)
├── requirements.txt
└── LICENSE
```

---

## Release Roadmap

- [x] Core PyTorch architectural modules (`LKQE/LSCA`, `SCTA`, `UPSM`) and progressive loss scheduler
- [x] Representative CLP-9k preview samples and dataset access instructions
- [ ] Full training & evaluation scripts (to be released upon acceptance)
- [ ] Pretrained CLP-OPaint+ checkpoints on CLP-9k, Scenery, and Building Facades (to be released upon acceptance)

---

## Citation

If you find this work helpful, please consider citing our conference precursor and this journal extension:

```bibtex
@inproceedings{li2026clpopaint,
  title     = {CLP-OPaint: Progressive Dual-Branch Outpainting with Patch Smoothing for Chinese Landscapes},
  author    = {Li, Tengfei and Hu, Qiyao and Peng, Xianlin and Gao, Yan and Peng, Jinye and Fan, Jianping},
  booktitle = {Proceedings of the IEEE International Conference on Multimedia and Expo (ICME)},
  year      = {2026}
}

@article{hu2026clpopaintplus,
  title   = {CLP-OPaint+: Layout to Brushwork via Structure-Guided Self-Reference Outpainting for Chinese Landscape Paintings},
  author  = {Hu, Qiyao and Li, Tengfei and Peng, Xianlin and Zhang, Xiang and Cao, Rui and Gabbouj, Moncef and Peng, Jinye},
  journal = {IEEE Transactions on Multimedia (Under Review)},
  year    = {2026}
}
```
