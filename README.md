<div align="center">

# Prompt-2-Diffusion Ceramics

### Text-to-vase diffusion that outputs watertight, 3D-printable meshes

[![Code](https://img.shields.io/badge/Code-GitHub-282420?style=for-the-badge&logo=github)](https://github.com/An-Axolotl/prompt-2-diffusion-ceramics-generation)
[![Weights](https://img.shields.io/badge/Weights-v1.0-b06234?style=for-the-badge&logo=pytorch&logoColor=white)](https://github.com/An-Axolotl/prompt-2-diffusion-ceramics-generation/releases/tag/v1.0)
[![Video](https://img.shields.io/badge/Video-MP4-8a4723?style=for-the-badge&logo=youtube&logoColor=white)](assets/prompt_to_print_v3.mp4)
[![License](https://img.shields.io/badge/License-MIT-786f68?style=for-the-badge)](LICENSE)

[Overview](#overview) · [Method](#method) · [Results](#results) · [Real prints](#from-prompt-to-print) · [Quick start](#quick-start) · [Q&A](#questions--answers)

<img src="assets/prompt_to_print_v3.gif" width="85%" alt="Prompt, diffusion, watertight mesh, 3D print">

<sub><i>“Ivory and gold lustre teardrop vase”: prompt, diffusion, watertight mesh, print.</i></sub>

</div>

## Overview

Turning a written idea into a physical object still requires 3D modelling skill, and most text-to-3D generators produce meshes that are open, self-intersecting or too thin to print. This repository presents a text-to-vase diffusion model that outputs watertight, 3D-printable meshes directly from a prompt. It represents each vase as a 2D cylinder map of height × angle, so a standard image diffusion model, conditioned on CLIP text embeddings, can generate shape, colour and surface relief together. A clean-up stage restores symmetry and draws any requested cut-outs in code, and a signed-distance mesher guarantees a single closed body. The model is trained entirely on 50k procedurally generated, captioned vases. It generates a vase in about one second; all 210 evaluation meshes are watertight, and printed vases needed no mesh repair.

## Method

<p align="center"><img src="assets/method.png" width="100%" alt="Method pipeline"></p>

<p align="center"><sub>One vase followed from prompt to print: CLIP token embeddings condition the diffusion of a cylinder map, which becomes a watertight mesh and a real print. Clean-up is shown on a “horizontal slices” prompt, where code draws the cut-outs.</sub></p>

- **Representation:** a 10 × 128 × 128 cylinder map holding radius, colour, wall mask, interior colour and outer shell.
- **Model:** a 126M-parameter UNet conditioned on frozen CLIP ViT-L/14, trained with v-prediction. It samples in 50 DPM-Solver++ steps.
- **Clean-up:** symmetry is restored and noise smoothed while ribs and ridges are kept. Hole patterns (slices, spirals, motifs) are drawn by code.
- **Watertight by construction:** solid vases are stitched into one closed surface. Vases with openings are meshed from a signed-distance field, with walls thick enough to print.
- **Data:** 50k synthetic captioned vases covering 51 profile families, 26 Greek, Roman and Chinese forms, 25 surfaces, 34 materials and 13 cut-out motifs.

## Results

<p align="center"><img src="assets/examples.png" width="100%" alt="Example prompts and generated vases"></p>

<p align="center"><sub>Ten prompts, ten vases: glazes, ribs, lustre, marble and code-drawn cut-outs.</sub></p>

<div align="center">

| | |
|:--|:--|
| Watertight meshes (evaluation set) | **210 / 210** |
| Watertight after clean-up | **86 / 86** |
| Time per vase | **~1 s** |
| Mesh repair needed before printing | **none** |

</div>

## From prompt to print

<p align="center"><img src="assets/real_vases.jpg" width="100%" alt="Four 3D-printed vases"></p>

<p align="center"><sub>Four printed vases, each generated from a single text prompt.</sub></p>

<p align="center">
  <img src="assets/prompt_design_print.gif" width="56%" alt="Prompt, design and print">
  <img src="assets/printed_squat_vase.jpg" width="41.5%" alt="Printed squat vase">
</p>

<p align="center"><sub>“Oatmeal stoneware squat round vase with a wide mouth”: prompt, design, print.</sub></p>

## Quick start

```bash
pip install -r requirements.txt
mkdir -p cyl/runs/r3 && gh release download v1.0 -R An-Axolotl/prompt-2-diffusion-ceramics-generation \
    -p vase_r3_ema.pt -O cyl/runs/r3/ckpt.pt
cd cyl && python generate.py "white sphere orb with horizontal slices" --n 4   # PNG + GLB + STL
```

<details>
<summary><b>Train from scratch</b></summary>

```bash
cd cyl
python makedata.py 50000 data/v3                                   # synthetic captioned vases
python train.py --data data/v3 --out runs/r3 --steps 15000 --bs 48 --gc
```

The released r3 model was trained for 15k steps at batch size 48. Weights are 506 MB; CLIP downloads automatically.
</details>

<details>
<summary><b>Repository map</b></summary>

```
cyl/
  vasegen.py     procedural generator, captions, watertight meshing
  makedata.py    builds the training set
  train.py       model, training, sampler
  generate.py    prompt -> PNG / GLB / STL
  postproc.py    symmetry + smoothing
  clean.py       handles, wraps, rims
  cutouts.py     code-drawn hole patterns
  render.py      preview renderer
  gallery.py, export_pick.py, evalgen.py, ...   batch, export, evaluation
prompts.py, clipscore.py     evaluation prompts, CLIP scores
figure10.py, figure_method.py, video/, assets/   README media
```
</details>

## Questions & Answers

### Why a cylinder map instead of a 3D model?
Vases are almost axially symmetric. A height × angle map captures shape and surface in one image, so a standard 2D diffusion model is enough and generation takes about a second.

### Are the meshes really printable?
Yes. Every evaluation mesh is a single, closed body with positive volume, and the printed vases needed no repair. Cut-outs that would leave loose pieces are rejected before meshing.

### Where does the training data come from?
It is fully synthetic. A procedural generator makes 50k vases with captions, so no scraped 3D data is used.

### How are holes and slices made?
Code draws them after diffusion, and only when the prompt asks for them, so walls stay solid by default.

<div align="center"><sub>Released under the MIT License. Text conditioning uses OpenAI CLIP ViT-L/14; sampling uses DPM-Solver++ via 🤗 Diffusers.</sub></div>
