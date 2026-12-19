# Prompt-to-Diffusion Ceramics Generation

Text prompt → diffusion → watertight, 3D-printable vase.

<p align="center">
  <img src="assets/prompt_to_print_v2.gif" width="760" alt="Prompt, diffusion, watertight mesh, 3D print">
</p>

*"ivory and gold lustre teardrop vase"*: generated, meshed to a 200 mm STL and printed in PLA. The video replays that sample's actual run and ends on the printed vases ([MP4](assets/prompt_to_print_v2.mp4)).

<p align="center">
  <img src="assets/examples.png" width="900" alt="Example prompts and generated vases">
</p>

<p align="center">
  <img src="assets/real_vases.jpg" width="900" alt="Four 3D-printed vases generated from text prompts">
  <br><em>Real vases made from prompt2diffusion-ceramics.</em>
</p>

<p align="center">
  <img src="assets/prompt_design_print.gif" width="49%" alt="Prompt, generated design and 3D print of a squat round vase">
  <img src="assets/printed_squat_vase.jpg" width="36.7%" alt="3D-printed squat round vase in translucent blue">
  <br><em>"Oatmeal stoneware squat round vase with a wide mouth": prompt, design and print (translucent blue filament, infill visible).</em>
</p>

## How it works

- **Representation:** each vase is a 10 × 128 × 128 cylinder map over height and angle. Its channels are radius, colour, wall mask, interior colour and outer shell.
- **Model:** a 126M-parameter UNet conditioned on frozen CLIP ViT-L/14 text embeddings, trained with v-prediction. It samples in 50 DPM-Solver++ steps, about 1 s per vase.
- **Clean-up:** symmetry is restored and noise is smoothed while ribs and ridges are kept. Handles are removed. Hole patterns (slices, spirals, motifs) are drawn by code, only when the prompt asks for them.

## Training data

The training data is fully synthetic. A procedural generator (`vasegen.py`) makes 50k captioned vases. They cover 51 profile families, 26 Greek, Roman and Chinese forms, 25 surface treatments, 34 materials and 13 cut-out motifs. The released model (r3) was trained for 15k steps at batch size 48.

## Watertightness

- **By construction:**
  - Solid vases are stitched into one closed surface.
  - Vases with openings are meshed by marching cubes on a signed-distance field of the wall. The wall thickness accounts for slope, so it never gets too thin to mesh.
  - A connectivity check rejects any cut-out pattern that would leave loose pieces.
- **By test:** every mesh is checked to be watertight, have positive volume and be a single body.
  - 210/210 evaluation meshes passed.
  - 86/86 passed after clean-up.
  - The printed vase needed no repair.

## Usage

```bash
pip install -r requirements.txt
mkdir -p cyl/runs/r3 && gh release download v1.0 -R An-Axolotl/prompt-2-diffusion-ceramics-generation -p vase_r3_ema.pt -O cyl/runs/r3/ckpt.pt
cd cyl
python generate.py "white sphere orb with horizontal slices" --n 4   # PNG + GLB + STL
```

The weights ([v1.0 release](https://github.com/An-Axolotl/prompt-2-diffusion-ceramics-generation/releases/tag/v1.0)) are 506 MB, and CLIP downloads automatically. To train from scratch, run `python makedata.py 50000 data/v3` and then `python train.py --data data/v3 --out runs/r3 --steps 15000 --bs 48 --gc`.

## Repository map

```
cyl/
  vasegen.py     generator, captions, watertight meshing
  makedata.py    builds the training set
  train.py       model, training, sampler
  generate.py    prompt -> GLB / STL
  postproc.py    symmetry + smoothing
  clean.py       handles, wraps, rims
  cutouts.py     code-drawn hole patterns
  render.py      preview renderer
  gallery.py, export_pick.py, evalgen.py, ...   batch, export, evaluation
prompts.py, clipscore.py                        eval prompts, CLIP scores
figure10.py, video/, assets/                   README media
```

## License

MIT
