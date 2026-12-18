# Prompt-to-Diffusion Ceramics Generation

Text-to-3D vase generation with a diffusion model that outputs **watertight, 3D-printable meshes**.

<p align="center">
  <img src="assets/prompt_to_print.gif" width="760" alt="Prompt, diffusion, watertight mesh, 3D print">
</p>

**Example.** The prompt *"ivory and gold lustre teardrop vase"* is denoised over 50 steps into a cylinder map. The map is meshed into one closed body, exported as a 200 mm STL and printed in PLA on a Bambu Lab P1S. The GIF replays the exact sampling run behind the printed vase.

<p align="center">
  <img src="assets/examples.png" width="900" alt="Example prompts and generated vases">
</p>

## How it works

1. **Representation.** A vase is stored as a 10 × 128 × 128 *cylinder map* over height *z* and angle *θ*. The channels hold:
   - outer radius
   - surface colour (RGB)
   - a wall mask for openings and cut rims
   - interior colour (RGB)
   - an outer-shell offset and its mask

   Every map describes a surface of revolution with relief. That keeps the output in a space that can always be meshed and printed.
2. **Model.** A 126 M-parameter conditional UNet (`diffusers` `UNet2DConditionModel`) with cross-attention on frozen CLIP ViT-L/14 text embeddings.
   - Convolutions wrap around in *θ*, so the seam is continuous.
   - Training uses v-prediction with a cosine noise schedule, EMA weights and bf16.
   - Sampling uses DPM-Solver++ with 50 steps and classifier-free guidance 2.0, at about 1 s per vase.
3. **Post-processing**, all deterministic (`postproc.py`, `clean.py`, `cutouts.py`):
   - Rotational symmetry is restored.
   - Surface noise is smoothed while repeating relief is kept: ribs, flutes, throwing lines.
   - Handles are removed, and petal wraps are merged into the wall.
   - Hole patterns are drawn by code, not by the network, and only when the prompt asks for them: slices, spirals, stars, triangles, lattices and others.
4. **Meshing** (`vasegen.to_mesh`): the map becomes a triangle mesh scaled to the requested height. It is exported as GLB (with colour) and STL (for printing).

## Training data

The training set is fully synthetic. `vasegen.py` is a procedural generator; each sample is a cylinder map plus a caption composed from its parameters. It covers:
- 51 profile families
- 26 Greek, Roman and Chinese period forms
- 25 surface treatments (ribs, flutes, spirals, facets, throwing lines, hammered, …)
- 34 materials and glazes
- 13 cut-out motifs, plus lattices, slots and petal or zigzag rims

The released model (`r3`) was trained for 15k steps at batch size 48 on 50,000 generated vases, starting from an earlier 8-channel model. Run `python makedata.py 50000 data/v3` to regenerate the data.

## Watertightness

- **By construction.**
  - Solid vases are meshed directly from the map. The outer wall, inner wall, rim and base are stitched into one closed 2-manifold.
  - Vases with openings (cut rims, cut-outs) are built as a voxel signed-distance field of the wall and extracted with marching cubes, which always gives closed surfaces. The wall thickness accounts for the local slope, so shoulders and necks never thin below one voxel.
  - Before meshing, a connectivity check makes sure no part of the wall can fall off. If a cut-out pattern would leave loose pieces, the pattern is skipped and the wall stays solid.
- **By test.** Every exported mesh is checked with `trimesh` for three things: it is watertight, its volume is positive, and it is exactly one connected body.
  - 210/210 evaluation meshes passed (70 prompts × 3 seeds).
  - 86/86 meshes passed after the full clean-up pipeline.
  - The printed example passed and printed without repair.

## Usage

```bash
pip install -r requirements.txt
cd cyl
python generate.py "white sphere orb with horizontal slices" --n 4 --out gen   # PNG + GLB + STL per sample
python gallery.py --out ../results/gallery                                       # 50 built-in prompts; --prompts list.json for your own
python export_pick.py ../results/gallery 9 --height_mm 200                      # STL/GLB of one gallery vase
```

Pretrained weights (r3, EMA UNet, 506 MB) are attached to the [v1.0 release](https://github.com/An-Axolotl/prompt-2-diffusion-ceramics-generation/releases/tag/v1.0). The CLIP text encoder (`openai/clip-vit-large-patch14`) downloads automatically.

```bash
mkdir -p cyl/runs/r3
gh release download v1.0 -R An-Axolotl/prompt-2-diffusion-ceramics-generation -p vase_r3_ema.pt -O cyl/runs/r3/ckpt.pt
```

Generated training data is not stored in the repository. To train from scratch:

```bash
python makedata.py 50000 data/v3
python train.py --data data/v3 --out runs/r3 --steps 15000 --bs 48 --gc
```

## Repository map

```
cyl/
  vasegen.py          procedural vase generator, captions, and map -> mesh (watertight meshing)
  makedata.py         builds the synthetic training set (maps + captions)
  train.py            UNet + CLIP text encoder, training loop, sampler
  generate.py         prompt -> sampled maps -> clean-up -> PNG / GLB / STL
  postproc.py         symmetry restoration and relief-preserving smoothing
  clean.py            no holes / no handles, wrap merging, smoothing, smooth rims
  cutouts.py          code-drawn hole patterns (slices, spirals, motifs, lattices, cages)
  render.py           fast GPU preview renderer for cylinder maps
  gallery.py          batch galleries from a prompt list
  export_pick.py      export one gallery vase to GLB / STL
  evalgen.py          renders the evaluation prompts across seeds
  blender_meshshot.py Blender renders of exported meshes
  testfeatures.py, cutout_check.py, cutout_sheet.py   feature and cut-out mesh checks
prompts.py            evaluation prompt sets
clipscore.py          CLIP similarity / retrieval evaluation
figure10.py, make_gif.py   README figure and animation
assets/               README media
```

## License

MIT. See [LICENSE](LICENSE).
