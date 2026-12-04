# cloud-viz

A miniature field of shallow cumulus clouds (1:5000, on a table), ray-marched in the browser with WebGL2. In a WebXR headset
(such as a Meta Quest 3) you can walk round it in VR, or stand it in your room in AR. On a desktop, phone or iPad you can orbit
it with the mouse or touch.

**Live page:** https://markmuetz.github.io/cloud-viz/

The clouds are one snapshot of a large-eddy simulation of BOMEX trade-wind cumulus. Data: Dan Shipley, created as part of the ParaChute research programme using MONC.

A plain page: no dependencies, no build step, no external requests.

## Use

- **Flat browser:** drag to orbit, wheel or pinch to zoom, tap a cloud to select it (tap elsewhere to clear). The
  *Full screen* button (top right of the view) fills the screen, also on an iPad.
- **iPad / iPhone without browser bars:** in Safari, Share, then *Add to Home Screen*; opened from the home screen the page runs
  full screen.
- **Quest:** open the live page in the Quest browser, press *Enter VR* or *Enter AR*. Point a controller or hand at a cloud
  and pull the trigger / pinch to select it; squeeze the grip to bring the table in front of you again.
- A selected cloud is tinted magenta, its footprint is drawn on the sea and a card gives its base, top, volume and peak
  liquid water.

URL parameters: `scale=1|0.7|0.5|0.35` (cloud buffer scale), `adaptive=1` (steps the scale from measured frame intervals in VR),
`data=25` (the 25 m data instead of 12.5 m), `ffr=0..1` (fixed foveation), `fps=72` (requested rate), `xrscale=1` (framebuffer
scale), `stereo=1` (two offset eyes on a flat page), `view=standing|lean|side|inside`, `sel=<id>` (select a cloud at start),
`shot=1` (hide the controls). Example: `?scale=0.5&data=25&adaptive=1`.

The page also has a GPU benchmark (scroll down) that times the ray marcher at fixed sizes and views.

## The data

`data/` holds a 6.4 x 6.4 x 2.4 km tile, periodic in x and y, at 12.5 m (512 x 512 x 192) and at 25 m (2 x 2 x 2 average).
Every `.u8`/`.u16` file is gzipped (`.gz`; the page decompresses it with `DecompressionStream`), laid out x fastest, then y, then z:

- `qcl_*.u8`: liquid water, 8-bit square-root encoded: qcl = `qcl_max` (v/255)^2 g/kg.
- `sun_*.u8`: the column integral of qcl from each voxel towards the sun, = `sun_max` (v/255)^2 g/kg m (for shadows).
- `dist_*.u8`: per 4^3-voxel block, the distance (voxels) a ray may advance without reaching cloud (empty-space skipping).
- `labels_25.u16`: cloud id per 25 m voxel (0 = clear), grown one voxel into clear air; `footprint.u16`: per 12.5 m column,
  the id of the cloud with most cells in it.
- `clouds.json`: per cloud, its id, volume, centre, bounding box and peak qcl. `field.json`: shapes, spacings, corner,
  encodings, sun direction and file names.

## Run locally

WebXR needs https or `localhost`:

    python3 -m http.server 8791 --bind 127.0.0.1

then open http://127.0.0.1:8791/. To use a local copy on a Quest over USB: `adb reverse tcp:8791 tcp:8791`, then open
`http://localhost:8791/` in the Quest browser.

## What the marcher does

Coarse and fine steps with back-up, a 1-voxel fine step, empty-space skipping from the block distance field, a mip level from the
pixel footprint, the precomputed sun column for shadows, three octaves of multiple scattering, dual-lobe Henyey-Greenstein phase,
an early exit at 0.003 transmittance and per-pixel jitter. In VR each eye is marched into a smaller buffer (`scale`) and
composited.

## Licence

The code is under the MIT licence (`LICENSE`). The data in `data/` are © Dan Shipley under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see `data/README.md` for how to credit them).
