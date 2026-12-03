#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
"""Generate a synthetic shallow-cumulus field for the viewer.

    uv run generate_synthetic.py            # or: python3 generate_synthetic.py (needs numpy and scipy)
    uv run generate_synthetic.py --seed 7

The clouds are made up, not model output: a population of plumes with flat bases, a power-law size spread, wind
shear, cauliflower edges from periodic fractal noise, and liquid water rising with height above the base. The tile
is periodic in x and y.

Writes data/ (every .u8/.u16 is written gzipped, as .gz; the page decompresses it with DecompressionStream):
  field.json              shapes, spacings, corner, encodings, sun direction, file names
  qcl_12p5.u8  qcl_25.u8  8-bit, qcl = QCL_MAX * (v/255)^2 (g/kg); x fastest, then y, then z
  sun_12p5.u8  sun_25.u8  8-bit, column integral towards the sun = SUN_MAX * (v/255)^2 (g/kg m); same layout
  dist_12p5.u8 dist_25.u8 empty-space distance per 4^3-voxel block (voxels, 0..124), 1 byte each, same layout
  labels_25.u16           cloud id per 25 m voxel (0 = clear), grown one voxel into clear air
  footprint.u16           id of the cloud with most cells in each 12.5 m column
  clouds.json             per cloud: id, volume, centre, bounding box, peak qcl
The 25 m set is the 12.5 m set averaged 2x2x2 (qcl and sun); its distance field is recomputed.
"""
import argparse
import gzip
import json
import os

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
NX, NY, NZ = 512, 512, 192
DX = 12.5                     # m
CORNER = (0.0, 0.0, 250.0)    # m: the tile's lower corner
QCL_MAX = 2.0                 # g/kg
SUN_MAX = 1000.0              # g/kg m
BLOCK = 4
SUN_ELEV_AZ = (15.0, 30.0)    # degrees
MIN_VOXELS = 50
LABEL_Q = 0.01                # g/kg: cloud threshold (labels, specks)


# ---------------------------------------------------------------------------------------------------- the field

def fractal_noise(rng, shape, spacing, lo_m, hi_m, slope=-1.5):
    """Periodic Gaussian noise with power ~ k^slope between wavelengths hi_m and lo_m, unit standard deviation."""
    kx = np.fft.fftfreq(shape[0], spacing)[:, None, None]
    ky = np.fft.fftfreq(shape[1], spacing)[None, :, None]
    kz = np.fft.rfftfreq(shape[2], spacing)[None, None, :]
    k = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2).astype(np.float32)
    amp = np.where((k >= 1.0 / hi_m) & (k <= 1.0 / lo_m), np.maximum(k, 1e-6) ** (slope / 2.0), 0.0).astype(np.float32)
    spec = (rng.standard_normal(amp.shape, np.float32) + 1j * rng.standard_normal(amp.shape, np.float32)) * amp
    n = np.fft.irfftn(spec, s=shape, axes=(0, 1, 2)).astype(np.float32)
    return n / n.std()


def place_clouds(rng, n_target):
    """(x, y, radius, depth, base) per cloud: power-law radii, few overlaps, base near 600 m."""
    clouds = []
    lx, ly = NX * DX, NY * DX
    tries = 0
    while len(clouds) < n_target and tries < 20000:
        tries += 1
        u = rng.random()
        r = 60.0 * (1 - u * (1 - (60.0 / 520.0) ** 1.6)) ** (-1 / 1.6)   # Pareto between 60 and 520 m
        x, y = rng.random() * lx, rng.random() * ly
        ok = True
        for (cx, cy, cr, *_) in clouds:
            ddx = (x - cx + lx / 2) % lx - lx / 2
            ddy = (y - cy + ly / 2) % ly - ly / 2
            if np.hypot(ddx, ddy) < 0.85 * (r + cr):
                ok = False
                break
        if not ok:
            continue
        depth = min(r * rng.uniform(1.2, 2.6) + 80.0, 1900.0)
        base = 600.0 + rng.normal(0.0, 20.0)
        clouds.append((x, y, r, depth, base))
    return clouds


def build_field(seed, n_clouds):
    rng = np.random.default_rng(seed)
    print("noise...")
    noise = fractal_noise(rng, (NX, NY, NZ), DX, 50.0, 600.0, slope=-3.0)
    print("clouds...")
    q = np.zeros((NX, NY, NZ), np.float32)
    shear = np.array([0.35, 0.12])   # m of horizontal lean per m of height
    gamma = 2.1e-3                   # g/kg of liquid water per m above the base (roughly adiabatic)
    zc = CORNER[2] + (np.arange(NZ) + 0.5) * DX
    for (x0, y0, r, depth, base) in place_clouds(rng, n_clouds):
        k0 = int(np.floor((base - CORNER[2]) / DX))
        k1 = min(NZ, int(np.ceil((base + depth * 1.25 - CORNER[2]) / DX)))
        lean = shear * depth * 1.25
        reach = r * 1.7 + 60.0
        i_lo = int(np.floor((min(x0, x0 + lean[0]) - reach - CORNER[0]) / DX))
        i_hi = int(np.ceil((max(x0, x0 + lean[0]) + reach - CORNER[0]) / DX))
        j_lo = int(np.floor((min(y0, y0 + lean[1]) - reach - CORNER[1]) / DX))
        j_hi = int(np.ceil((max(y0, y0 + lean[1]) + reach - CORNER[1]) / DX))
        ii = np.arange(i_lo, i_hi)
        jj = np.arange(j_lo, j_hi)
        kk = np.arange(k0, k1)
        X = (CORNER[0] + (ii + 0.5) * DX)[:, None, None]
        Y = (CORNER[1] + (jj + 0.5) * DX)[None, :, None]
        Z = zc[kk][None, None, :]
        dz = Z - base
        h = dz / depth
        # Shape: a column that widens a little from the flat base up to h = 0.35, capped by a half-ellipsoid.
        # s0 ~ distance (m) inside the surface; the noise moves the surface by up to +-edge, only near it.
        rr = np.hypot(X - (x0 + shear[0] * dz), Y - (y0 + shear[1] * dz))
        hz = np.clip((h - 0.35) / 0.65, 0.0, None)
        rad = r * np.where(h < 0.35, 0.75 + 0.25 * h / 0.35, 1.0)
        rho = np.sqrt((rr / rad) ** 2 + hz ** 2)
        s0 = np.where(h < 0.35, rad - rr, r * (1.0 - rho))
        wi, wj = ii % NX, jj % NY
        nz_local = noise[np.ix_(wi, wj, kk)]
        edge = 0.22 * r + 40.0
        taper = np.clip(1.0 + s0 / edge, 0.0, 1.0) * np.clip(1.0 - s0 / (2 * edge), 0.0, 1.0)
        s = (s0 + edge * np.clip(nz_local, -2.0, 2.0) * 0.5 * taper) / r
        s = np.where(dz >= 0, s, -1.0)           # flat base
        lwc = gamma * np.maximum(dz, 0) * (0.45 + 0.55 * np.clip(s / 0.5, 0, 1))
        qc = np.where(s > 0, lwc * np.clip(s / 0.08, 0, 1), 0.0).astype(np.float32)
        sub = q[np.ix_(wi, wj, kk)]
        q[np.ix_(wi, wj, kk)] = np.maximum(sub, qc)
    q[q < LABEL_Q] = 0.0
    q = np.minimum(q, 0.97 * QCL_MAX)
    # Drop specks (fewer than MIN_VOXELS connected voxels, across the periodic edges too): noise leaves a few
    # beside the clouds. Same threshold as the labelling, so every labelled cloud is at least MIN_VOXELS.
    lab, _ = label_clouds(q)
    sizes = np.bincount(lab.ravel())
    small = sizes < MIN_VOXELS
    small[0] = False
    q[small[lab]] = 0.0
    return q


# ---------------------------------------------------------------------------------------------- derived fields

def sun_vector(elevation_deg, azimuth_deg):
    """Unit vector towards the sun (field axes): a light with pitch -elevation and yaw azimuth shines along minus this."""
    e, a = np.radians(elevation_deg), np.radians(azimuth_deg)
    return np.array([-np.cos(e) * np.cos(a), -np.cos(e) * np.sin(a), np.sin(e)])


def _shift_bilinear(a, sx, sy):
    ix, fx = int(np.floor(sx)), sx - np.floor(sx)
    iy, fy = int(np.floor(sy)), sy - np.floor(sy)
    a = np.roll(a, (-ix, -iy), axis=(0, 1))
    b = (1 - fx) * a + fx * np.roll(a, -1, axis=0)
    return (1 - fy) * b + fy * np.roll(b, -1, axis=1)


def sun_column(q, spacing, sun):
    """Integral of q from each voxel centre towards the sun, out of the top of the tile (g/kg m); periodic in x, y."""
    nx, ny, nz = q.shape
    sx, sy = sun[0] / sun[2], sun[1] / sun[2]     # voxels per layer (cubic voxels)
    ds = spacing / sun[2]
    substeps = max(2, int(np.ceil(np.hypot(sx, sy))) + 1)
    tau = np.zeros_like(q)
    above = np.zeros((nx, ny), np.float32)
    for k in range(nz - 1, -1, -1):
        upper = q[:, :, k + 1] if k + 1 < nz else np.zeros((nx, ny), np.float32)
        seg = np.zeros((nx, ny), np.float32)
        for m in range(substeps):
            s = (m + 0.5) / substeps
            seg += (1 - s) * _shift_bilinear(q[:, :, k], s * sx, s * sy) + s * _shift_bilinear(upper, s * sx, s * sy)
        tau[:, :, k] = seg * (ds / substeps) + _shift_bilinear(above, sx, sy)
        above = tau[:, :, k]
    return tau


def _dilate(occ):
    """Chessboard dilation by one cell: periodic in x and y, not in z."""
    out = occ.copy()
    for axis in (0, 1):
        out = out | np.roll(out, 1, axis) | np.roll(out, -1, axis)
    up = np.zeros_like(out)
    up[:, :, 1:] = out[:, :, :-1]
    down = np.zeros_like(out)
    down[:, :, :-1] = out[:, :, 1:]
    return out | up | down


def block_distance(q, block=BLOCK, max_blocks=32):
    """Per block of block^3 voxels: voxels a ray may advance in any direction without reaching cloud (0 next to
    cloud). A block is occupied if any voxel within one voxel of it is nonzero (trilinear footprint)."""
    nx, ny, nz = q.shape
    occ = _dilate(q > 0).reshape(nx // block, block, ny // block, block, nz // block, block).any(axis=(1, 3, 5))
    dist = np.full(occ.shape, max_blocks, np.int32)
    dist[occ] = 0
    reached = occ
    for d in range(1, max_blocks):
        grown = _dilate(reached)
        dist[grown & ~reached] = d
        reached = grown
        if reached.all():
            break
    return (np.maximum(dist - 1, 0) * block).astype(np.uint8)


def label_clouds(q, threshold=LABEL_Q):
    """26-connected regions of q > threshold, merged across the periodic faces; ids 1..n by size (1 = largest)."""
    lab, n = ndimage.label(q >= threshold, structure=np.ones((3, 3, 3)))
    parent = np.arange(n + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for axis in (0, 1):
        a = np.take(lab, 0, axis=axis)
        b = np.take(lab, -1, axis=axis)
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                bb = np.roll(b, da, axis=0)
                if db:  # shift along the second face axis without wrapping it (z is not periodic)
                    bb = np.roll(bb, db, axis=1)
                    if db > 0:
                        bb[:, :db] = 0
                    else:
                        bb[:, db:] = 0
                m = (a > 0) & (bb > 0)
                for x, y in zip(a[m], bb[m]):
                    rx, ry = find(x), find(y)
                    if rx != ry:
                        parent[max(rx, ry)] = min(rx, ry)
    roots = np.array([find(i) for i in range(n + 1)])
    lab = roots[lab]
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    order = ids[np.argsort(-counts)]
    remap = np.zeros(n + 1, dtype=np.int32)
    remap[order] = np.arange(1, len(order) + 1)
    return remap[lab], len(order)


def grow_labels(lab):
    """Labels grown by one voxel (periodic in x, y) into clear air, so a trilinear sample of a cloud's faint edge
    carries its id."""
    padded = np.pad(lab, ((1, 1), (1, 1), (1, 1)), mode="wrap")
    padded[:, :, 0] = 0
    padded[:, :, -1] = 0
    grown = ndimage.grey_dilation(padded, size=(3, 3, 3))[1:-1, 1:-1, 1:-1]
    return np.where(lab > 0, lab, grown)


def _unwrap(idx, n):
    """Shift periodic indices of one cloud so it is contiguous (it may straddle the tile edge)."""
    occupied = np.zeros(n, bool)
    occupied[np.unique(idx)] = True
    if occupied.all() or not (occupied[0] and occupied[-1]):
        return idx
    empty = np.where(~occupied)[0]
    gaps = np.split(empty, np.where(np.diff(empty) != 1)[0] + 1)
    start = max(gaps, key=len)[-1] + 1
    return np.where(idx >= start, idx - n, idx)


def cloud_table(q, lab, n):
    cx, cy, cz = CORNER
    objs = np.argsort(lab.ravel(), kind="stable")
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    starts = np.r_[0, np.cumsum(counts)]
    table = []
    for cid in range(1, n + 1):
        flat = objs[starts[cid]:starts[cid + 1]]
        i, j, k = np.unravel_index(flat, lab.shape)
        iu, ju = _unwrap(i, NX), _unwrap(j, NY)
        table.append({"id": cid, "volume_km3": len(flat) * DX ** 3 / 1e9,
                      "centre_m": [float(cx + (iu.mean() + 0.5) * DX), float(cy + (ju.mean() + 0.5) * DX),
                                   float(cz + (k.mean() + 0.5) * DX)],
                      "bbox_min_m": [float(cx + iu.min() * DX), float(cy + ju.min() * DX), float(cz + k.min() * DX)],
                      "bbox_max_m": [float(cx + (iu.max() + 1) * DX), float(cy + (ju.max() + 1) * DX),
                                     float(cz + (k.max() + 1) * DX)],
                      "qmax_gkg": float(q[i, j, k].max())})
    return table


def footprint(lab, n):
    """Per column, the id of the cloud with most cells in it (0 = clear)."""
    nx, ny, _ = lab.shape
    fp = np.zeros((nx, ny), np.uint16)
    cols = np.argwhere(lab > 0)
    ids = lab[lab > 0]
    key = (cols[:, 0] * ny + cols[:, 1]).astype(np.int64) * (n + 1) + ids
    uk, uc = np.unique(key, return_counts=True)
    col, cid = np.divmod(uk, n + 1)
    order = np.lexsort((-uc, col))
    col, cid = col[order], cid[order]
    first = np.r_[True, col[1:] != col[:-1]]
    fp.ravel()[col[first]] = cid[first]
    return fp


# ------------------------------------------------------------------------------------------------------- output

def encode(a, vmax):
    return np.rint(255.0 * np.sqrt(np.clip(a, 0.0, vmax) / vmax)).astype(np.uint8)


def decode(v, vmax):
    return (vmax * (v.astype(np.float32) / 255.0) ** 2).astype(np.float32)


def coarsen2(a):
    nx, ny, nz = a.shape
    return a.reshape(nx // 2, 2, ny // 2, 2, nz // 2, 2).mean(axis=(1, 3, 5), dtype=np.float32)


def write_arr(name, a):
    """a (x, y, z) -> bytes with x fastest, gzipped."""
    path = os.path.join(OUT, name + ".gz")
    raw = np.ascontiguousarray(a.transpose(2, 1, 0)).tobytes()
    with gzip.GzipFile(path, "wb", compresslevel=9, mtime=0) as f:
        f.write(raw)
    print(f"  {name}.gz: {len(raw) / 1e6:.1f} MB raw -> {os.path.getsize(path) / 1e6:.2f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--clouds", type=int, default=110, help="number of clouds to try to place")
    args = ap.parse_args()

    q = build_field(args.seed, args.clouds)
    sun = sun_vector(*SUN_ELEV_AZ)
    print("sun column...")
    s = sun_column(q, DX, sun)
    print(f"qcl max {q.max():.3f} g/kg, sun max {s.max():.1f} g/kg m (encoded values clip at {SUN_MAX}), "
          f"cloud fraction {np.mean((q > 0).any(axis=2)):.1%}")
    os.makedirs(OUT, exist_ok=True)
    sets = {}
    for label, factor in (("12p5", 1), ("25", 2)):
        qq, ss = (q, s) if factor == 1 else (coarsen2(q), coarsen2(s))
        spacing = [DX * factor] * 3
        q8, s8 = encode(qq, QCL_MAX), encode(ss, SUN_MAX)
        dist = block_distance(decode(q8, QCL_MAX))   # from what the shader sees (the quantised field)
        print(f"{label}: shape {q8.shape}, spacing {spacing[0]} m, cloudy voxels {np.count_nonzero(q8) / q8.size:.2%}")
        write_arr(f"qcl_{label}.u8", q8)
        write_arr(f"sun_{label}.u8", s8)
        write_arr(f"dist_{label}.u8", dist)
        sets[label] = {"shape": list(q8.shape), "dist_shape": list(dist.shape), "spacing_m": spacing,
                       "qcl": f"qcl_{label}.u8", "sun": f"sun_{label}.u8", "dist": f"dist_{label}.u8"}

    print("labels...")
    lab, n = label_clouds(q)
    if n > 65535:
        raise ValueError(f"{n} clouds: too many for 16-bit ids")
    lab25 = grow_labels(lab).astype(np.uint16).reshape(NX // 2, 2, NY // 2, 2, NZ // 2, 2).max(axis=(1, 3, 5))
    fp = footprint(lab, n)
    write_arr("labels_25.u16", lab25)
    write_arr("footprint.u16", fp[:, :, None])
    with open(os.path.join(OUT, "clouds.json"), "w") as f:
        json.dump(cloud_table(q, lab, n), f)
    out = {"seq": f"synthetic_seed{args.seed}", "corner_m": list(CORNER), "block": BLOCK, "qcl_max": QCL_MAX,
           "sun_max": SUN_MAX, "encoding": "v8 = round(255 sqrt(x / max)); x = max (v8/255)^2",
           "sun_dir": [float(v) for v in sun], "sun_elevation_azimuth_deg": list(SUN_ELEV_AZ), "sets": sets,
           "labels": {"file": "labels_25.u16", "shape": list(lab25.shape)},
           "footprint": {"file": "footprint.u16", "shape": [NX, NY]}}
    with open(os.path.join(OUT, "field.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{n} clouds; wrote {OUT}")


if __name__ == "__main__":
    main()
