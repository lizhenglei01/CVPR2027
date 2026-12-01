#!/usr/bin/env python3
"""Create source-CT review images and heuristic leads without editing a submission.

Requires numpy, scipy, and matplotlib. The component list is a navigation aid,
not a tumor detector or a clinical interpretation.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi


DTYPES = {2: 'u1', 4: 'i2', 8: 'i4', 16: 'f4', 64: 'f8', 256: 'i1', 512: 'u2', 768: 'u4'}


def read_nifti(path: Path):
    raw = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
    if len(raw) < 352:
        raise ValueError(f'Incomplete NIfTI file: {path}')
    endian = '<' if struct.unpack('<I', raw[:4])[0] == 348 else '>'
    if struct.unpack(endian + 'I', raw[:4])[0] != 348:
        raise ValueError(f'Expected a NIfTI-1 header: {path}')
    dim = struct.unpack(endian + '8h', raw[40:56])
    if dim[0] != 3:
        raise ValueError('This review tool expects a three-dimensional NIfTI')
    shape = tuple(int(value) for value in dim[1:4])
    datatype = struct.unpack(endian + 'h', raw[70:72])[0]
    if datatype not in DTYPES:
        raise ValueError(f'Unsupported NIfTI datatype: {datatype}')
    dtype = np.dtype(endian + DTYPES[datatype])
    offset = int(struct.unpack(endian + 'f', raw[108:112])[0])
    size = int(np.prod(shape)) * dtype.itemsize
    if offset < 348 or offset + size > len(raw):
        raise ValueError(f'Incomplete NIfTI payload: {path}')
    array = np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)),
                          offset=offset).reshape(shape, order='F').copy()
    slope, intercept = struct.unpack(endian + '2f', raw[112:120])
    if slope not in (0, 1):
        array = array.astype(np.float32) * slope + intercept
    elif intercept:
        array = array.astype(np.float32) + intercept
    spacing = tuple(float(value) for value in struct.unpack(endian + '8f', raw[76:108])[1:4])
    sform = np.array([struct.unpack(endian + '4f', raw[start:start + 16])
                      for start in (280, 296, 312)] + [(0, 0, 0, 1)], dtype=float)
    if not np.any(sform[:3]):
        sform = np.diag([*spacing, 1.0])
    return array, {'shape': shape, 'spacing': spacing, 'affine': sform.tolist()}


def input_hash(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def add_overlay(ax, ct, labels, center, title, *, window):
    ax.imshow(ct.T, origin='lower', cmap='gray', vmin=window[0], vmax=window[1])
    for number, color in ((1, 'lime'), (2, 'red'), (3, 'cyan'), (4, 'magenta')):
        mask = labels == number
        if mask.any() and not mask.all():
            ax.contour(mask.T, levels=[.5], colors=[color], linewidths=.5)
    if center is not None:
        ax.plot(center[0], center[1], marker='+', color='yellow', markersize=8)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def write_atlas(ct, seg, liver, out: Path, window):
    z_values = np.flatnonzero(liver.any(axis=(0, 1)))
    if not len(z_values):
        raise ValueError('No liver label found; inspect the segmentation before using this tool')
    samples = np.unique(np.rint(np.linspace(z_values[0], z_values[-1], 24)).astype(int))
    fig, axes = plt.subplots(4, 6, figsize=(18, 14))
    for ax, z in zip(axes.ravel(), samples):
        add_overlay(ax, ct[:, :, z], seg[:, :, z], None, f'axial z={z}', window=window)
    for ax in axes.ravel()[len(samples):]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out / 'axial_atlas.png', dpi=110)
    plt.close(fig)
    return [int(value) for value in samples]


def write_mpr(ct, seg, center, out: Path, name: str, window):
    x, y, z = (int(round(value)) for value in center)
    x0, x1 = max(0, x - 70), min(ct.shape[0], x + 71)
    y0, y1 = max(0, y - 90), min(ct.shape[1], y + 91)
    z0, z1 = max(0, z - 22), min(ct.shape[2], z + 23)
    views = [(ct[x0:x1, y0:y1, z], seg[x0:x1, y0:y1, z],
              (x - x0, y - y0), 'axial'),
             (ct[x0:x1, y, z0:z1], seg[x0:x1, y, z0:z1],
              (x - x0, z - z0), 'coronal'),
             (ct[x, y0:y1, z0:z1], seg[x, y0:y1, z0:z1],
              (y - y0, z - z0), 'sagittal')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, (image, labels, cross, title) in zip(axes, views):
        add_overlay(ax, image, labels, cross, title, window=window)
    fig.suptitle(f'{name} at source voxel ({x}, {y}, {z})', fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f'{name}.png', dpi=130)
    plt.close(fig)


def review(ct_path: Path, segmentation_path: Path, out: Path, *, top: int, window):
    out.mkdir(parents=True, exist_ok=True)
    ct, ct_meta = read_nifti(ct_path)
    seg, seg_meta = read_nifti(segmentation_path)
    if ct.shape != seg.shape or not np.allclose(ct_meta['affine'], seg_meta['affine'], atol=1e-3):
        raise ValueError('CT and segmentation must have the same voxel geometry')
    liver = np.isin(seg, [1, 2])
    axial_slices = write_atlas(ct, seg, liver, out, window)
    bounds = ndi.find_objects(liver.astype(np.uint8))[0]
    if bounds is None:
        raise ValueError('No liver label found')
    region = ct[bounds].astype(np.float32)
    interior = ndi.binary_erosion(liver[bounds], iterations=3)
    # This threshold produces review leads only. Contrast phase and vessels can
    # create larger components than a genuine target.
    liver_values = region[interior]
    high_hu = float(np.median(liver_values) - 35)
    smoothed = ndi.gaussian_filter(region, sigma=(1.2, 1.2, .5))
    low_density = interior & (smoothed > 20) & (smoothed < high_hu)
    components, count = ndi.label(low_density)
    sizes = np.bincount(components.ravel())
    objects = ndi.find_objects(components)
    voxel_ml = float(np.prod(ct_meta['spacing']) / 1000)
    leads = []
    for identity in (np.argsort(sizes[1:])[::-1][:top] + 1):
        if sizes[identity] < 50:
            continue
        slices = objects[identity - 1]
        local = components[slices] == identity
        points = np.argwhere(local)
        origin = np.array([s.start + b.start for s, b in zip(slices, bounds)])
        center = np.round(points.mean(axis=0) + origin, 1)
        low = (points.min(axis=0) + origin).tolist()
        high = (points.max(axis=0) + origin).tolist()
        name = f'lead_{len(leads) + 1:02d}'
        write_mpr(ct, seg, center, out, name, window)
        leads.append({'name': name, 'center_voxel': center.tolist(),
                      'bbox_voxel_inclusive': [low, high],
                      'threshold_component_voxels': int(sizes[identity]),
                      'threshold_component_ml': round(float(sizes[identity] * voxel_ml), 3),
                      'mean_hu': round(float(region[slices][local].mean()), 1),
                      'mpr': f'{name}.png'})
    target = seg == 2
    target_components, target_count = ndi.label(target)
    target_sizes = np.bincount(target_components.ravel())
    target_inventory = []
    for identity in (np.argsort(target_sizes[1:])[::-1][:10] + 1):
        points = np.argwhere(target_components == identity)
        center = np.round(points.mean(axis=0), 1)
        name = f'label2_component_{len(target_inventory) + 1:02d}'
        write_mpr(ct, seg, center, out, name, window)
        target_inventory.append({
            'component_id': int(identity), 'voxels': int(target_sizes[identity]),
            'volume_ml': round(float(target_sizes[identity] * voxel_ml), 3),
            'center_voxel': center.tolist(),
            'bbox_voxel_inclusive': [points.min(axis=0).tolist(),
                                     points.max(axis=0).tolist()],
            'mpr': f'{name}.png',
        })
    if target.any():
        target_center = np.argwhere(target).mean(axis=0)
        write_mpr(ct, seg, target_center, out, 'current_label2', window)
    summary = {
        'ct_sha256': input_hash(ct_path),
        'segmentation_sha256': input_hash(segmentation_path),
        'shape': list(ct.shape), 'spacing_mm': list(ct_meta['spacing']),
        'current_label2_voxels': int(target.sum()),
        'current_label2_ml': round(float(target.sum() * voxel_ml), 3),
        'current_label2_component_count': int(target_count),
        'current_label2_components': target_inventory,
        'current_label2_mpr': 'current_label2.png' if target.any() else None,
        'axial_atlas': 'axial_atlas.png', 'axial_slice_indices': axial_slices,
        'heuristic_high_hu': round(high_hu, 1), 'leads': leads,
        'interpretation_limit': ('Low-attenuation components are review leads, not target labels. '
                                 'Inspect every plausible region against raw CT continuity, '
                                 'vessel anatomy, liver containment, and the task document. '
                                 'This tool cannot establish tumor identity or exclude a target '
                                 'that is outside the current liver mask.'),
    }
    (out / 'review.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ct', type=Path, required=True)
    parser.add_argument('--seg', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--top', type=int, default=8)
    parser.add_argument('--window', type=float, nargs=2, default=[50, 220])
    args = parser.parse_args()
    if not 1 <= args.top <= 20:
        parser.error('--top must be between 1 and 20')
    result = review(args.ct, args.seg, args.out, top=args.top, window=args.window)
    print(json.dumps({'review': str(args.out / 'review.json'),
                      'leads': len(result['leads']),
                      'current_label2_voxels': result['current_label2_voxels']}))


if __name__ == '__main__':
    main()
