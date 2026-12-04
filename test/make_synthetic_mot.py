#!/usr/bin/env python3
"""Generate a synthetic MOTChallenge sequence for tracker evaluation.

Writes <out>/seqinfo.ini, <out>/gt/gt.txt, <out>/det/det.txt and
<out>/det/feat.txt. Ground truth boxes exist on every frame; detections are
jittered, randomly dropped, missing during occlusion windows, and polluted with
false positives.

feat.txt holds one pseudo Re-ID embedding per detection, in det.txt order, as
`frame,det_index,f1,...,fN`. Each ground-truth object owns a fixed base vector
plus per-frame noise, so appearance is informative but not perfect; false
positives get a random vector. It is only there to exercise the appearance code
paths (DeepSort / JDE / BoT-Sort) — real embeddings need a real Re-ID model.
"""

import argparse
import os

import numpy as np


def write_seqinfo(path, name, frames, width, height, fps):
    with open(path, 'w') as handle:
        handle.write('[Sequence]\n')
        handle.write('name=%s\n' % name)
        handle.write('imDir=img1\n')
        handle.write('frameRate=%d\n' % fps)
        handle.write('seqLength=%d\n' % frames)
        handle.write('imWidth=%d\n' % width)
        handle.write('imHeight=%d\n' % height)
        handle.write('imExt=.jpg\n')


def generate(args):
    rng = np.random.default_rng(args.seed)
    n_obj = args.objects
    frames = args.frames

    width = np.clip(rng.normal(60.0, 15.0, n_obj), 30.0, 140.0)
    height = width * rng.uniform(2.0, 3.0, n_obj)
    x = rng.uniform(0, args.width - width)
    y = rng.uniform(0, args.height - height)
    speed = rng.uniform(0.5, 1.5, n_obj) * args.speed
    angle = rng.uniform(0, 2 * np.pi, n_obj)
    vx = speed * np.cos(angle)
    vy = speed * np.sin(angle)

    # Occlusion windows: the gt box stays, the detection disappears.
    occluded = np.zeros((n_obj, frames + 1), dtype=bool)
    for _ in range(args.occlusions):
        obj = int(rng.integers(0, n_obj))
        start = int(rng.integers(1, max(2, frames - 10)))
        length = int(rng.integers(3, max(4, args.occlusion_len + 1)))
        occluded[obj, start:min(frames + 1, start + length)] = True

    # Crossing events: two objects are thrown at each other on a given frame.
    crossings = {}
    for _ in range(args.crossings):
        if n_obj < 2:
            break
        i, j = rng.choice(n_obj, size=2, replace=False)
        frame = int(rng.integers(1, max(2, frames - 20)))
        crossings.setdefault(frame, []).append((int(i), int(j)))

    gt_rows = []
    det_rows = []
    feat_rows = []
    # One fixed base embedding per ground-truth object, so its detections stay
    # close to each other in cosine space across the whole sequence.
    base_feat = rng.normal(0.0, 1.0, (n_obj, args.feat_dim))
    base_feat /= np.linalg.norm(base_feat, axis=1, keepdims=True)
    for frame in range(1, frames + 1):
        for i, j in crossings.get(frame, []):
            cx = rng.uniform(width.max(), args.width - width.max())
            cy = rng.uniform(height.max(), args.height - height.max())
            offset = rng.uniform(120.0, 260.0)
            x[i], y[i] = cx - offset, cy - offset * rng.uniform(0.2, 0.8)
            x[j], y[j] = cx + offset, cy + offset * rng.uniform(0.2, 0.8)
            vx[i], vy[i] = args.speed, args.speed * 0.3
            vx[j], vy[j] = -args.speed, -args.speed * 0.3

        x += vx
        y += vy
        for i in range(n_obj):
            if x[i] < 0 or x[i] + width[i] > args.width:
                vx[i] = -vx[i]
                x[i] = np.clip(x[i], 0, args.width - width[i])
            if y[i] < 0 or y[i] + height[i] > args.height:
                vy[i] = -vy[i]
                y[i] = np.clip(y[i], 0, args.height - height[i])

        det_index = 0
        for i in range(n_obj):
            gt_rows.append((frame, i + 1, x[i], y[i], width[i], height[i]))
            if occluded[i, frame] or rng.random() < args.miss_rate:
                continue
            jitter = rng.normal(0.0, args.jitter, 4)
            det_rows.append((frame, -1, x[i] + jitter[0], y[i] + jitter[1],
                             max(1.0, width[i] + jitter[2]), max(1.0, height[i] + jitter[3]),
                             float(np.clip(rng.normal(args.conf, 0.08), 0.05, 1.0))))
            feat = base_feat[i] + rng.normal(0.0, args.feat_noise, args.feat_dim)
            feat_rows.append((frame, det_index, feat / np.linalg.norm(feat)))
            det_index += 1

        for _ in range(int(rng.poisson(args.fp_rate))):
            fp_w = rng.uniform(30.0, 120.0)
            det_rows.append((frame, -1, rng.uniform(0, args.width - fp_w),
                             rng.uniform(0, args.height - fp_w * 2.5),
                             fp_w, fp_w * 2.5,
                             float(np.clip(rng.normal(0.35, 0.1), 0.05, 1.0))))
            feat = rng.normal(0.0, 1.0, args.feat_dim)
            feat_rows.append((frame, det_index, feat / np.linalg.norm(feat)))
            det_index += 1

    return gt_rows, det_rows, feat_rows


def main():
    parser = argparse.ArgumentParser(description='Generate a synthetic MOTChallenge sequence')
    parser.add_argument('--out', required=True, help='output sequence directory')
    parser.add_argument('--name', default='SYNTH-01')
    parser.add_argument('--frames', type=int, default=150)
    parser.add_argument('--objects', type=int, default=8)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--speed', type=float, default=6.0, help='base speed in px/frame')
    parser.add_argument('--jitter', type=float, default=2.0, help='detection box noise in px')
    parser.add_argument('--miss-rate', type=float, default=0.05, help='per-frame detection drop rate')
    parser.add_argument('--fp-rate', type=float, default=0.3, help='mean false positives per frame')
    parser.add_argument('--conf', type=float, default=0.85, help='mean detection confidence')
    parser.add_argument('--occlusions', type=int, default=3, help='number of occlusion events')
    parser.add_argument('--occlusion-len', type=int, default=12, help='max occlusion length in frames')
    parser.add_argument('--crossings', type=int, default=2, help='number of crossing events')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--feat-dim', type=int, default=32, help='pseudo embedding size')
    parser.add_argument('--feat-noise', type=float, default=0.15,
                        help='per-frame noise added to an object base embedding')
    args = parser.parse_args()

    gt_rows, det_rows, feat_rows = generate(args)

    os.makedirs(os.path.join(args.out, 'gt'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'det'), exist_ok=True)
    write_seqinfo(os.path.join(args.out, 'seqinfo.ini'), args.name, args.frames,
                  args.width, args.height, args.fps)

    with open(os.path.join(args.out, 'gt', 'gt.txt'), 'w') as handle:
        for frame, tid, x, y, w, h in gt_rows:
            handle.write('%d,%d,%.2f,%.2f,%.2f,%.2f,1,1,1.0\n' % (frame, tid, x, y, w, h))
    with open(os.path.join(args.out, 'det', 'det.txt'), 'w') as handle:
        for frame, tid, x, y, w, h, conf in det_rows:
            handle.write('%d,%d,%.2f,%.2f,%.2f,%.2f,%.4f\n' % (frame, tid, x, y, w, h, conf))
    with open(os.path.join(args.out, 'det', 'feat.txt'), 'w') as handle:
        for frame, det_index, feat in feat_rows:
            handle.write('%d,%d,%s\n' % (frame, det_index,
                                         ','.join('%.5f' % value for value in feat)))

    print('%s: %d frames, %d gt boxes, %d detections, %d embeddings (dim %d)'
          % (args.out, args.frames, len(gt_rows), len(det_rows), len(feat_rows), args.feat_dim))


if __name__ == '__main__':
    main()
