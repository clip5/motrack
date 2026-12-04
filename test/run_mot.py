#!/usr/bin/env python3
"""Run motrack trackers on MOTChallenge detections and score the results.

Usage (from test/):
    python3 run_mot.py --seq /tmp/syn --algo all --eval
    python3 run_mot.py --det det.txt --seq-length 150 --algo ByteTrack --out ./output

Requires a `-DWITH_PYTHON=true` build (default ../build-py); libmotrack.so is
preloaded automatically so LD_LIBRARY_PATH does not have to be set.
"""

import argparse
import ctypes
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mot_eval  # noqa: E402

ALGO_NAMES = ('Sort', 'ByteTrack', 'OCSort', 'HybridSort', 'BoTSort', 'DeepOCSort',
              'BoostTrack', 'DeepSort', 'JDE')


def load_module(build_dir, lib_path=None):
    candidates = [lib_path] if lib_path else []
    candidates += glob.glob(os.path.join(build_dir, '**', 'libmotrack.so'), recursive=True)
    for path in candidates:
        if path and os.path.exists(path):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            break
    sys.path.append(build_dir)
    import pymotrack
    return pymotrack


def read_seqinfo(path):
    info = {}
    with open(path) as handle:
        for line in handle:
            if '=' in line:
                key, value = line.strip().split('=', 1)
                info[key] = value
    return info


def load_features(path):
    """Read `frame,det_index,f1..fN` rows into {frame: {det_index: [f1..fN]}}."""
    features = {}
    if not path or not os.path.exists(path):
        return features
    with open(path) as handle:
        for line in handle:
            parts = line.strip().split(',')
            if len(parts) < 3:
                continue
            features.setdefault(int(parts[0]), {})[int(parts[1])] = [float(v) for v in parts[2:]]
    return features


def run_tracker(mt, algo, detections, seq_length, config, features=None):
    tracker = mt.Tracker(getattr(mt.TrackerType, algo), config)
    results = {}
    for frame in range(1, seq_length + 1):
        objects = []
        for index, row in enumerate(detections.get(frame, [])):
            feature = features.get(frame, {}).get(index, []) if features else []
            objects.append(mt.Object(row[5], 0, mt.Rect(row[1], row[2], row[3], row[4]), feature))
        # Every algorithm already applies its own reporting gate (min_hits for
        # Sort / OC-Sort, activation for ByteTrack), so nothing is filtered here.
        for track in tracker.update(objects):
            rect = track.object.rect
            results.setdefault(frame, []).append(
                (track.track_id, rect.x, rect.y, rect.width, rect.height, track.object.prob))
    return results


def write_results(path, results):
    with open(path, 'w') as handle:
        for frame in sorted(results):
            for tid, x, y, w, h, conf in results[frame]:
                handle.write('%d,%d,%.2f,%.2f,%.2f,%.2f,%.4f,0,-1,-1\n'
                             % (frame, tid, x, y, w, h, conf))


def main():
    parser = argparse.ArgumentParser(description='Run motrack on MOTChallenge detections')
    parser.add_argument('--seq', default=None, help='MOTChallenge sequence directory')
    parser.add_argument('--det', default=None, help='detection file (default <seq>/det/det.txt)')
    parser.add_argument('--seq-length', type=int, default=None, help='frames to run (default from seqinfo.ini)')
    parser.add_argument('--gt', default=None, help='ground truth file (default <seq>/gt/gt.txt)')
    parser.add_argument('--feat', default=None, help='detection embeddings (default <seq>/det/feat.txt)')
    parser.add_argument('--no-feat', action='store_true', help='ignore detection embeddings')
    parser.add_argument('--algo', default='all', help='|'.join(ALGO_NAMES) + '|all')
    parser.add_argument('--out', default=None, help='directory for <algo>.txt results')
    parser.add_argument('--eval', action='store_true', help='score against the ground truth')
    parser.add_argument('--build-dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                            '..', 'build-py'))
    parser.add_argument('--lib', default=None, help='explicit path to libmotrack.so')
    parser.add_argument('--max-age', type=int, default=30)
    parser.add_argument('--min-hits', type=int, default=3)
    parser.add_argument('--track-thresh', type=float, default=0.3)
    parser.add_argument('--high-thresh', type=float, default=0.6)
    parser.add_argument('--match-thresh', type=float, default=0.8)
    args = parser.parse_args()

    det_path = args.det or (os.path.join(args.seq, 'det', 'det.txt') if args.seq else None)
    if det_path is None:
        parser.error('provide --seq or --det')
    gt_path = args.gt or (os.path.join(args.seq, 'gt', 'gt.txt') if args.seq else None)
    feat_path = None if args.no_feat else (
        args.feat or (os.path.join(args.seq, 'det', 'feat.txt') if args.seq else None))

    seq_length = args.seq_length
    if seq_length is None and args.seq and os.path.exists(os.path.join(args.seq, 'seqinfo.ini')):
        seq_length = int(read_seqinfo(os.path.join(args.seq, 'seqinfo.ini')).get('seqLength', 0)) or None
    detections = mot_eval.load_mot(det_path)
    if seq_length is None:
        seq_length = max(detections) if detections else 0
    features = load_features(feat_path)
    if features:
        print('loaded embeddings from %s (dim %d)'
              % (feat_path, len(next(iter(next(iter(features.values())).values())))))

    mt = load_module(args.build_dir, args.lib)
    available = [name for name in ALGO_NAMES if hasattr(mt.TrackerType, name)]
    algos = available if args.algo == 'all' else [args.algo]
    missing = [name for name in algos if name not in available]
    if missing:
        parser.error('unknown algorithm(s): %s (available: %s)' % (', '.join(missing), ', '.join(available)))

    config = mt.TrackerConfig()
    config.max_age = args.max_age
    config.min_hits = args.min_hits
    config.track_thresh = args.track_thresh
    config.high_thresh = args.high_thresh
    config.match_thresh = args.match_thresh

    if args.out:
        os.makedirs(args.out, exist_ok=True)

    gt = mot_eval.load_mot(gt_path) if args.eval and gt_path and os.path.exists(gt_path) else None
    if args.eval and gt is None:
        print('no ground truth found (%s), skipping evaluation' % gt_path)

    rows = []
    for algo in algos:
        results = run_tracker(mt, algo, detections, seq_length, config, features)
        num_tracks = len({row[0] for frame in results.values() for row in frame})
        print('%-11s %5d detections -> %5d boxes, %4d ids' %
              (algo, sum(len(v) for v in detections.values()),
               sum(len(v) for v in results.values()), num_tracks))
        if args.out:
            write_results(os.path.join(args.out, algo + '.txt'), results)
        if gt is not None:
            rows.append((algo, mot_eval.summarize(mot_eval.evaluate(gt, results, seq_length))))

    if rows:
        print()
        mot_eval.print_table(rows)
    return 0


if __name__ == '__main__':
    sys.exit(main())
