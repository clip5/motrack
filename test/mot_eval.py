#!/usr/bin/env python3
"""MOTChallenge evaluation: MOTA / IDF1 / HOTA.

Ports TrackEval's CLEAR / Identity / HOTA metrics (JonathonLuiten/TrackEval)
without scipy -- the Hungarian solver is implemented here.

MOTChallenge preprocessing (distractor classes, zero_marked filtering) is NOT
implemented, so scores on real MOT17/MOT20 sequences are not comparable to the
official leaderboard. See docs/mot_eval.md.
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np

ALPHAS = np.arange(0.05, 0.99, 0.05)
EPS = np.finfo(float).eps
MATCH_THRESHOLD = 0.5


def load_mot(path):
    """Parse a MOTChallenge text file into {frame: [(id, x, y, w, h, score), ...]}."""
    frames = {}
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) < 6:
                continue
            frame = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = (float(v) for v in parts[2:6])
            score = float(parts[6]) if len(parts) > 6 else 1.0
            frames.setdefault(frame, []).append((track_id, x, y, w, h, score))
    return frames


def iou_matrix(gt_boxes, pred_boxes):
    """IoU matrix between two sets of xywh boxes."""
    gt = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    pred = np.asarray(pred_boxes, dtype=float).reshape(-1, 4)
    if len(gt) == 0 or len(pred) == 0:
        return np.zeros((len(gt), len(pred)))

    gx1, gy1 = gt[:, 0], gt[:, 1]
    gx2, gy2 = gx1 + gt[:, 2], gy1 + gt[:, 3]
    px1, py1 = pred[:, 0], pred[:, 1]
    px2, py2 = px1 + pred[:, 2], py1 + pred[:, 3]

    iw = np.maximum(0.0, np.minimum(gx2[:, None], px2[None, :]) - np.maximum(gx1[:, None], px1[None, :]))
    ih = np.maximum(0.0, np.minimum(gy2[:, None], py2[None, :]) - np.maximum(gy1[:, None], py1[None, :]))
    inter = iw * ih
    union = (gt[:, 2] * gt[:, 3])[:, None] + (pred[:, 2] * pred[:, 3])[None, :] - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        iou = np.where(union > 0.0, inter / union, 0.0)
    return iou


def linear_sum_assignment(cost):
    """Hungarian algorithm (shortest augmenting path), scipy-compatible signature.

    Returns (rows, cols) sorted by row, with min(n_rows, n_cols) pairs that
    minimise the total cost.
    """
    cost = np.asarray(cost, dtype=float)
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)

    transposed = n_rows > n_cols
    if transposed:
        cost = cost.T
        n_rows, n_cols = n_cols, n_rows

    u = np.zeros(n_rows + 1)
    v = np.zeros(n_cols + 1)
    p = np.zeros(n_cols + 1, dtype=int)
    way = np.zeros(n_cols + 1, dtype=int)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0

            candidates = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(candidates)) + 1
            delta = candidates[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    rows = np.array([p[j] - 1 for j in range(1, n_cols + 1) if p[j] != 0], dtype=int)
    cols = np.array([j - 1 for j in range(1, n_cols + 1) if p[j] != 0], dtype=int)
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows, kind='stable')
    return rows[order], cols[order]


def build_data(gt, pred, num_timesteps=None):
    """Build the per-timestep data dict the TrackEval metrics expect."""
    if num_timesteps is None:
        num_timesteps = max(list(gt.keys()) + list(pred.keys()) + [0])

    gt_ids, tracker_ids, similarity_scores = [], [], []
    gt_map, tracker_map = {}, {}
    num_gt_dets = num_tracker_dets = 0

    for t in range(1, num_timesteps + 1):
        gt_rows = gt.get(t, [])
        pred_rows = pred.get(t, [])
        gids = np.array([gt_map.setdefault(r[0], len(gt_map)) for r in gt_rows], dtype=int)
        tids = np.array([tracker_map.setdefault(r[0], len(tracker_map)) for r in pred_rows], dtype=int)
        gboxes = np.array([r[1:5] for r in gt_rows], dtype=float).reshape(-1, 4)
        pboxes = np.array([r[1:5] for r in pred_rows], dtype=float).reshape(-1, 4)

        gt_ids.append(gids)
        tracker_ids.append(tids)
        similarity_scores.append(iou_matrix(gboxes, pboxes))
        num_gt_dets += len(gt_rows)
        num_tracker_dets += len(pred_rows)

    return {
        'num_timesteps': num_timesteps,
        'num_gt_ids': len(gt_map),
        'num_tracker_ids': len(tracker_map),
        'num_gt_dets': num_gt_dets,
        'num_tracker_dets': num_tracker_dets,
        'gt_ids': gt_ids,
        'tracker_ids': tracker_ids,
        'similarity_scores': similarity_scores,
    }


def _clear_final(res):
    tp, fn, fp, idsw = res['CLR_TP'], res['CLR_FN'], res['CLR_FP'], res['IDSW']
    res['MOTA'] = (tp - fp - idsw) / max(1.0, tp + fn)
    res['MODA'] = (tp - fp) / max(1.0, tp + fn)
    res['MOTP'] = res['MOTP_sum'] / max(1.0, tp)
    res['CLR_Re'] = tp / max(1.0, tp + fn)
    res['CLR_Pr'] = tp / max(1.0, tp + fp)
    return res


def eval_clear(data):
    """CLEAR metrics (MOTA, IDSW, MOTP). Port of TrackEval metrics/clear.py."""
    res = {field: 0 for field in ('CLR_TP', 'CLR_FN', 'CLR_FP', 'IDSW', 'MOTP_sum', 'CLR_Frames')}

    if data['num_tracker_dets'] == 0:
        res['CLR_FN'] = data['num_gt_dets']
        return _clear_final(res)
    if data['num_gt_dets'] == 0:
        res['CLR_FP'] = data['num_tracker_dets']
        return _clear_final(res)

    num_gt_ids = data['num_gt_ids']
    prev_tracker_id = np.full(num_gt_ids, np.nan)
    prev_timestep_tracker_id = np.full(num_gt_ids, np.nan)

    for t in range(data['num_timesteps']):
        gt_ids_t = data['gt_ids'][t]
        tracker_ids_t = data['tracker_ids'][t]
        if len(gt_ids_t) == 0:
            res['CLR_FP'] += len(tracker_ids_t)
            continue
        if len(tracker_ids_t) == 0:
            res['CLR_FN'] += len(gt_ids_t)
            continue

        # Prefer continuing the previous frame's match (IDSW), then maximise IoU.
        similarity = data['similarity_scores'][t]
        score_mat = (tracker_ids_t[np.newaxis, :] == prev_timestep_tracker_id[gt_ids_t[:, np.newaxis]])
        score_mat = 1000 * score_mat + similarity
        score_mat[similarity < MATCH_THRESHOLD - EPS] = 0

        rows, cols = linear_sum_assignment(-score_mat)
        matched = score_mat[rows, cols] > EPS
        rows, cols = rows[matched], cols[matched]

        matched_gt_ids = gt_ids_t[rows]
        matched_tracker_ids = tracker_ids_t[cols]

        prev_matched = prev_tracker_id[matched_gt_ids]
        is_idsw = np.logical_not(np.isnan(prev_matched)) & np.not_equal(matched_tracker_ids, prev_matched)
        res['IDSW'] += int(np.sum(is_idsw))

        prev_tracker_id[matched_gt_ids] = matched_tracker_ids
        prev_timestep_tracker_id[:] = np.nan
        prev_timestep_tracker_id[matched_gt_ids] = matched_tracker_ids

        num_matches = len(matched_gt_ids)
        res['CLR_TP'] += num_matches
        res['CLR_FN'] += len(gt_ids_t) - num_matches
        res['CLR_FP'] += len(tracker_ids_t) - num_matches
        if num_matches > 0:
            res['MOTP_sum'] += float(np.sum(similarity[rows, cols]))

    res['CLR_Frames'] = data['num_timesteps']
    return _clear_final(res)


def _identity_final(res):
    tp, fn, fp = res['IDTP'], res['IDFN'], res['IDFP']
    res['IDR'] = tp / max(1.0, tp + fn)
    res['IDP'] = tp / max(1.0, tp + fp)
    res['IDF1'] = tp / max(1.0, tp + 0.5 * fp + 0.5 * fn)
    return res


def eval_identity(data):
    """Identity metrics (IDF1/IDP/IDR). Port of TrackEval metrics/identity.py."""
    res = {'IDTP': 0, 'IDFN': 0, 'IDFP': 0}

    if data['num_tracker_dets'] == 0:
        res['IDFN'] = data['num_gt_dets']
        return _identity_final(res)
    if data['num_gt_dets'] == 0:
        res['IDFP'] = data['num_tracker_dets']
        return _identity_final(res)

    num_gt_ids = data['num_gt_ids']
    num_tracker_ids = data['num_tracker_ids']
    potential_matches = np.zeros((num_gt_ids, num_tracker_ids))
    gt_id_count = np.zeros(num_gt_ids)
    tracker_id_count = np.zeros(num_tracker_ids)

    for t in range(data['num_timesteps']):
        gt_ids_t = data['gt_ids'][t]
        tracker_ids_t = data['tracker_ids'][t]
        matches_mask = data['similarity_scores'][t] >= MATCH_THRESHOLD
        idx_gt, idx_tracker = np.nonzero(matches_mask)
        np.add.at(potential_matches, (gt_ids_t[idx_gt], tracker_ids_t[idx_tracker]), 1)
        np.add.at(gt_id_count, gt_ids_t, 1)
        np.add.at(tracker_id_count, tracker_ids_t, 1)

    size = num_gt_ids + num_tracker_ids
    fp_mat = np.zeros((size, size))
    fn_mat = np.zeros((size, size))
    fp_mat[num_gt_ids:, :num_tracker_ids] = 1e10
    fn_mat[:num_gt_ids, num_tracker_ids:] = 1e10
    for gt_id in range(num_gt_ids):
        fn_mat[gt_id, :num_tracker_ids] = gt_id_count[gt_id]
        fn_mat[gt_id, num_tracker_ids + gt_id] = gt_id_count[gt_id]
    for tracker_id in range(num_tracker_ids):
        fp_mat[:num_gt_ids, tracker_id] = tracker_id_count[tracker_id]
        fp_mat[tracker_id + num_gt_ids, tracker_id] = tracker_id_count[tracker_id]
    fn_mat[:num_gt_ids, :num_tracker_ids] -= potential_matches
    fp_mat[:num_gt_ids, :num_tracker_ids] -= potential_matches

    rows, cols = linear_sum_assignment(fn_mat + fp_mat)

    res['IDFN'] = int(round(float(fn_mat[rows, cols].sum())))
    res['IDFP'] = int(round(float(fp_mat[rows, cols].sum())))
    res['IDTP'] = int(round(float(gt_id_count.sum()))) - res['IDFN']
    return _identity_final(res)


def _hota_final(res):
    tp, fn, fp = res['HOTA_TP'], res['HOTA_FN'], res['HOTA_FP']
    res['DetRe'] = tp / np.maximum(1, tp + fn)
    res['DetPr'] = tp / np.maximum(1, tp + fp)
    res['DetA'] = tp / np.maximum(1, tp + fn + fp)
    res['HOTA'] = np.sqrt(res['DetA'] * res['AssA'])
    res['OWTA'] = np.sqrt(res['DetRe'] * res['AssA'])
    return res


def eval_hota(data):
    """HOTA metrics over 19 alpha thresholds. Port of TrackEval metrics/hota.py."""
    int_fields = ('HOTA_TP', 'HOTA_FN', 'HOTA_FP')
    float_fields = ('HOTA', 'DetA', 'AssA', 'DetRe', 'DetPr', 'AssRe', 'AssPr', 'LocA', 'OWTA')
    res = {field: np.zeros(len(ALPHAS)) for field in int_fields + float_fields}

    if data['num_tracker_dets'] == 0:
        res['HOTA_FN'] = data['num_gt_dets'] * np.ones(len(ALPHAS))
        res['LocA'] = np.ones(len(ALPHAS))
        return _hota_final(res)
    if data['num_gt_dets'] == 0:
        res['HOTA_FP'] = data['num_tracker_dets'] * np.ones(len(ALPHAS))
        res['LocA'] = np.ones(len(ALPHAS))
        return _hota_final(res)

    potential_matches = np.zeros((data['num_gt_ids'], data['num_tracker_ids']))
    gt_id_count = np.zeros((data['num_gt_ids'], 1))
    tracker_id_count = np.zeros((1, data['num_tracker_ids']))

    for t in range(data['num_timesteps']):
        gt_ids_t = data['gt_ids'][t]
        tracker_ids_t = data['tracker_ids'][t]
        similarity = data['similarity_scores'][t]
        if len(gt_ids_t) > 0 and len(tracker_ids_t) > 0:
            denom = similarity.sum(0)[np.newaxis, :] + similarity.sum(1)[:, np.newaxis] - similarity
            sim_iou = np.zeros_like(similarity)
            valid = denom > EPS
            sim_iou[valid] = similarity[valid] / denom[valid]
            np.add.at(potential_matches,
                      (gt_ids_t[:, np.newaxis], tracker_ids_t[np.newaxis, :]), sim_iou)
        np.add.at(gt_id_count, gt_ids_t, 1)
        np.add.at(tracker_id_count[0], tracker_ids_t, 1)

    global_alignment = potential_matches / (gt_id_count + tracker_id_count - potential_matches)
    matches_counts = [np.zeros_like(potential_matches) for _ in ALPHAS]

    for t in range(data['num_timesteps']):
        gt_ids_t = data['gt_ids'][t]
        tracker_ids_t = data['tracker_ids'][t]
        if len(gt_ids_t) == 0:
            res['HOTA_FP'] += len(tracker_ids_t)
            continue
        if len(tracker_ids_t) == 0:
            res['HOTA_FN'] += len(gt_ids_t)
            continue

        similarity = data['similarity_scores'][t]
        score_mat = global_alignment[gt_ids_t[:, np.newaxis], tracker_ids_t[np.newaxis, :]] * similarity
        rows, cols = linear_sum_assignment(-score_mat)

        for a, alpha in enumerate(ALPHAS):
            matched = similarity[rows, cols] >= alpha - EPS
            alpha_rows, alpha_cols = rows[matched], cols[matched]
            num_matches = len(alpha_rows)
            res['HOTA_TP'][a] += num_matches
            res['HOTA_FN'][a] += len(gt_ids_t) - num_matches
            res['HOTA_FP'][a] += len(tracker_ids_t) - num_matches
            if num_matches > 0:
                res['LocA'][a] += float(np.sum(similarity[alpha_rows, alpha_cols]))
                np.add.at(matches_counts[a],
                          (gt_ids_t[alpha_rows], tracker_ids_t[alpha_cols]), 1)

    for a in range(len(ALPHAS)):
        matches_count = matches_counts[a]
        tp = np.maximum(1, res['HOTA_TP'][a])
        ass_a = matches_count / np.maximum(1, gt_id_count + tracker_id_count - matches_count)
        res['AssA'][a] = np.sum(matches_count * ass_a) / tp
        ass_re = matches_count / np.maximum(1, gt_id_count)
        res['AssRe'][a] = np.sum(matches_count * ass_re) / tp
        ass_pr = matches_count / np.maximum(1, tracker_id_count)
        res['AssPr'][a] = np.sum(matches_count * ass_pr) / tp

    res['LocA'] = np.maximum(1e-10, res['LocA']) / np.maximum(1e-10, res['HOTA_TP'])
    return _hota_final(res)


def evaluate(gt, pred, seq_length=None):
    """Run all three metrics on parsed {frame: rows} dicts."""
    data = build_data(gt, pred, seq_length)
    res = {}
    res.update(eval_clear(data))
    res.update(eval_identity(data))
    res.update(eval_hota(data))
    return res


def combine(all_res):
    """Combine per-sequence results (TrackEval combine_sequences)."""
    out = {}
    for field in ('CLR_TP', 'CLR_FN', 'CLR_FP', 'IDSW', 'MOTP_sum', 'CLR_Frames'):
        out[field] = sum(r[field] for r in all_res)
    _clear_final(out)

    for field in ('IDTP', 'IDFN', 'IDFP'):
        out[field] = sum(r[field] for r in all_res)
    _identity_final(out)

    for field in ('HOTA_TP', 'HOTA_FN', 'HOTA_FP'):
        out[field] = sum(r[field] for r in all_res)
    for field in ('AssA', 'AssRe', 'AssPr'):
        weighted = sum(r[field] * r['HOTA_TP'] for r in all_res)
        out[field] = weighted / np.maximum(1.0, out['HOTA_TP'])
    loca = sum(r['LocA'] * r['HOTA_TP'] for r in all_res)
    out['LocA'] = np.maximum(1e-10, loca) / np.maximum(1e-10, out['HOTA_TP'])
    _hota_final(out)
    return out


def summarize(res):
    """The three headline numbers (plus supporting counts), in percent."""
    return {
        'MOTA': 100.0 * float(res['MOTA']),
        'IDF1': 100.0 * float(res['IDF1']),
        'HOTA': 100.0 * float(np.mean(res['HOTA'])),
        'DetA': 100.0 * float(np.mean(res['DetA'])),
        'AssA': 100.0 * float(np.mean(res['AssA'])),
        'IDSW': int(res['IDSW']),
        'TP': int(res['CLR_TP']),
        'FP': int(res['CLR_FP']),
        'FN': int(res['CLR_FN']),
        'IDTP': int(res['IDTP']),
        'IDFP': int(res['IDFP']),
        'IDFN': int(res['IDFN']),
    }


COLUMNS = ('MOTA', 'IDF1', 'HOTA', 'DetA', 'AssA', 'IDSW', 'TP', 'FP', 'FN')


def print_table(rows):
    header = '%-28s' % 'sequence' + ''.join('%9s' % c for c in COLUMNS)
    print(header)
    print('-' * len(header))
    for name, summary in rows:
        line = '%-28s' % name[:28]
        for column in COLUMNS:
            value = summary[column]
            line += '%9.2f' % value if isinstance(value, float) else '%9d' % value
        print(line)


def _brute_force_min_cost(cost):
    n_rows, n_cols = cost.shape
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = n_cols, n_rows
    best = np.inf
    for cols in itertools.permutations(range(n_cols), n_rows):
        total = sum(cost[i, cols[i]] for i in range(n_rows))
        best = min(best, total)
    return best


def selftest():
    rng = np.random.default_rng(20231204)

    for _ in range(300):
        n_rows = int(rng.integers(1, 6))
        n_cols = int(rng.integers(1, 7))
        cost = rng.integers(0, 20, size=(n_rows, n_cols)).astype(float)
        rows, cols = linear_sum_assignment(cost)
        assert len(rows) == min(n_rows, n_cols), (n_rows, n_cols, rows)
        assert len(set(rows.tolist())) == len(rows)
        assert len(set(cols.tolist())) == len(cols)
        assert all(0 <= r < n_rows and 0 <= c < n_cols for r, c in zip(rows, cols))
        assert abs(cost[rows, cols].sum() - _brute_force_min_cost(cost)) < 1e-9
    print('hungarian vs brute force: OK (300 random matrices)')

    # Perfect tracking: identical boxes and ids -> every metric is 1.
    gt = {}
    pred = {}
    for frame in range(1, 11):
        gt[frame] = [(1, 10.0, 10.0, 20.0, 40.0, 1.0), (2, 100.0, 20.0, 25.0, 50.0, 1.0)]
        pred[frame] = list(gt[frame])
    res = evaluate(gt, pred)
    assert res['MOTA'] == 1.0 and res['IDF1'] == 1.0, res
    assert abs(float(np.mean(res['HOTA'])) - 1.0) < 1e-9, res['HOTA']
    assert res['IDSW'] == 0 and res['CLR_FP'] == 0 and res['CLR_FN'] == 0
    print('perfect tracking: MOTA=IDF1=HOTA=100, IDSW=0: OK')

    # One id switch on gt 1 (tracker 1 -> 9) plus one missed detection of gt 2.
    gt = {}
    pred = {}
    for frame in range(1, 5):
        gt[frame] = [(1, 10.0, 10.0, 20.0, 40.0, 1.0), (2, 100.0, 20.0, 25.0, 50.0, 1.0)]
    for frame in range(1, 5):
        rows = [(9 if frame >= 3 else 1, 10.0, 10.0, 20.0, 40.0, 1.0)]
        if frame != 3:
            rows.append((2, 100.0, 20.0, 25.0, 50.0, 1.0))
        pred[frame] = rows
    res = evaluate(gt, pred)
    assert res['IDSW'] == 1, res['IDSW']
    assert res['CLR_TP'] == 7 and res['CLR_FN'] == 1 and res['CLR_FP'] == 0, res
    assert abs(res['MOTA'] - 0.75) < 1e-9, res['MOTA']
    assert res['IDTP'] == 5 and res['IDFN'] == 3 and res['IDFP'] == 2, res
    assert abs(res['IDF1'] - 2.0 / 3.0) < 1e-9, res['IDF1']
    assert np.allclose(res['DetA'], 7.0 / 8.0), res['DetA']
    print('id switch + miss: IDSW=1, FN=1, MOTA=75.0, IDF1=66.67, DetA=87.5: OK')

    # Combining identical sequences must leave the ratios untouched.
    combined = combine([evaluate(gt, pred), evaluate(gt, pred)])
    single = evaluate(gt, pred)
    for field in ('MOTA', 'IDF1'):
        assert abs(combined[field] - single[field]) < 1e-9, field
    assert combined['IDSW'] == 2 * single['IDSW'], combined['IDSW']
    assert combined['CLR_TP'] == 2 * single['CLR_TP']
    assert abs(float(np.mean(combined['HOTA'])) - float(np.mean(single['HOTA']))) < 1e-9
    print('combine_sequences: OK')

    print('SELFTEST OK')


def main():
    parser = argparse.ArgumentParser(description='MOTA / IDF1 / HOTA for MOTChallenge results')
    parser.add_argument('--gt', action='append', default=[], help='ground truth file (repeatable)')
    parser.add_argument('--pred', action='append', default=[], help='tracker result file (repeatable)')
    parser.add_argument('--seq-length', type=int, default=None, help='number of frames (default: max frame)')
    parser.add_argument('--json', default=None, help='write the summary as JSON')
    parser.add_argument('--selftest', action='store_true', help='run internal consistency checks')
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return 0

    if not args.gt or len(args.gt) != len(args.pred):
        parser.error('provide --gt and --pred the same number of times')

    per_sequence = []
    for gt_path, pred_path in zip(args.gt, args.pred):
        res = evaluate(load_mot(gt_path), load_mot(pred_path), args.seq_length)
        per_sequence.append((os.path.basename(os.path.dirname(os.path.dirname(gt_path))) or gt_path,
                             summarize(res)))
    rows = list(per_sequence)
    if len(per_sequence) > 1:
        rows.append(('COMBINED', summarize(combine([evaluate(load_mot(g), load_mot(p), args.seq_length)
                                                    for g, p in zip(args.gt, args.pred)]))))
    print_table(rows)

    if args.json:
        with open(args.json, 'w') as handle:
            json.dump({name: summary for name, summary in rows}, handle, indent=2)
    return 0


if __name__ == '__main__':
    sys.exit(main())
