"""Extra numbers for the final report (Nov 28): dataset counts, apparent runway size, ours vs YOLO by distance,
pooled two-runway results. Writes results/full_extra.json.   Usage: python3 -m corners.full_extra"""
import json, os
import numpy as np, pandas as pd

from .summarize import paired, yolo_view, r, RES, SEG, PROJ
from .full_summary import R4, get
from lard_geom import load_labels, DATA

REND = {'full_bing': 'bingmaps', 'full_xplane': 'xplane', 'full_arcgis': 'arcgis', 'full_ges': 'ges', 'full_flsim': 'flsim'}


def main():
    out = {}
    sp = json.load(open(os.path.join(DATA, 'split_full.json')))
    ds = {}
    for r_ in sp['train_renderers']:
        lab = load_labels(r_, 'train')
        ds[r_] = dict(train_images=len(sp[f'train_{r_}']), val_images=len(sp[f'val_{r_}']),
                      train_airports=int(lab[lab.image.isin(set(sp[f'train_{r_}']))].airport.nunique()),
                      val_airports=int(lab[lab.image.isin(set(sp[f'val_{r_}']))].airport.nunique()))
    for t, r_ in REND.items():
        lab = load_labels(r_, 'test')
        ev = pd.read_csv(os.path.join(PROJ, 'runs', 'full_resnet50', f'eval_{t}.csv'), dtype={'runway': str})
        ds.setdefault(r_, {}).update(test_images=len(sp[f'test_{r_}']), test_label_rows=int(len(lab)),
                                     test_airports=int(lab.airport.nunique()),
                                     test_rows_with_box=int(len(ev)), test_in_odd_with_box=int((ev.odd == 'IN_ODD').sum()))
    out['dataset'] = ds

    d = get('full_resnet50', 'pooled4')
    gt = np.array([json.loads(s) for s in d.gt_xy])
    d['len_px'] = gt[:, :, 1].max(1) - gt[:, :, 1].min(1)          # vertical extent ~ apparent runway length
    d['wid_px'] = gt[:, :, 0].max(1) - gt[:, :, 0].min(1)
    y = yolo_view(d)
    out['by_distance_pooled4'] = {}
    for name, lo, hi in SEG:
        m = (d.along_km >= lo) & (d.along_km < hi)
        q = d[m]
        out['by_distance_pooled4'][name] = dict(
            n=int(m.sum()), median_len_px=r(q.len_px.median(), 1), median_width_px=r(q.wid_px.median(), 1),
            median_along_km=r(q.along_km.median(), 2), ours_pos=r(q.pos4.median(), 1), yolo_pos=r(q.yolo_pos.median(), 1),
            true_corner_pos=r(q.true_pos.median(), 1), ours_dist=r(q.dist4.median(), 1),
            ours_corner_px=r(q.corner_px.median()), yolo_corner_px=r(q.yolo_corner_px.median()),
            ours_vs_yolo_pos=paired(q, 'pos4', y[m], 'pos4'))
    out['pooled4_misc'] = dict(
        ours_pos_mean_m=r(d.pos4.mean(), 1), yolo_pos_mean_m=r(d.yolo_pos.mean(), 1),
        ours_over_3px_pct=r((d.corner_px > 3).mean() * 100, 1), yolo_over_3px_pct=r((d.yolo_corner_px > 3).mean() * 100, 1),
        ours_over_10px_pct=r((d.corner_px > 10).mean() * 100, 2), yolo_over_10px_pct=r((d.yolo_corner_px > 10).mean() * 100, 2),
        worst5pct_share_of_pos_error=r(np.sort(d.pos4.dropna())[::-1][:int(0.05 * d.pos4.notna().sum())].sum() / d.pos4.sum() * 100, 1),
        far_share_of_over_1km=r(((d.pos4 > 1000) & (d.along_km >= 4.5)).sum() / (d.pos4 > 1000).sum() * 100, 1),
        pnp_fail_pct=r(d.pos4.isna().mean() * 100, 2))
    mr = []
    for t in R4 + ['full_flsim']:
        f = pd.read_csv(os.path.join(PROJ, 'runs', 'full_resnet50', f'multirunway_{t}.csv'), dtype=str)
        f['t'] = t; mr.append(f)
    mr = pd.concat(mr)
    for c in ['single_m', 'joint_m']: mr[c] = mr[c].astype(float)
    p4 = mr[mr.t != 'full_flsim']
    out['two_runway_pooled4'] = dict(n_images=int(len(p4)), single_m=r(p4.single_m.median(), 1), joint_m=r(p4.joint_m.median(), 1),
                                     joint_better_pct=r((p4.joint_m < p4.single_m).mean() * 100, 1),
                                     wrong_runway_correct_pct=r((p4.aligned_true == p4.aligned_pred).mean() * 100, 1))
    json.dump(out, open(os.path.join(RES, 'full_extra.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
