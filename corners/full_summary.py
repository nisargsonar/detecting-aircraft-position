"""Full-dataset results (Nov 25): every model on the whole LARD V2 test split of all 5 renderers.
Writes results/full_results.json and results/FULL_RESULTS.md. Paired on identical runways and detector boxes;
CIs are 2,000-sample paired bootstraps of the median difference (2.5th-97.5th percentile).
Usage: python3 -m corners.full_summary"""
import json, os
import pandas as pd

from .summarize import load, stats, paired, yolo_view, r, RES, SEG

R4 = ['full_bing', 'full_xplane', 'full_arcgis', 'full_ges']
NAMES = {'full_bing': 'Bing Maps', 'full_xplane': 'X-Plane', 'full_arcgis': 'ArcGIS', 'full_ges': 'Google Earth',
         'pooled4': 'All 4 training renderers', 'full_flsim': 'Flight Simulator (unseen renderer)'}
MODELS = {'full_resnet50': 'ResNet-50, full data (46,283 crops, 4 renderers)',
          'full_dinov2': 'DINOv2 ViT-S/14, full data (46,283 crops, 4 renderers)',
          'runA': 'Run A: ResNet-50, Bing + X-Plane (15,925 crops)',
          'resnet50_bing': 'ResNet-50, Bing subset (4,599 crops)',
          'dinov2_bing': 'DINOv2, Bing subset (4,599 crops)'}


def get(run, test):
    if test != 'pooled4':
        return load(run, test)
    parts = []
    for t in R4:
        d = load(run, t).copy(); d['stem'] = t + '/' + d['stem']          # renderers share poses: keep stems distinct
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def main():
    out = dict(notes=[
        'Test = whole LARD V2 test split, IN_ODD runways with a detector box (IoU>=0.3, score>=0.25); test airports never seen in training.',
        'Full-data models trained on ArcGIS + Bing + Google Earth + X-Plane train splits (val = 10 held-out airports), 6 epochs each. '
        'Flight Simulator was never used for training: it is the unseen-renderer test, so YOLO is not compared there.',
        'Run A saw Bing + X-Plane only; the two subset models saw Bing only. Run A predicts 16 keypoints; its pos4 uses the 4 corners.',
        'Released YOLO training config uses the LARD test split as its validation set, so YOLO numbers may be slightly optimistic.',
        'Training interruptions (Mac slept on low battery) paused but did not change training; runs resumed from saved state.'],
        tests={})
    for test in R4 + ['pooled4', 'full_flsim']:
        ds = {m: get(m, test) for m in MODELS}
        T = dict(name=NAMES[test], models={m: stats(d) for m, d in ds.items()}, paired={})
        P = T['paired']
        if test != 'full_flsim':
            y = yolo_view(ds['full_resnet50']); T['models']['yolo'] = stats(y)
            for m in ['full_resnet50', 'full_dinov2']:
                P[f'{m}_vs_yolo_corner_px'] = paired(ds[m], 'corner_px', y, 'corner_px')
                P[f'{m}_vs_yolo_pos_m'] = paired(ds[m], 'pos4', y, 'pos4')
        P['full_resnet50_vs_full_dinov2_pos_m'] = paired(ds['full_resnet50'], 'pos4', ds['full_dinov2'], 'pos4')
        P['full_resnet50_vs_full_dinov2_corner_px'] = paired(ds['full_resnet50'], 'corner_px', ds['full_dinov2'], 'corner_px')
        P['full_resnet50_vs_resnet50_bing_pos_m'] = paired(ds['full_resnet50'], 'pos4', ds['resnet50_bing'], 'pos4')
        P['full_resnet50_vs_runA_pos_m'] = paired(ds['full_resnet50'], 'pos4', ds['runA'], 'pos4')
        P['full_dinov2_vs_dinov2_bing_pos_m'] = paired(ds['full_dinov2'], 'pos4', ds['dinov2_bing'], 'pos4')
        d = ds['full_resnet50']
        T['full_resnet50_failure'] = dict(
            over_3px_pct=r((d.corner_px > 3).mean() * 100, 1),
            yolo_over_3px_pct=r((d.yolo_corner_px > 3).mean() * 100, 1) if 'yolo_corner_px' in d else None,
            dist_median_m=r(d.dist4.median(), 1), true_corner_pos_median_m=r(d.true_pos.median(), 1),
            true_corner_pos_by_distance={n: r(d[(d.along_km >= lo) & (d.along_km < hi)].true_pos.median(), 1) for n, lo, hi in SEG})
        out['tests'][test] = T
        print(test, 'done', flush=True)
    json.dump(out, open(os.path.join(RES, 'full_results.json'), 'w'), indent=1)
    write_md(out)


def ci(p, unit):
    return f"{p['diff']:+g} {unit} ({p['ci95'][0]:g} to {p['ci95'][1]:g}), better on {p['a_better_pct']:g}%, n = {p['n']:,}"


def write_md(out):
    L = ['# Full-dataset results (whole LARD V2 test split)', '', *[f'- {n}' for n in out['notes']], '']
    for test, T in out['tests'].items():
        L += [f'## {T["name"]}', '', '| Model | n | Corner px | ≤1 px | >1 km pos | Position m | Lateral ° | Glide ° | near / mid / far pos m |',
              '|---|---|---|---|---|---|---|---|---|']
        rows = (['yolo'] if 'yolo' in T['models'] else []) + list(MODELS)
        for m in rows:
            s = T['models'][m]; bd = s['by_distance']
            L.append(f"| {'YOLOv8-Pose (released)' if m == 'yolo' else MODELS[m]} | {s['n']:,} | {s['corner_px_median']} | {s['pck1']}% | "
                     f"{s['pos_over_1km_pct']}% | {s['pos_median_m']} | {s['lat_median_deg']} | {s['glide_median_deg']} | "
                     + ' / '.join(str(v['pos_median_m']) for v in bd.values()) + ' |')
        L += ['', 'Paired differences (first minus second; negative = first is better), median, 95% CI:', '']
        for k, p in T['paired'].items():
            L.append(f"- {k.replace('_vs_', ' vs ')}: {ci(p, 'px' if k.endswith('px') else 'm')}")
        f = T['full_resnet50_failure']
        L += ['', f"Full-data ResNet-50: >3 px corner error {f['over_3px_pct']}%" + (f" (YOLO {f['yolo_over_3px_pct']}%)" if f['yolo_over_3px_pct'] is not None else '')
              + f"; median distance error {f['dist_median_m']} m; true-corner floor {f['true_corner_pos_median_m']} m "
              + '(' + ' / '.join(f'{k}: {v}' for k, v in f['true_corner_pos_by_distance'].items()) + ').', '']
    open(os.path.join(RES, 'FULL_RESULTS.md'), 'w').write('\n'.join(L))


if __name__ == '__main__':
    main()
