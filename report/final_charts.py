"""Charts for the final report (full-dataset results). Writes report/final/fig_*.png.
Usage: python3 report/final_charts.py"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
from corners.full_summary import get  # noqa: E402

OUT = os.path.join(PROJ, 'report', 'final'); os.makedirs(OUT, exist_ok=True)
RES = json.load(open(os.path.join(PROJ, 'results', 'full_results.json')))['tests']
C = dict(yolo='#eb6834', res='#2a78d6', dino='#1baf7a', floor='#8a8984', ink='#0b0b0b', ink2='#52514e', grid='#e4e3df')
plt.rcParams.update({'font.family': ['Helvetica Neue', 'Helvetica', 'DejaVu Sans'], 'font.size': 9, 'axes.edgecolor': C['ink2'],
                     'axes.labelcolor': C['ink'], 'xtick.color': C['ink2'], 'ytick.color': C['ink2'], 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': C['grid'], 'grid.linewidth': 0.6,
                     'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})


def bars(ax, groups, series, key, unit, title):
    w = 0.8 / len(series); x = np.arange(len(groups))
    for i, (name, col, run) in enumerate(series):
        v = [RES[g]['models'][run][key] if run in RES[g]['models'] else np.nan for g in groups]
        b = ax.bar(x + (i - (len(series) - 1) / 2) * w, v, w * 0.92, color=col, label=name)
        for xi, vi in zip(x + (i - (len(series) - 1) / 2) * w, v):
            if not np.isnan(vi): ax.text(xi, vi, f'{vi:.0f}' if unit == 'm' else f'{vi:.2f}', ha='center', va='bottom', fontsize=6.5, color=C['ink2'])
    short = dict(full_bing='Bing', full_xplane='X-Plane', full_arcgis='ArcGIS', full_ges='Google\nEarth', pooled4='All 4\npooled', full_flsim='Flight Sim.\n(unseen)')
    ax.set_xticks(x); ax.set_xticklabels([short[g] for g in groups])
    ax.set_title(title, loc='left', fontsize=9.5, color=C['ink']); ax.grid(axis='x', visible=False)


def fig_results():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[2.1, 1]))
    groups = ['full_bing', 'full_xplane', 'full_arcgis', 'full_ges', 'pooled4', 'full_flsim']
    series = [('YOLOv8-Pose (released)', C['yolo'], 'yolo'), ('DINOv2, full data', C['dino'], 'full_dinov2'), ('ResNet-50, full data', C['res'], 'full_resnet50')]
    bars(ax[0], groups, series, 'pos_median_m', 'm', '(a) Median position error by renderer (m, lower is better)')
    ax[0].set_ylim(0, 360); fig.legend(*ax[0].get_legend_handles_labels(), loc='lower left', ncol=3, fontsize=7.5, bbox_to_anchor=(0.06, 0.93))
    ax[0].axvline(4.5, color=C['ink2'], lw=0.6, ls=':')
    n = [6599 + 0, 4599, 15925, 46283]
    for run, col, name in [('resnet50_bing', None, None)]: pass
    xs = [4599, 15925, 46283]
    for test, ls, lab in [('pooled4', '-', 'training renderers'), ('full_flsim', '--', 'Flight Simulator (unseen)')]:
        ys = [RES[test]['models'][m]['pos_median_m'] for m in ['resnet50_bing', 'runA', 'full_resnet50']]
        ax[1].plot(xs, ys, ls, color=C['res'], lw=2, marker='o', ms=5, label=f'ResNet-50, {lab}')
        for i, (xv, yv) in enumerate(zip(xs, ys)):
            ax[1].text(xv, yv + (8 if (ls == '-') == (i == 0) else -16), f'{yv:.0f}', ha='center', fontsize=6.5, color=C['ink2'])
    ax[1].axhline(RES['pooled4']['models']['yolo']['pos_median_m'], color=C['yolo'], lw=1.2, ls=':')
    ax[1].text(46283, RES['pooled4']['models']['yolo']['pos_median_m'] + 6, 'YOLO, training renderers', ha='right', fontsize=6.5, color=C['ink2'])
    ax[1].set_xscale('log'); ax[1].set_xticks(xs); ax[1].set_xticklabels(['4.6k\nBing', '16k\nBing+XP', '46k\n4 renderers'])
    ax[1].minorticks_off(); ax[1].set_ylim(200, 380)
    ax[1].set_title('(b) More training crops (m)', loc='left', fontsize=9.5)
    ax[1].legend(fontsize=6.5, loc='lower left')
    fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(OUT, 'fig_results.png')); plt.close(fig)


def fig_distance():
    d = get('full_resnet50', 'pooled4'); dd = get('full_dinov2', 'pooled4')
    edges = np.arange(0, 6.01, 0.5); edges[-1] = 99          # last bin 5.5 km and beyond (51 runways past 6 km)
    mid = [(edges[i] + min(edges[i + 1], 6.0)) / 2 for i in range(len(edges) - 1)]
    def med(df, col):
        return [df[(df.along_km >= edges[i]) & (df.along_km < edges[i + 1])][col].median() for i in range(len(edges) - 1)]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for col, c, lab in [('yolo_pos', C['yolo'], 'YOLOv8-Pose'), ('pos4', C['res'], 'ResNet-50 (ours)'), ('true_pos', C['floor'], 'True label corners (floor)')]:
        ax[0].plot(mid, med(d, col), '-o', color=c, lw=2, ms=4, label=lab)
    ax[0].set_xlabel('Distance to runway threshold (km)'); ax[0].set_title('(a) Median position error (m)', loc='left', fontsize=9.5)
    ax[0].legend(fontsize=7, loc='upper left')
    for col, c, lab in [('yolo_corner_px', C['yolo'], 'YOLOv8-Pose'), ('corner_px', C['res'], 'ResNet-50 (ours)')]:
        ax[1].plot(mid, med(d, col), '-o', color=c, lw=2, ms=4, label=lab)
    h = med(d.assign(h=[(lambda g: g[:, 1].max() - g[:, 1].min())(np.array(json.loads(s))) for s in d.gt_xy]), 'h')
    a2 = ax[1].twinx() if False else None
    ax[1].set_ylim(0, 3.2); ax[1].set_xlabel('Distance to runway threshold (km)')
    ax[1].set_title('(b) Median corner error (px)', loc='left', fontsize=9.5)
    for xm, hv in zip(mid[::2], h[::2]):
        ax[1].text(xm, 0.12, f'{hv:.0f} px', ha='center', fontsize=6.5, color=C['ink2'])
    ax[1].text(mid[0] - 0.25, 0.36, 'runway height in image:', fontsize=6.5, color=C['ink2'])
    ax[1].legend(fontsize=7, loc='upper right')
    fig.tight_layout(w_pad=2); fig.savefig(os.path.join(OUT, 'fig_distance.png')); plt.close(fig)


def fig_training():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.1))
    for run, c, lab in [('full_resnet50', C['res'], 'ResNet-50'), ('full_dinov2', C['dino'], 'DINOv2')]:
        h = json.load(open(os.path.join(PROJ, 'runs', run, 'history.json')))['history']
        e = [x['epoch'] for x in h]
        ax[0].plot(e, [x['train_loss'] for x in h], '-o', color=c, lw=2, ms=4, label=f'{lab} train')
        ax[0].plot(e, [x['val_loss'] for x in h], '--o', color=c, lw=2, ms=4, mfc='white', label=f'{lab} val')
        ax[1].plot(e, [x['val_corner_px_median'] for x in h], '-o', color=c, lw=2, ms=4, label=lab)
    ax[0].set_title('(a) Loss (L1/4 + 50 × heatmap MSE)', loc='left', fontsize=9.5); ax[0].set_xlabel('Epoch'); ax[0].legend(fontsize=6.5, ncol=2)
    ax[1].set_title('(b) Validation median corner error (px)', loc='left', fontsize=9.5); ax[1].set_xlabel('Epoch'); ax[1].legend(fontsize=7)
    fig.tight_layout(w_pad=2); fig.savefig(os.path.join(OUT, 'fig_training.png')); plt.close(fig)


if __name__ == '__main__':
    fig_results(); fig_distance(); fig_training(); print('ok', OUT)
