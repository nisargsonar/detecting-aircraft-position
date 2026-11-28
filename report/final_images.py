"""Image figures for the final report and demo video, all from the final full-data ResNet-50 (full_resnet50).
    python3 report/final_images.py candidates     # contact sheets to choose failure examples
    python3 report/final_images.py                # report/final/fig_examples.png, fig_failures.png, fig_heatmap.png, fig_tworunway.png
"""
import json, os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ); sys.path.insert(0, os.path.join(PROJ, 'baselines'))
from corners.data import RunwayCrops, MEAN, STD  # noqa: E402
from corners.evaluate2 import TESTS  # noqa: E402
from corners.model import CornerNet  # noqa: E402
from corners.train import to_full  # noqa: E402
from lard_geom import load_labels, DATA  # noqa: E402
import eval_yolov8pose as B  # noqa: E402

OUT = os.path.join(PROJ, 'report', 'final'); os.makedirs(OUT, exist_ok=True)
COL = dict(true='white', yolo='#eb6834', ours='#2a78d6')
REN = dict(full_bing='Bing Maps', full_xplane='X-Plane', full_arcgis='ArcGIS', full_ges='Google Earth', full_flsim='Flight Simulator')
_lab, _preds = {}, None


def ev(test):
    d = pd.read_csv(os.path.join(PROJ, 'runs', 'full_resnet50', f'eval_{test}.csv'), dtype={'runway': str})
    d = d[d.odd == 'IN_ODD'].copy(); d['test'] = test
    return d


def crop(test, r):
    """Crop exactly as the model saw it: (rgb 256x256, 2x3 full->crop affine, label row, YOLO box)."""
    global _preds
    src, suf, _ = TESTS[test]
    if src not in _lab: _lab[src] = load_labels(src, 'test')
    lab = _lab[src]; row = lab[(lab.stem == r['stem']) & (lab.runway == r['runway'])].iloc[0].to_dict()
    _preds = _preds or B.load_preds()
    gt = np.array(json.loads(r['gt_xy'])); gb = (*gt.min(0), *gt.max(0))
    _, box, _ = max(((B.iou(gb, b), b, kp) for s, b, kp in _preds[row['stem'] + '_' + suf]), key=lambda x: x[0])
    x, _, A, _ = RunwayCrops([row], boxes={0: box}, n_kp=4)[0]
    return x, np.clip(x.numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1), A.numpy(), row, box


def draw(ax, test, r, title, yolo=True, legend=False):
    _, rgb, A, _, _ = crop(test, r)
    ax.imshow(rgb)
    sets = [('True', 'gt_xy', COL['true'])] + ([('YOLOv8-Pose', 'yolo_xy', COL['yolo'])] if yolo and 'yolo_xy' in r and isinstance(r['yolo_xy'], str) else []) \
        + [('Ours', 'pred_xy', COL['ours'])]
    for name, k, c in sets:
        p = np.array(json.loads(r[k]))[:4] @ A[:, :2].T + A[:, 2]; p = np.vstack([p, p[:1]])
        ax.plot(p[:, 0], p[:, 1], '-o', color=c, lw=1.4, ms=2.5, label=name)
    if legend: ax.legend(loc='lower left', fontsize=6, framealpha=0.8, handlelength=1.2, borderpad=0.3)
    ax.set_title(title, fontsize=5.6, loc='left', linespacing=1.25); ax.axis('off')


def sheet(df, name, n=12):
    df = df.head(n)
    fig, axs = plt.subplots(2, 6, figsize=(18, 6.6))
    for ax, (_, r) in zip(axs.ravel(), df.iterrows()):
        draw(ax, r.test, r, f"{r.test[5:]} {r.airport} {r.runway} {r.along_km:.1f}km\nc {r.corner_px:.1f}px pos {r.pos4:.0f}m"
             + (f" | Y {r.yolo_corner_px:.1f}px {r.yolo_pos:.0f}m" if 'yolo_pos' in r and not pd.isna(r.yolo_pos) else ''))
    for ax in axs.ravel()[len(df):]: ax.axis('off')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f'cand_{name}.png'), dpi=80); plt.close()


def all4():
    return pd.concat([ev(t) for t in ['full_bing', 'full_xplane', 'full_arcgis', 'full_ges']])


def candidates():
    d, fl = all4(), ev('full_flsim')
    sheet(d[(d.along_km > 5) & (d.corner_px < 0.8) & (d.pos4 > 1000)].sample(12, random_state=0), 'far')
    sheet(d.sort_values('corner_px', ascending=False), 'gross')
    sheet(fl.sort_values('corner_px', ascending=False).iloc[::3], 'flsim')
    sheet(d[(d.along_km < 1.5) & (d.corner_px > 3)].sample(12, random_state=0), 'near')
    good = d[(d.corner_px < 0.7) & (d.yolo_corner_px > 1.6) & (d.pos4 < 0.3 * d.yolo_pos) & (d.yolo_pos - d.pos4 > 60)]
    sheet(good.groupby('test').sample(3, random_state=1), 'good')


if __name__ == '__main__':
    if sys.argv[1:] == ['candidates']: candidates()


def pick(d, test, ap, rw, km):
    q = d[(d.test == test) & (d.airport == ap) & (d.runway == rw) & ((d.along_km - km).abs() < 0.06)]
    return q.iloc[0]


GOOD = [('full_bing', 'KLAS', '19R', 1.6), ('full_xplane', 'ESSA', '19L', 2.9), ('full_ges', 'KLAX', '7R', 1.5), ('full_arcgis', 'KLAS', '08L', 4.8)]
FAIL = [('full_arcgis', 'KSNA', '20R', 5.2, '(a) Far, tiny runway (5.2 km)\ncorners 0.7 px off, position {pos:,.0f} m\n(YOLO: {ypos:,.0f} m)'),
        ('full_xplane', 'KCLT', '23', 0.6, '(b) Label vs image (0.6 km)\nours and YOLO agree with each other,\nboth 16-17 px from the label'),
        ('full_flsim', 'OMSJ', '12', 5.2, '(c) Look-alike pavement (Flight Sim.)\none corner slides onto the apron\nposition {pos:,.0f} m'),
        ('full_flsim', 'EHEH', '21', 4.5, '(d) Faint runway (Flight Sim.)\nonly the near half is found\nposition {pos:,.0f} m')]


def fig_examples(d):
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    for i, (ax, (t, ap, rw, km)) in enumerate(zip(axs, GOOD)):
        r = pick(d, t, ap, rw, km)
        draw(ax, t, r, f"{REN[t]} · {ap} {rw} · {r.along_km:.1f} km\nOurs: {r.corner_px:.1f} px, {r.pos4:.0f} m\nYOLO: {r.yolo_corner_px:.1f} px, {r.yolo_pos:.0f} m", legend=i == 0)
    plt.tight_layout(pad=0.3, w_pad=0.4); plt.savefig(os.path.join(OUT, 'fig_examples.png'), dpi=220, bbox_inches='tight', pad_inches=0.03); plt.close()


def fig_failures(d):
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    for i, (ax, (t, ap, rw, km, cap)) in enumerate(zip(axs, FAIL)):
        r = pick(d, t, ap, rw, km)
        draw(ax, t, r, cap.format(pos=r.pos4, ypos=r.get('yolo_pos', np.nan)), legend=i == 0)
    plt.tight_layout(pad=0.3, w_pad=0.4); plt.savefig(os.path.join(OUT, 'fig_failures.png'), dpi=220, bbox_inches='tight', pad_inches=0.03); plt.close()


def fig_heatmap(d):
    t, ap, rw, km = GOOD[0]; r = pick(d, t, ap, rw, km)
    x, rgb, A, row, box = crop(t, r)
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    m = CornerNet(pretrained=False, backbone='resnet50', n_kp=4).to(dev)
    m.load_state_dict(torch.load(os.path.join(PROJ, 'runs', 'full_resnet50', 'best.pt'), map_location=dev)); m.eval()
    with torch.no_grad(): _, prob = m(x[None].to(dev))
    prob = prob[0].cpu().numpy()
    img = cv2.cvtColor(cv2.imread(os.path.join(DATA, row['image'])), cv2.COLOR_BGR2RGB)
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.45), gridspec_kw=dict(width_ratios=[1, 1, .62, .62, .62, .62]))
    axs[0].imshow(img); axs[0].add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec=COL['yolo'], lw=1))
    axs[0].set_title(f'1. Image, box {box[2]-box[0]:.0f}×{box[3]-box[1]:.0f} px', fontsize=6, loc='left')
    axs[1].imshow(rgb); axs[1].set_title('2. Zoomed crop, 256²', fontsize=6, loc='left')
    for k in range(4):
        axs[2 + k].imshow(prob[k], cmap='magma'); axs[2 + k].set_title(('3. Heatmaps (64²): ' if k == 0 else '') + 'ABCD'[k], fontsize=6, loc='left')
    for a in axs: a.axis('off')
    plt.tight_layout(pad=0.2, w_pad=0.3); plt.savefig(os.path.join(OUT, 'fig_heatmap.png'), dpi=220, bbox_inches='tight', pad_inches=0.03); plt.close()


def fig_tworunway():
    mr = pd.read_csv(os.path.join(PROJ, 'runs', 'full_resnet50', 'multirunway_full_bing.csv'))
    c = mr[(mr.single_m > 300) & (mr.joint_m < 30) & (mr.along_km < 4)].sort_values('single_m', ascending=False).iloc[0]
    d = ev('full_bing'); g = d[d.image_path == c.image]
    img = cv2.cvtColor(cv2.imread(os.path.join(DATA, c.image)), cv2.COLOR_BGR2RGB)
    pts = np.vstack([np.array(json.loads(s)) for s in g.gt_xy]); lo = pts.min(0) - 40; hi = pts.max(0) + 40
    fig, ax = plt.subplots(figsize=(3.4, 2.4)); ax.imshow(img)
    for _, r in g.iterrows():
        for k, col in [('gt_xy', COL['true']), ('pred_xy', COL['ours'])]:
            p = np.array(json.loads(r[k]))[:4]; p = np.vstack([p, p[:1]]); ax.plot(p[:, 0], p[:, 1], '-o', color=col, lw=1.2, ms=2)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.axis('off')
    ax.set_title(f"{c.airport} runways {c.runways}, {c.along_km:.1f} km: one runway {c.single_m:.0f} m → both {c.joint_m:.0f} m", fontsize=6.5, loc='left')
    plt.tight_layout(pad=0.2); plt.savefig(os.path.join(OUT, 'fig_tworunway.png'), dpi=220, bbox_inches='tight', pad_inches=0.03); plt.close()
    print('two-runway example', c.image, c.single_m, c.joint_m)


def final():
    d = pd.concat([all4(), ev('full_flsim')])
    fig_examples(d); fig_failures(d); fig_heatmap(d); fig_tworunway()


if __name__ == '__main__' and sys.argv[1:] != ['candidates']:
    final(); print('ok')
