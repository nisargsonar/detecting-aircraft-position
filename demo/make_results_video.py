"""Results-only demo video for the final submission (no algorithm explanation): demo/results_demo.mp4, 1280x720, ~75 s.
Every number shown is a measured test result (results/full_results.json, full_extra.json, per-runway eval CSVs).
Usage: python3 demo/make_results_video.py"""
import json, os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageDraw, ImageFont

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ); sys.path.insert(0, os.path.join(PROJ, 'report'))
from final_images import crop, ev, pick, GOOD  # noqa: E402
from lard_geom import DATA  # noqa: E402

W, H, FPS, IMG = 1280, 720, 30, 720
BG, INK, INK2 = (16, 20, 26), (240, 240, 236), (165, 170, 178)
COL = dict(true=(255, 255, 255), yolo=(235, 104, 52), ours=(64, 140, 230), dino=(27, 175, 122))
FONT = '/System/Library/Fonts/SFNS.ttf'                              # San Francisco: has the arrow glyph
_fonts = {}


def f(size, bold=False):
    if (size, bold) not in _fonts:
        ft = ImageFont.truetype(FONT, size)
        ft.set_variation_by_name(b'Bold' if bold else b'Regular'); _fonts[size, bold] = ft
    return _fonts[size, bold]
RES = json.load(open(os.path.join(PROJ, 'results', 'full_results.json')))['tests']
EXTRA = json.load(open(os.path.join(PROJ, 'results', 'full_extra.json')))
CITY = dict(KLAS='Las Vegas', ESSA='Stockholm Arlanda', KLAX='Los Angeles', EDDF='Frankfurt', LTAC='Ankara')
REN = dict(full_bing='Bing Maps', full_xplane='X-Plane', full_arcgis='ArcGIS', full_ges='Google Earth', full_flsim='Flight Simulator')


def panel(lines, w=W - IMG, h=H):
    """Text panel; lines = [(text, size, colour, bold, gap_after)]."""
    im = Image.new('RGB', (w, h), BG); d = ImageDraw.Draw(im); y = 70
    for text, size, col, bold, gap in lines:
        if text == '<swatch>':
            continue
        if isinstance(col, tuple) and len(col) == 4:                        # coloured bullet
            d.ellipse([44, y + size * 0.3, 44 + size * 0.5, y + size * 0.8], fill=col[:3]); x = 44 + size * 0.8; col = INK
        else:
            x = 44
        d.text((x, y), text, font=f(size, bold), fill=col); y += int(size * 1.25) + gap
    return np.array(im)


def card(lines):
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
    total = sum(int(s * 1.25) + g for _, s, _, _, g in lines); y = (H - total) // 2
    for text, size, col, bold, gap in lines:
        tw = d.textlength(text, font=f(size, bold)); d.text(((W - tw) / 2, y), text, font=f(size, bold), fill=col); y += int(size * 1.25) + gap
    return np.array(im)


def view(img, x0, y0, side):
    s = IMG / side
    return cv2.warpAffine(img, np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]]), (IMG, IMG), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def poly(frame, pts, win, col, alpha=1.0):
    x0, y0, side = win; q = ((np.asarray(pts)[:4] - [x0, y0]) * IMG / side).astype(np.float32)
    ov = frame.copy()
    cv2.polylines(ov, [np.round(q * 8).astype(np.int32)], True, col, 3, cv2.LINE_AA, shift=3)
    for p in q: cv2.circle(ov, tuple(np.round(p * 8).astype(int)), 6 * 8, col, -1, cv2.LINE_AA, shift=3)
    return cv2.addWeighted(ov, alpha, frame, 1 - alpha, 0)


def zoom_scene(img, win_end, sets, text_a, text_b, hold_full=1.2, zoom=1.6, draw=0.8, hold=4.0):
    """Full image -> zoom to the runway -> fade in corner sets -> hold with result text."""
    ease = lambda t: t * t * (3 - 2 * t)
    pa, pb = panel(text_a), panel(text_b)
    x1, y1, s1 = win_end
    frames = []
    for i in range(int(hold_full * FPS)): frames.append(np.hstack([view(img, 0, 0, 1024), pa]))
    for i in range(int(zoom * FPS)):
        t = ease(i / (zoom * FPS - 1)); s = np.exp(np.log(1024) * (1 - t) + np.log(s1) * t)
        k = (1024 - s) / (1024 - s1) if s1 < 1024 else 1; x, y = x1 * k, y1 * k
        frames.append(np.hstack([view(img, x, y, s), pa]))
    base = view(img, x1, y1, s1)
    for i in range(int(draw * FPS)):
        fr = base.copy(); a = min(1, (i + 1) / (draw * FPS * 0.6))
        for pts, col in sets: fr = poly(fr, pts, win_end, col, a)
        frames.append(np.hstack([fr, pa]))
    fr = base.copy()
    for pts, col in sets: fr = poly(fr, pts, win_end, col)
    for i in range(int(hold * FPS)): frames.append(np.hstack([fr, pb]))
    return frames


def still(im, sec): return [im] * int(sec * FPS)


def runway_scene(test, r, extra_sets, legend, result_lines, place):
    x, rgb, A, row, box = crop(test, r)
    img = cv2.cvtColor(cv2.imread(os.path.join(DATA, row['image'])), cv2.COLOR_BGR2RGB)
    s = A[0, 0]; t = A[:, 2]; win = (-t[0] / s, -t[1] / s, 256 / s)
    sets = [(json.loads(r.gt_xy), COL['true'])] + extra_sets
    head = [(REN[test], 30, INK, True, 4), (place, 24, INK2, False, 2), (f'{r.along_km:.1f} km from the runway', 24, INK2, False, 30)]
    text_a = head + [('Camera image, 1024 × 1024', 22, INK2, False, 4), (f'runway is {box[2]-box[0]:.0f} × {box[3]-box[1]:.0f} px', 22, INK2, False, 0)]
    text_b = head + legend + [('', 10, INK, False, 14)] + result_lines
    return zoom_scene(img, win, sets, text_a, text_b)


def main():
    d4 = pd.concat([ev(t) for t in ['full_bing', 'full_xplane', 'full_arcgis', 'full_ges']])
    P = RES['pooled4']; ours, yolo = P['models']['full_resnet50'], P['models']['yolo']
    leg = [('True corners (label)', 21, COL['true'] + (1,), False, 4), ('YOLOv8-Pose (released baseline)', 21, COL['yolo'] + (1,), False, 4),
           ('Ours (ResNet-50)', 21, COL['ours'] + (1,), False, 0)]
    S = []
    S.append(still(card([('Detecting Aircraft Position from Runway Corners', 44, INK, True, 18),
                         ('One camera image  →  distance to the runway, lateral angle, glide angle', 26, INK2, False, 40),
                         ('Nisarg Sonar  ·  VIZA 669  ·  Texas A&M  ·  Fall 2026', 22, INK2, False, 0)]), 4))
    S.append(still(card([('All results are on test airports never seen in training', 30, INK, True, 16),
                         ('LARD V2 synthetic approach images  ·  compared with the released YOLOv8-Pose', 23, INK2, False, 0)]), 3.5))
    for test, ap, rw, km in GOOD:
        r = pick(d4, test, ap, rw, km)
        res = [('Position error', 22, INK2, False, 6), (f'YOLOv8-Pose   {r.yolo_pos:,.0f} m', 34, COL['yolo'], True, 4),
               (f'Ours               {r.pos4:,.0f} m', 34, COL['ours'], True, 0)]
        S.append(runway_scene(test, r, [(json.loads(r.yolo_xy), COL['yolo']), (json.loads(r.pred_xy), COL['ours'])], leg, res, f'{CITY[ap]} ({ap}), runway {rw}'))
    S.append(still(card([(f'{ours["n"]:,} test runways, 4 image sources', 30, INK2, False, 34),
                         ('Median position error', 28, INK, True, 14),
                         (f'YOLOv8-Pose  {yolo["pos_median_m"]:.0f} m     →     Ours  {ours["pos_median_m"]:.0f} m', 50, INK, True, 34),
                         ('Median corner error', 28, INK, True, 14),
                         (f'{yolo["corner_px_median"]:.2f} px     →     {ours["corner_px_median"]:.2f} px', 44, INK, True, 34),
                         ('Better on every image source and at every distance', 24, INK2, False, 0)]), 6))
    chart = cv2.cvtColor(cv2.imread(os.path.join(PROJ, 'report', 'final', 'fig_results.png')), cv2.COLOR_BGR2RGB)
    ch = Image.fromarray(chart); ch.thumbnail((W - 80, H - 80)); cv = Image.new('RGB', (W, H), (255, 255, 255)); cv.paste(ch, ((W - ch.width) // 2, (H - ch.height) // 2))
    S.append(still(np.array(cv), 6))
    # two runways
    mr = pd.read_csv(os.path.join(PROJ, 'runs', 'full_resnet50', 'multirunway_full_bing.csv'))
    c = mr[(mr.single_m > 300) & (mr.joint_m < 30) & (mr.along_km < 4)].sort_values('single_m', ascending=False).iloc[0]
    g = ev('full_bing'); g = g[g.image_path == c.image]
    img = cv2.cvtColor(cv2.imread(os.path.join(DATA, c.image)), cv2.COLOR_BGR2RGB)
    pts = np.vstack([np.array(json.loads(s_)) for s_ in g.gt_xy]); lo, hi = pts.min(0), pts.max(0)
    side = max(hi - lo) * 1.5; ctr = (lo + hi) / 2; win = (ctr[0] - side / 2, ctr[1] - side / 2, side)
    sets = [(json.loads(s_), COL['true']) for s_ in g.gt_xy] + [(json.loads(s_), COL['ours']) for s_ in g.pred_xy]
    T = EXTRA['two_runway_pooled4']
    head = [('Two runways in view', 30, INK, True, 4), (f'{CITY["LTAC"]} (LTAC), Bing Maps', 24, INK2, False, 2), (f'{c.along_km:.1f} km from the runway', 24, INK2, False, 30)]
    S.append(zoom_scene(img, win, sets, head + [('Camera image, 1024 × 1024', 22, INK2, False, 0)],
                        head + [('Position error', 22, INK2, False, 6), (f'One runway    {c.single_m:,.0f} m', 34, INK, True, 4),
                                (f'Both runways  {c.joint_m:,.0f} m', 34, COL['ours'], True, 30),
                                (f'Over {T["n_images"]:,} test images:', 22, INK2, False, 4), (f'{T["single_m"]:.0f} m  →  {T["joint_m"]:.0f} m', 30, INK, True, 16),
                                (f'Picks the runway the aircraft is', 22, INK2, False, 2), (f'lined up with: {T["wrong_runway_correct_pct"]}%', 22, INK2, False, 0)], hold=5))
    # unseen renderer
    dd = ev('full_flsim').assign(test='full_flsim')
    dn = pd.read_csv(os.path.join(PROJ, 'runs', 'full_dinov2', 'eval_full_flsim.csv'), dtype={'runway': str})
    rr = pick(dd, 'full_flsim', 'EDDF', '07R', 3.02); rn = dn[(dn.stem == rr.stem) & (dn.runway == rr.runway)].iloc[0]
    F_ = RES['full_flsim']['models']
    leg2 = [('True corners (label)', 21, COL['true'] + (1,), False, 4), ('Ours, ResNet-50 (CNN)', 21, COL['ours'] + (1,), False, 4),
            ('Ours, DINOv2 (vision transformer)', 21, COL['dino'] + (1,), False, 0)]
    res2 = [('Never used in training. Position error:', 22, INK2, False, 6), (f'ResNet-50   {rr.pos4:,.0f} m', 32, COL['ours'], True, 4),
            (f'DINOv2       {rn.pos4:,.0f} m', 32, COL['dino'], True, 24),
            (f'Over {F_["full_dinov2"]["n"]:,} runways: DINOv2 {F_["full_dinov2"]["pos_median_m"]:.0f} m', 22, INK2, False, 2),
            (f'vs ResNet-50 {F_["full_resnet50"]["pos_median_m"]:.0f} m', 22, INK2, False, 0)]
    S.append(runway_scene('full_flsim', rr, [(json.loads(rr.pred_xy), COL['ours']), (json.loads(rn.pred_xy), COL['dino'])], leg2, res2,
                          f'{CITY["EDDF"]} (EDDF), runway 07R'))
    S.append(still(card([('Results', 40, INK, True, 26),
                         (f'Position error  {yolo["pos_median_m"]:.0f} m → {ours["pos_median_m"]:.0f} m  ·  corners  {yolo["corner_px_median"]:.2f} → {ours["corner_px_median"]:.2f} px', 28, INK, False, 14),
                         (f'Two runways in view  {T["single_m"]:.0f} m → {T["joint_m"]:.0f} m', 28, INK, False, 14),
                         (f'Unseen image source: transformer {F_["full_dinov2"]["pos_median_m"]:.0f} m vs CNN {F_["full_resnet50"]["pos_median_m"]:.0f} m', 28, INK, False, 40),
                         ('github.com/nisargsonar/detecting-aircraft-position', 24, INK2, False, 0)]), 5))
    out = os.path.join(PROJ, 'demo', 'results_demo.mp4')
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'avc1'), FPS, (W, H)); n = 0; fade = 8
    for sc in S:
        L = len(sc)
        for i, fr in enumerate(sc):
            a = min(1.0, (i + 1) / fade, (L - i) / fade)
            vw.write(cv2.cvtColor((fr.astype(np.float32) * a + np.array(BG, np.float32) * (1 - a)).astype(np.uint8), cv2.COLOR_RGB2BGR)); n += 1
    vw.release(); print(out, f'{n / FPS:.1f} s')
    # poster frames for checking
    for k, idx in enumerate([3, 6, 7, 9]):
        sc = S[idx]; Image.fromarray(sc[-1]).save(os.path.join(PROJ, 'demo', 'out', f'video_frame_{k}.png'))


if __name__ == '__main__':
    main()
