"""Headless Poly-MOT demo: track published CenterPoint detections on the nuScenes mini_val scenes with the
upstream tracker (config/nusc_config.yaml) and score them with the official nuScenes tracking metrics
(v1.0-mini ground truth). Also runs an ablation without Poly-MOT's category-specific motion models and
two-stage association, as a sanity check of the paper's design."""
import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time

import yaml

REPO = os.environ.get('POLYMOT_ROOT', '/opt/polymot')
ap = argparse.ArgumentParser()
ap.add_argument('--data', default=os.environ.get('POLYMOT_DATA', '/data'))
ap.add_argument('--out', default=os.environ.get('POLYMOT_OUT') or tempfile.mkdtemp(prefix='polymot_'))
ap.add_argument('--variants', default='polymot,ablation', help='comma list of polymot,ablation')
ap.add_argument('--min_amota', type=float, default=0.3)
a = ap.parse_args()

sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
sys.argv = ['test.py']                       # upstream test.py parses argv at import time
import test as polytest                      # noqa: E402  upstream entry point (main = tracking loop)
from dataloader.nusc_loader import NuScenesloader  # noqa: E402
import nuscenes.nuscenes as nusc_mod         # noqa: E402
from nuscenes.eval.tracking.evaluate import TrackingEval  # noqa: E402
from nuscenes.eval.common.config import config_factory    # noqa: E402
from prepare_mini import prepare             # noqa: E402

nusc_mod.MapMask = lambda *args, **kw: None  # map rasters are not used; only the metadata tables are fetched
nusc_root = os.path.join(a.data, 'nuscenes')
nusc = nusc_mod.NuScenes(version='v1.0-mini', dataroot=nusc_root, verbose=True)
det_path, ft_path, nsamp = prepare(nusc, os.path.join(a.data, 'infos_val_10sweeps_withvelo_filter_True.json'),
                                   os.path.join(a.out, 'inputs'))
with open('config/nusc_config.yaml') as f:
    base_cfg = yaml.safe_load(f)
base_cfg['debug']['is_debug'] = False


def make_cfg(variant):
    cfg = copy.deepcopy(base_cfg)
    if variant == 'ablation':   # one linear CA model for every class, one-stage association
        cfg['motion_model']['filter'] = {k: 'LinearKalmanFilter' for k in cfg['motion_model']['filter']}
        cfg['motion_model']['model'] = {k: 'CA' for k in cfg['motion_model']['model']}
        cfg['association']['two_stage'] = False
    return cfg


summary, ok = {}, True
for variant in a.variants.split(','):
    cfg = make_cfg(variant)
    res_dir = os.path.join(a.out, variant)
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, 'config.json'), 'w') as f:
        json.dump(cfg, f)
    loader = NuScenesloader(det_path, ft_path, cfg)
    t0 = time.time()
    polytest.main(res_dir, 0, 1, loader)
    dt = time.time() - t0
    with open(os.path.join(res_dir, 'results.json')) as f:
        res = json.load(f)['results']
    ntr = sum(len(v) for v in res.values())
    nid = len({b['tracking_id'] for v in res.values() for b in v})
    ev = TrackingEval(config=config_factory('tracking_nips_2019'), result_path=os.path.join(res_dir, 'results.json'),
                      eval_set='mini_val', output_dir=res_dir, verbose=True,
                      nusc_version='v1.0-mini', nusc_dataroot=nusc_root)
    m = ev.main(render_curves=False)
    summary[variant] = dict(frames=len(res), boxes=ntr, track_ids=nid, sec=round(dt, 1), fps=round(len(res) / dt, 1),
                            amota=m['amota'], amotp=m['amotp'], mota=m['mota'], recall=m['recall'],
                            ids=m['ids'], fp=m['fp'], fn=m['fn'], tp=m['tp'],
                            per_class_amota=m.get('label_metrics', {}).get('amota'))
    ok &= len(res) == nsamp and math.isfinite(m['amota']) and m['amota'] >= a.min_amota

print('\n[demo] ===== Poly-MOT on nuScenes mini_val (CenterPoint detections, CPU) =====')
for k, s in summary.items():
    print(f"[demo] {k:8s}: frames={s['frames']} boxes={s['boxes']} ids={s['track_ids']} time={s['sec']}s "
          f"({s['fps']} fps) AMOTA={s['amota']:.4f} AMOTP={s['amotp']:.4f} MOTA={s['mota']:.4f} "
          f"recall={s['recall']:.4f} TP={s['tp']} FP={s['fp']} FN={s['fn']} IDS={s['ids']}")
    print(f"[demo] {k:8s}: per-class AMOTA "
          + ' '.join(f"{c}={v:.3f}" for c, v in (s['per_class_amota'] or {}).items()))
with open(os.path.join(a.out, 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=1)
print(f"[demo] outputs in {a.out}")
print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
