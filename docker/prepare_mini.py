"""Build the inputs test.py expects (chronologically ordered detection file + first-frame token
table, cf. data/script/first_frame.py and reorder_detection.py) restricted to the nuScenes
`mini_val` scenes, which are a subset of the nuScenes val split covered by the CenterPoint file."""
import json
import os
from nuscenes.utils.splits import create_splits_scenes


def prepare(nusc, det_path, out_dir, split='mini_val'):
    os.makedirs(out_dir, exist_ok=True)
    scenes = set(create_splits_scenes()[split])
    dets = json.load(open(det_path))
    ordered, first = {}, []
    for scene in nusc.scene:
        if scene['name'] not in scenes:
            continue
        tok = scene['first_sample_token']
        first.append(tok)
        while tok != '':
            if tok not in dets['results']:
                raise KeyError(f'sample {tok} of {scene["name"]} missing from detection file')
            ordered[tok] = dets['results'][tok]
            tok = nusc.get('sample', tok)['next']
    det_out = os.path.join(out_dir, 'val_centerpoint_minival.json')
    ft_out = os.path.join(out_dir, 'nusc_first_token.json')
    json.dump({'results': ordered, 'meta': dets['meta']}, open(det_out, 'w'))
    json.dump(first, open(ft_out, 'w'))
    nbox = sum(len(v) for v in ordered.values())
    print(f'[demo] {split}: {len(first)} scenes, {len(ordered)} samples, {nbox} CenterPoint boxes '
          f'(of {len(dets["results"])} val samples in the detection file)')
    return det_out, ft_out, len(ordered)
