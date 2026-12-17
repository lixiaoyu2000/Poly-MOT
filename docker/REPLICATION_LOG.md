---
venue: IROS
year: 2023
repo: lixiaoyu2000__Poly-MOT
url: https://github.com/lixiaoyu2000/Poly-MOT
commit: 5fead68
paper: "Poly-MOT: A Polyhedral Framework For 3D Multi-Object Tracking"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.sh, docker/prepare_mini.py, docker/run_demo.py
base_image: python:3.7-slim-bullseye
gpu_required: "no"
data: downloaded CenterPoint nuScenes val detections (312 MB, public Google Drive) + nuScenes v1.0-mini metadata tables (33 MB, streamed from the public v1.0-mini.tgz, no account)
demo: Poly-MOT tracker (repo config) on CenterPoint detections of the 2 nuScenes mini_val scenes, official nuScenes tracking eval, plus an ablation (CA model for every class, one-stage association)
run_command: bash docker/fetch_data.sh /path/polymot_data && docker build -t osrr/lixiaoyu2000__poly-mot:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v /path/polymot_data:/data:ro osrr/lixiaoyu2000__poly-mot:demo
result: partial
result_detail: "nuScenes mini_val (2 scenes, 81 frames, 13073 CenterPoint boxes): Poly-MOT AMOTA 0.836 AMOTP 0.321 IDS 3 at 2.2 fps on CPU; ablation (CA for all classes, one-stage) AMOTA 0.809 IDS 6; RESULT: PASS (full val set not run: trainval metadata needs an account)"
fixes: build mini_val ordered detection file + first-token table without trainval metadata; stub nuscenes MapMask (only JSON tables fetched); eval with v1.0-mini/mini_val instead of hard-coded trainval/val; era pins for py3.7 (numpy 1.21.6, motmetrics 1.1.3, lap 0.5.14, nuscenes-devkit 1.1.10 --no-deps); debug asserts off in demo config
image_size: 902 MB
build_minutes: 2
work_minutes: 25
date: "2026-12-16"
---

## Summary

Poly-MOT replicates on CPU in Docker. It is a learning-free tracker, so there is no training and no GPU. The demo runs
the upstream tracking loop (`test.main()`, unchanged) with the paper's `config/nusc_config.yaml` on published
CenterPoint val detections, then scores the result with the official nuScenes `TrackingEval`. nuScenes trainval metadata
needs an account, so evaluation uses the public **v1.0-mini** split. Its 2 `mini_val` scenes are part of val and covered by
the CenterPoint file. Results: AMOTA 0.836 for Poly-MOT and 0.809 for an ablation that drops the category-specific
motion models and the two-stage association. `[demo] RESULT: PASS`.

## Repository

- Entry `test.py` (argparse at import time; `main()` tracking loop; `eval()` hard-coded to `v1.0-trainval`/`val`, default
  paths point to the authors' machine). Config `config/nusc_config.yaml`.
- `data/script/first_frame.py`, `reorder_detection.py` build the ordered detection file and first-frame token table
  (need trainval metadata, hard-coded paths). No detection file, no Docker, no tests bundled.
- Dependencies: `requirements.txt` (unpinned) + `environment.yaml` (python 3.7).

## Steps

1. Read README/code. Same code base as IMM-MOT (IROS 2025, replicated earlier here), so I reused that data path: the
   CenterPoint val detection file `infos_val_10sweeps_withvelo_filter_True.json` (311,732,578 bytes, 6019 val samples,
   public Google Drive link) and the v1.0-mini JSON tables streamed from the public `v1.0-mini.tgz`. Both were already in
   the local data cache, so nothing was downloaded again (`polymot_data` -> IMM-MOT data dir).
2. `Dockerfile`: python 3.7 slim bullseye, pip-only (no apt), pins numpy 1.21.6, scipy 1.7.3, pandas 1.3.5, numba 0.56.4,
   motmetrics 1.1.3, lap 0.5.14, nuscenes-devkit 1.1.10 `--no-deps` + its light deps; single-threaded BLAS; non-root
   `USER`. Built first try (~2 min).
3. `docker/prepare_mini.py` orders the mini_val detections chronologically and writes the first-token table (same format
   as the upstream scripts). `docker/run_demo.py` imports upstream `test.py`, runs `main()` single-process, then
   `TrackingEval(eval_set='mini_val', nusc_version='v1.0-mini')`. It stubs `nuscenes.nuscenes.MapMask` because map PNGs
   are not fetched and not used. It sets `debug.is_debug: False` (only internal asserts). It writes outputs to
   `$POLYMOT_OUT` or a temp dir.
4. Ablation variant: every class uses `LinearKalmanFilter` + `CA` and `association.two_stage: False`. Other settings are
   unchanged.
5. First run passed, with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void`, as the non-root user; wall time 140 s.
   No compiled code, so no parallel build jobs were involved (`--cpus=3` limit applied to the run).

## Result

```
[demo] mini_val: 2 scenes, 81 samples, 13073 CenterPoint boxes (of 6019 val samples in the detection file)
[demo] ===== Poly-MOT on nuScenes mini_val (CenterPoint detections, CPU) =====
[demo] polymot : frames=81 boxes=9388 ids=791 time=37.7s (2.2 fps) AMOTA=0.8357 AMOTP=0.3209 MOTA=0.8010 recall=0.8574 TP=3344.0 FP=494.0 FN=322.0 IDS=3.0
[demo] polymot : per-class AMOTA bicycle=0.552 bus=1.000 car=0.855 motorcycle=0.835 pedestrian=0.858 trailer=nan truck=0.914
[demo] ablation: frames=81 boxes=9388 ids=797 time=37.1s (2.2 fps) AMOTA=0.8087 AMOTP=0.3428 MOTA=0.7537 recall=0.8179 TP=3314.0 FP=493.0 FN=349.0 IDS=6.0
[demo] ablation: per-class AMOTA bicycle=0.459 bus=1.000 car=0.844 motorcycle=0.773 pedestrian=0.876 trailer=nan truck=0.900
[demo] outputs in <temp dir>
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/lixiaoyu2000__Poly-MOT.git
cd lixiaoyu2000__Poly-MOT
bash docker/fetch_data.sh <data>     # 312 MB + v1.0-mini.tgz stream (can be stopped once v1.0-mini/*.json is out)
docker build --progress=plain -t osrr/lixiaoyu2000__poly-mot:demo .
docker run --rm --name osrr_polymot --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro osrr/lixiaoyu2000__poly-mot:demo
# Poly-MOT only:  ... osrr/lixiaoyu2000__poly-mot:demo python /opt/demo/run_demo.py --variants polymot
```
In the run reported here, the data directory was a link to the cache already downloaded for the IMM-MOT replication
(same files, same `docker/fetch_data.sh` sources).

## Limitations / notes

- The paper's numbers (val AMOTA 73.1 / AMOTP 52.1 / IDS 281 with CenterPoint on 150 scenes; test 75.4 with
  LargeKernel3D) were not reproduced. Full val evaluation needs nuScenes v1.0-trainval metadata, which requires an account
  (not registered). mini_val has only 2 scenes / 81 frames and no trailers, so its AMOTA is not comparable to the paper.
- The ablation goes the same way as the paper's design claims (+2.7 AMOTA, fewer IDS, better motorcycle/bicycle). At 2
  scenes this is indicative only. The paper's per-component ablation table was not reproduced.
- Speed: 2.2 fps single-process on 3 CPUs, in line with the paper's ~3 fps on an i9-9940X.
- The detection file is the CenterPoint val output in the Google Drive folder linked from the IMM-MOT README (a follow-up of Poly-MOT).
  The Poly-MOT README only says to get detections from the CenterPoint site.
- nuScenes data is subject to nuScenes' own Terms of Use (https://www.nuscenes.org/terms-of-use); only the v1.0-mini metadata tables are kept. No upstream files modified; `test.py`'s `eval()` is bypassed
  only because it hard-codes trainval/val.

## Reviewer note (2026-12-16)

Partial stands. The unchanged upstream tracker and the paper's config ran on nuScenes mini_val (2 scenes) and were scored with the official TrackingEval. The full val set needs nuScenes trainval metadata behind an account, so the paper's AMOTA 73.1 was not compared. The mini_val ablation points the same way as the paper's claims, but 2 scenes is only an indication. The data cache is shared with the IMM-MOT (IROS 2025) replication, and `docker/fetch_data.sh` downloads the same public files.
