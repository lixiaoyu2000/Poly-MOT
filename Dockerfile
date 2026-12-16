# Poly-MOT (IROS 2023) -- CPU-only Docker replication
#
# Learning-free 3D MOT (tracking-by-detection) on nuScenes. No GPU, no neural network: the tracker consumes
# published CenterPoint detections; results are scored with the official nuScenes tracking evaluation (AMOTA ...).
#
# 1) fetch public data on the host (no account needed; 312 MB download + v1.0-mini.tgz stream, ~0.35 GB kept):
#      bash docker/fetch_data.sh /path/to/polymot_data
#    -> /path/to/polymot_data/infos_val_10sweeps_withvelo_filter_True.json (CenterPoint val detections)
#    -> /path/to/polymot_data/nuscenes/v1.0-mini/*.json   (metadata tables only)
# 2) build + run (tracks the 2 nuScenes mini_val scenes with config/nusc_config.yaml and evaluates them,
#    plus an ablation: CA model for all classes, one-stage association):
#      docker build -t osrr/lixiaoyu2000__poly-mot:demo .
#      docker run --rm --name osrr_polymot -v /path/to/polymot_data:/data:ro osrr/lixiaoyu2000__poly-mot:demo
#    prints "[demo] RESULT: PASS|FAIL".   Only Poly-MOT: append  python /opt/demo/run_demo.py --variants polymot
#    Full val set (needs nuScenes v1.0-trainval metadata, account required): see docker/REPLICATION_LOG.md.
FROM python:3.7-slim-bullseye

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# versions contemporary with python 3.7 / motmetrics 1.1.3 (required by the nuScenes tracking eval)
RUN pip install numpy==1.21.6 && pip install scipy==1.7.3 pandas==1.3.5 numba==0.56.4 sympy==1.10.1 \
        motmetrics==1.1.3 shapely==1.8.5.post1 pyquaternion==0.9.9 pyyaml==6.0.1 tqdm==4.66.1 lap==0.5.14 \
        matplotlib==3.5.3 opencv-python-headless==4.8.1.78 \
    && pip install --no-deps nuscenes-devkit==1.1.10 \
    && pip install descartes==1.1.0 fire==0.5.0 scikit-learn==1.0.2 Pillow==9.5.0 cachetools==5.3.1

COPY . /opt/polymot
COPY docker/run_demo.py docker/prepare_mini.py /opt/demo/
RUN useradd -m -u 1000 polymot
WORKDIR /opt/polymot
USER polymot
CMD ["python", "/opt/demo/run_demo.py"]
