# Formula 1 Onboard Localization

Given a short forward-facing onboard clip, identify the circuit, estimate where in the lap the clip starts and ends, and recover six points along the driven path.

For circuits with annotated video, the pipeline retrieves nearby training frames using DINOv2 descriptors and fits a smooth position curve. It checks visually overlapping clips for same-lap telemetry transfer. For circuits with only a map, a video-based ego-motion model estimates speed and yaw rate. The system links overlapping clips, aligns their combined heading profile to the track geometry and estimates path spacing with a lap speed model.

Training video covered **20 circuits**. The test split added **three map-only circuits**. Same-lap transfer depends on overlap in the original split, and the reported run used two manually chosen settings from map-only chain diagnostics.

## Run

Use Python 3.11+, FFmpeg and FFprobe. Supply authorized access to the original onboard clips and place the circuit maps, telemetry and split metadata under `data/meta/`. The CPU stages consume MP4s from `data/mp4/{train,validation}/` and cached outputs from the GPU stages.

```sh
python -m pip install -r requirements.txt
python gpu/extract.py train --archive path/to/train.tar --root artifacts --segments 1 --hw 0
python gpu/extract.py validation --archive path/to/validation.tar --root artifacts --segments 1 --hw 0
python gpu/embed_retrieve.py --root artifacts --embed --retrieve --cv --xall
python scripts/seen_predict.py --help
python scripts/unseen_chain.py --help
```

[gpu](gpu/) contains frame extraction, embedding, position-head and ego-motion code. [scripts](scripts/) contains the two localization paths and CSV export. The full run requires the original video archives and intermediate predictions generated from them.

**Authors** · Tatsat Bhatnagar and Rishi Ajith. Developed for NYU Computer Vision (CS-GY 6643).
