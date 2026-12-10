"""Model A: road surface and ground-level defects (13 classes). YOLO26-S at 1536 px. Runs on Windows and Linux.

    python training/train_model_a.py prepare          build the Model A dataset from the master dataset (--src)
    python training/train_model_a.py train --smoke    1-epoch pipeline + GPU memory check (then `thresholds --smoke`)
    python training/train_model_a.py train            new run in its own folder RUNS/model_a/<date-time>_<tag>/
    python training/train_model_a.py train --resume   continue the newest unfinished run
    python training/train_model_a.py train --run NAME create run NAME, or resume it if it exists
    python training/train_model_a.py thresholds       per-class thresholds + report for the newest finished run
    bash run_overnight.sh a                           train with automatic crash-restart, then thresholds

Paths: --data / NHAI_A_DATA (prepared dataset), --runs / NHAI_RUNS (root of all runs), --src / NHAI_SRC (master
dataset, prepare only). Options for a new run: --size s|m|l, --imgsz, --epochs, --hours, --weights.

Why these choices (see docs/NHAI Highway Defect Detection Strategy.md and the README):
  * 1536 px full frame (0.6x of the 2560x1440 dashcam frames). On this data even the smallest classes keep their
    boxes at that scale: <2% of small_potholes / Faded_markings / road-stud boxes fall under 8 px at 0.5x. Tiling
    was not used: lane markings, cracks, rutting and edge drops are long, thin boxes that tile seams would cut.
  * YOLO26-S: on RDD2022 (DetectionBench) YOLO26-S and -M score the same (61.3 vs 61.2 mAP50), so the extra
    compute goes into resolution instead. `--size m` is available.
  * Frames annotated only for Model B classes were never checked for road defects. They are not used as Model A
    background in training and are left out of validation, so unlabelled defects do not count as false positives.
  * Faded_markings (17.5k boxes) is capped at 6,000 train boxes; rare classes are repeated up to 3x (RFS).
"""

from pathlib import Path

from nhai_common import ModelSpec, main

# (source id in labels.txt, name). The list index is the Model A class id.
MODEL_A = [
    (0, "Potholes"), (38, "small_potholes"), (1, "Cracks"), (42, "Alligator_cracks"), (2, "Rutting"),
    (4, "Edge_drops"), (10, "Water_stagnation"), (24, "Faded_markings"), (18, "Damaged_road_studs"),
    (19, "Damaged_rumble_strips"), (9, "Damaged_drainage"), (11, "Damaged_footpath"), (34, "Garbage"),
]

TRAIN_ARGS = dict(
    imgsz=1536,
    device=0,
    optimizer="MuSGD", lr0=0.01, momentum=0.9, warmup_bias_lr=0.0,
    warmup_epochs=3.0,
    patience=15,
    close_mosaic=10,
    cls_pw=0.25,
    hsv_h=0.015, hsv_s=0.35, hsv_v=0.3,  # moderate: Faded_markings is judged by paint brightness and saturation
    degrees=0.0, shear=0.0, perspective=0.0, translate=0.1, scale=0.5,
    fliplr=0.5, flipud=0.0,  # road damage has no left/right meaning; the sky must stay on top
    mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
    amp=True, cache=False, deterministic=False, seed=0,
    plots=True, val=True,
)

SPEC = ModelSpec(
    key="a",
    title="Model A (road surface and ground level)",
    classes=MODEL_A,
    train_args=TRAIN_ARGS,
    caps={"Faded_markings": 6000},
    max_side=1536,
    bg_only_empty=True,
    val_needs_label=True,
    default_size="s",
    default_epochs=60,
    data_env=("NHAI_A_DATA",),
    work_env=("NHAI_A_WORK",),
    work_windows=r"D:\NHAI_ModelA",
    work_linux=str(Path(__file__).resolve().parents[1] / "work" / "model_a"),
    targets=(0.70, 0.85),
    notes=("Reference: on RDD2022 (potholes + 3 crack types) the best published single models reach P 64-71% / "
           "R 56-59% at one threshold (DetectionBench). Per-class F1-optimal thresholds help, but cracks, rutting and "
           "edge drops are usually the classes that stay below target."),
)

if __name__ == "__main__":
    main(SPEC, __doc__)
