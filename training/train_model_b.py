"""Model B: roadside assets, structures and scene (24 classes). YOLO26-S at 1280 px. Runs on Windows and Linux.

    python training/train_model_b.py train --smoke    1-epoch pipeline + GPU memory check (then `thresholds --smoke`)
    python training/train_model_b.py train            new run in its own folder RUNS/model_b/<date-time>_<tag>/
    python training/train_model_b.py train --resume   continue the newest unfinished run
    python training/train_model_b.py train --run NAME create run NAME, or resume it if it exists (used by
                                                      run_overnight.sh, so a crash-restart continues the same run)
    python training/train_model_b.py thresholds       per-class thresholds + report for the newest finished run
    python training/train_model_b.py prepare          build the Model B dataset from the master dataset

Paths come from flags or environment variables (see README.md):
    --data / NHAI_B_DATA (or NHAI_DATA)   prepared dataset      --runs / NHAI_RUNS   root of all runs
    --src  / NHAI_SRC                     master dataset (prepare only)

prepare
  * keeps the 24 Model B classes (renumbered 0-23); Model A classes become background
  * paints the 9 classes left out for now grey (ignore regions)
  * clip-grouped, class-stratified train/val split of NHAI dashcam frames (clips, VLC sessions, Label Studio video
    stretches and near-identical frames never straddle the split); public and non-dashcam images are train-only
  * caps Signboards and Faded_kerbs at 6,000 train boxes, ~6% background frames, Repeat Factor Sampling (max 3x)
  * writes 1280-px JPEG copies
train
  YOLO26-S from Objects365 weights, 1280 px, MuSGD, mild inverse-frequency class weights (cls_pw), lighter colour
  jitter for the faded/visibility classes, mosaic off for the last 10 epochs, early stopping
"""

from nhai_common import ModelSpec, main

MODEL_B = [
    (6, "Damaged_kerbs"), (7, "Faded_kerbs"), (12, "Damaged_CC"), (14, "Faded_CC"), (13, "Damaged_MBCB"),
    (37, "Damaged_PGR"), (30, "Unauthorized_median_openings"), (23, "Damaged_anti_glare"),
    (16, "Signboards"), (15, "Damaged_signboards"), (35, "Safety_signboard_visibility"),
    (17, "blinker"), (20, "Damaged_object_hazard_marker"), (22, "Damaged_delineators"), (21, "Damaged_attenuators"),
    (25, "Damaged_bus_shelters"), (26, "Damaged_street_lights"), (27, "Non_functional_street_lights"),
    (29, "Inappropriate_diversions"), (31, "Encroachments"), (32, "Illegal_parking"), (33, "Illegal_stalls"),
    (5, "Vegetation"), (36, "License_plate"),
]

TRAIN_ARGS = dict(
    imgsz=1280,
    device=0,
    optimizer="MuSGD", lr0=0.01, momentum=0.9, warmup_bias_lr=0.0,  # what optimizer=auto picks for runs this long
    warmup_epochs=3.0,
    patience=15,
    close_mosaic=10,
    cls_pw=0.25,  # inverse-frequency class weights, damped (weights span ~2x on this data); RFS does the rest
    hsv_h=0.015, hsv_s=0.35, hsv_v=0.3,  # lighter than default 0.7/0.4: faded paint must not look fresh or vice versa
    degrees=0.0, shear=0.0, perspective=0.0, translate=0.1, scale=0.5,
    fliplr=0.5, flipud=0.0,  # sign classes are conditions, not sign types, so a mirrored sign keeps its label
    mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,  # copy_paste needs polygons; boxes only here
    amp=True, cache=False, deterministic=False, seed=0,
    plots=True, val=True,
)

SPEC = ModelSpec(
    key="b",
    title="Model B (roadside assets, structures, scene)",
    classes=MODEL_B,
    train_args=TRAIN_ARGS,
    caps={"Signboards": 6000, "Faded_kerbs": 6000},
    max_side=1280,
    default_size="s",
    default_epochs=60,
    # measured: YOLO26-S @1280 uses ~5.5 GB at batch 4 and ~10.3 GB at batch 8
    batch_for_gpu=lambda gib, size: (12 if gib >= 22 else 8 if gib >= 14.5 else 4 if gib >= 7.3 else 2)
    if size == "s" else max(1, int((gib - 2.5) / (1.3 * {"n": 0.45, "m": 2.0, "l": 2.5, "x": 4.0}.get(size, 2.0)))),
    data_env=("NHAI_B_DATA", "NHAI_DATA"),
    work_env=("NHAI_B_WORK", "NHAI_WORK"),
    work_windows=r"D:\NHAI_ModelB",
    work_linux=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "work"),
    targets=(0.6,),
)

if __name__ == "__main__":
    main(SPEC, __doc__)
