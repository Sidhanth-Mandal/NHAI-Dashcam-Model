# NHAI highway defect detection: Model A and Model B training

Two YOLO26 detectors for NHAI dashcam frames, split by where the objects are:

| Model | Classes | Default | Script |
|---|---|---|---|
| **A** | 13 road-surface classes: Potholes, small_potholes, Cracks, Alligator_cracks, Rutting, Edge_drops, Water_stagnation, Faded_markings, Damaged_road_studs, Damaged_rumble_strips, Damaged_drainage, Damaged_footpath, Garbage | YOLO26-S, 1536 px | `training/train_model_a.py` |
| **B** | 24 roadside asset, structure and scene classes (kerbs, barriers, signs, safety furniture, lights, encroachments, parking, vegetation, licence plates) | YOLO26-S, 1280 px | `training/train_model_b.py` |

| Path | Contents |
|---|---|
| `training/nhai_common.py` | shared pipeline: `prepare`, `train`, `thresholds`, run folders, memory handling |
| `training/train_model_a.py`, `train_model_b.py` | class lists and training settings of each model |
| `run_overnight.sh` | unattended training: new run, automatic crash-restart, then the report |
| `setup_linux.sh` | creates `.venv`, installs PyTorch (CUDA build picked from the driver) + Ultralytics, checks the GPU |
| `docs/` | strategy, dataset overview and acquisition plan, class summary |

Datasets, weights and training outputs are not in git. You copy the prepared dataset to the training machine and tell
the script where it is (see [Paths](#paths)).

## Run folders

Every training gets its own folder, so no run overwrites another:

```
$NHAI_RUNS/model_a/20261208-231500_y26s_1536/        python training/train_model_a.py train
$NHAI_RUNS/model_a/20261209-090000_y26s_1536_smoke/  ... train --smoke
$NHAI_RUNS/model_b/20261208-221000_overnight/        bash run_overnight.sh b
```

| Command | What it does |
|---|---|
| `train` | starts a new run in a new folder |
| `train --resume` | continues the newest unfinished run of that model |
| `train --run NAME` | creates run `NAME`, or continues it if it exists (a folder name or a full path) |
| `thresholds` | report for the newest finished run; `thresholds --run NAME` for another one |

A run keeps the settings it was started with (`run_config.json` in its folder), so a resumed run never changes model
size, image size or epochs. Old Model B runs from before this change (e.g. `runs/model_b_y26s_1280`) still work with
`--run /full/path/to/that/folder`.

## Train on a Linux GPU machine (e.g. the L4)

### 1. Copy the prepared dataset

Pack it on the Windows laptop (`tar` ships with Windows 10/11):

```powershell
tar -cf D:\NHAI_ModelA_data.tar -C D:\NHAI_ModelA --exclude=*.cache data     # Model A, 3.9 GB
tar -cf D:\NHAI_ModelB_data.tar -C D:\NHAI_ModelB --exclude=*.cache data     # Model B, 4.3 GB
```

Copy the `.tar` to the Linux machine and unpack it, for example:

```bash
mkdir -p /data/NHAI_ModelA
tar -xf NHAI_ModelA_data.tar -C /data/NHAI_ModelA      # creates /data/NHAI_ModelA/data
```

Or rebuild it on Linux from the master dataset (35 GB):
`python training/train_model_a.py prepare --src /data/NHAI_Master_Dataset --data /data/NHAI_ModelA/data`.

### 2. Docker only: GPU and shared memory

Data-loading workers pass batches through `/dev/shm`, and Docker's default of 64 MB makes them crash with
"bus error":

```bash
docker run --gpus all --shm-size=16g -it -v /data:/data ubuntu:24.04 bash
```

### 3. Get the code and install

```bash
git clone <your-repo-url> nhai && cd nhai
bash setup_linux.sh            # creates .venv; VENV=/path/to/venv to use your own, CUDA=cu126|cu128|cu130 to force
source .venv/bin/activate
```

`setup_linux.sh` picks the PyTorch CUDA build from the driver: cu130 for driver 580+, cu128 for 570-579, cu126 for
older drivers (fine for L4). It ends with a GPU test and a `/dev/shm` check.

### 4. Tell the scripts where the data is

```bash
echo 'export NHAI_A_DATA=/data/NHAI_ModelA/data' >> ~/.bashrc     # Model A prepared dataset
echo 'export NHAI_B_DATA=/data/NHAI_ModelB/data' >> ~/.bashrc     # Model B prepared dataset
echo 'export NHAI_RUNS=/data/NHAI_runs' >> ~/.bashrc             # root of all runs
source ~/.bashrc
```

A flag overrides the variable for one command, e.g. `--data /mnt/other/data`.

### 5. Smoke test (a few minutes)

```bash
python training/train_model_a.py train --smoke
python training/train_model_a.py thresholds --smoke
```

It prints the batch size chosen from GPU memory and the iterations per second. One full Model A epoch is about
`train images per epoch / (batch × it/s)` seconds plus validation; the image count is in `$NHAI_A_DATA/prepare_report.txt`.

### 6. Full training, unattended

```bash
tmux new -s train
bash run_overnight.sh a                       # or: bash run_overnight.sh a --size m --hours 12
```

Leave tmux with **Ctrl+B, then D** (or `tmux detach-client -s train` from another terminal). Come back with
`tmux attach -t train`. The log is in `logs/`. If training crashes, the script waits 60 s and resumes the same run
(5 tries), then writes the report.

Useful options for a new run: `--size m` (bigger model), `--imgsz 1280` (faster), `--epochs 80`, `--hours 10`
(Ultralytics fits the epoch count to the time), `--batch 8` (if the automatic batch runs out of GPU memory).

### 7. Results

In the run folder:

| File | What it is |
|---|---|
| `weights/best.pt` | the trained model |
| `final_report.txt` | precision, recall, F1 and AP50 per class at per-class thresholds, macro and micro averages, target checks |
| `thresholds.json` | the confidence threshold to use for each class |
| `run_config.json` | the settings the run was started with |
| `results.csv`, `*.png` | per-epoch metrics and plots |

## Google Colab (L4)

Open `colab_train_l4.ipynb` in Colab. In cell 1 set `MODEL = "a"` or `"b"` and where the dataset `.tar` is
(a Drive path or a share link). It extracts the data to the local disk, runs a smoke test, trains with
crash-restart, syncs the run folder to Drive every 3 minutes and releases the runtime when done. Leave `RUN_NAME`
empty for a new run; to resume after a disconnect, put the printed run name into `RUN_NAME` and run all cells again.

## Paths

Every path comes from a flag, else an environment variable, else a default. Nothing has to be edited in the code.

| Flag | Variable | What | Default |
|---|---|---|---|
| `--data` | `NHAI_A_DATA` / `NHAI_B_DATA` (Model B also reads `NHAI_DATA`) | prepared dataset (`train.txt`, `val.txt`, `images/`, `labels/`) | `WORK/data` |
| `--runs` | `NHAI_RUNS` | root of all runs (`model_a/`, `model_b/` inside) | `WORK/runs` |
| `--src` | `NHAI_SRC` | master dataset, read only by `prepare` | Windows: `C:\NHAI_Master_Dataset` |
| `--work` | `NHAI_A_WORK` / `NHAI_B_WORK` | base for the defaults above and downloaded start weights | Windows: `D:\NHAI_ModelA` / `D:\NHAI_ModelB`; Linux: `<repo>/work/model_a` / `<repo>/work` |

The prepared dataset can live anywhere, including a read-only mount: the scripts write their dataset file into the
run folder, never into the data folder.

## Model A notes

- **Frame scale:** 1536 px (0.6× of 2560×1440). Even the smallest classes keep their boxes at that scale; tiling is
  not used because lane markings, cracks, rutting and edge drops are long boxes that tile seams would cut.
- **Unlabelled frames:** frames annotated only for Model B classes were never checked for road defects, so they are
  not used as Model A background and are left out of Model A validation.
- **Merging classes:** `prepare --merge small_potholes=Potholes --data <new folder>` builds a dataset with the two
  pothole classes merged (size can be split again after detection by box area). Same for other pairs.
- **Expectations:** on RDD2022 the best published single models reach P 64–71% / R 56–59% at one threshold. The
  report shows per-class numbers so you can see which classes reach 70% and which do not.

## Windows laptop (RTX 4060, 8 GB)

Same commands with `.venv\Scripts\python`. On Windows, GPU memory also counts against RAM plus the page file, so the
script fits the number of data workers to free memory and stops (resumable with `train --resume`) if memory runs low.
Close the browser before long runs.
