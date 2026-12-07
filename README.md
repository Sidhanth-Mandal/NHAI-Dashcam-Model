# NHAI highway defect detection: Model B training

Model B detects 24 roadside asset, structure and scene classes (kerbs, crash barriers, signboards, safety
furniture, lights, encroachments, parking, vegetation, licence plates) in NHAI dashcam frames. It is a YOLO26-S
detector trained at 1280 px. Everything runs from one script, `training/train_model_b.py`, on Linux or Windows.

| Path | Contents |
|---|---|
| `training/train_model_b.py` | `prepare` (build the Model B dataset), `train`, `thresholds` (per-class confidence + report) |
| `setup_linux.sh` | creates `.venv`, installs PyTorch (CUDA 12.8) + Ultralytics, checks the GPU |
| `requirements.txt` | Python packages (PyTorch is installed separately from the CUDA 12.8 index) |
| `docs/` | strategy, dataset overview and acquisition plan, class summary |

Datasets, weights and training outputs are not in git. You copy the dataset to the training machine and tell the
script where it is (see [Paths](#paths)).

## Train on a Linux GPU machine or container

### 1. Copy the dataset

**Option A, recommended: the prepared Model B dataset** (`D:\NHAI_ModelB\data` on the Windows laptop, 4.3 GB,
about 49,000 files). It already holds the clip-grouped train/val split and the resized images, so training can start
right away. Pack it on Windows (`tar` ships with Windows 10/11):

```powershell
tar -cf D:\NHAI_ModelB_data.tar -C D:\NHAI_ModelB --exclude=*.cache data
```

Copy the `.tar` to the Linux machine and unpack it anywhere, for example:

```bash
mkdir -p /data/NHAI_ModelB
tar -xf NHAI_ModelB_data.tar -C /data/NHAI_ModelB      # creates /data/NHAI_ModelB/data
```

**Option B: the master dataset** (`C:\NHAI_Master_Dataset`, 35 GB) if you want to rebuild the Model B dataset on
the Linux machine, for example after changing classes in the script:

```bash
python training/train_model_b.py prepare --src /data/NHAI_Master_Dataset --data /data/NHAI_ModelB/data
```

### 2. Start the container with the GPU and enough shared memory

Data-loading workers pass batches through `/dev/shm`. Docker's default of 64 MB makes them crash with
"bus error", so give the container more (or use `--ipc=host`):

```bash
docker run --gpus all --shm-size=16g -it -v /data:/data ubuntu:24.04 bash
```

Use any image you like. It needs Python 3.10+ and an NVIDIA driver 570 or newer on the host (CUDA 12.8 is
required for RTX 50xx cards). The PyTorch wheels bring their own CUDA libraries.

### 3. Get the code and install

```bash
git clone <your-repo-url> nhai && cd nhai
bash setup_linux.sh            # creates .venv; VENV=none installs into the current Python instead
source .venv/bin/activate
```

The setup script installs `python3-venv` and the OpenCV system libraries with `apt-get` when it can. Without root
it switches to the headless OpenCV build. It ends by running a test on the GPU and checking `/dev/shm`.

### 4. Tell the script where the data is

```bash
export NHAI_DATA=/data/NHAI_ModelB/data     # the prepared dataset (folder that holds train.txt)
export NHAI_RUNS=/data/NHAI_ModelB/runs     # where runs, reports and thresholds go
```

Put these lines in `~/.bashrc` (or a file you `source`) to keep them. A flag on the command line overrides the
variable for that run, e.g. `--data /mnt/other/data`.

### 5. Run

```bash
python training/train_model_b.py train --smoke        # 1 epoch on 3% of the data: checks pipeline + GPU memory
python training/train_model_b.py thresholds --smoke
python training/train_model_b.py train                # full run (60 epochs, stops early if val stops improving)
python training/train_model_b.py thresholds           # per-class thresholds + precision/recall report
```

Run the full training inside `tmux`, or detached with `nohup`, so it survives a closed SSH session:

```bash
mkdir -p "$NHAI_RUNS"
nohup python training/train_model_b.py train > "$NHAI_RUNS/train.log" 2>&1 &
tail -f "$NHAI_RUNS/train.log"
```

- **Resume:** if the run stops for any reason, run the same `train` command again. It continues from the last
  finished epoch.
- **Batch size:** chosen from GPU memory (16 GB gives 8, 8 GB gives 4). If the smoke run runs out of GPU memory,
  pass `--batch 6`.
- **Time:** the smoke run prints iterations per second. One full epoch is 25,934 images, so it takes
  25,934 / (batch × it/s) seconds, plus validation. To cap the run, pass `--hours 8`, and Ultralytics fits the
  number of epochs to that time.
- **Bigger model:** `--weights yolo26m-objv1-150.pt --batch 4 --name model_b_y26m_1280`. It is about 3× the compute
  of YOLO26-S, so do a smoke run first to check memory and speed.

### 6. Results

Everything is in `$NHAI_RUNS/model_b_y26s_1280/`:

| File | What it is |
|---|---|
| `weights/best.pt` | the trained model |
| `final_report.txt` | precision, recall, F1 and AP50 per class, plus the overall numbers and the 60/60 check |
| `thresholds.json` | the confidence threshold to use for each class |
| `results.csv`, `*.png` | per-epoch metrics and plots |

Copy them back with `scp`, or `tar` the run folder.

## Paths

Every path comes from a flag, else an environment variable, else a default. Nothing has to be edited in the code.

| Flag | Variable | What | Default |
|---|---|---|---|
| `--data` | `NHAI_DATA` | prepared Model B dataset (`train.txt`, `val.txt`, `images/`, `labels/`) | `WORK/data` |
| `--runs` | `NHAI_RUNS` | training runs and reports | `WORK/runs` |
| `--src` | `NHAI_SRC` | master dataset, read only by `prepare` | Windows: `C:\NHAI_Master_Dataset` |
| `--work` | `NHAI_WORK` | base for the two defaults above, and where start weights are downloaded | Linux: `<repo>/work`, Windows: `D:\NHAI_ModelB` |

The prepared dataset can live anywhere, including on a read-only mount. The script writes its dataset file to
`RUNS/_dataset/` and never into the data folder. List files from an older copy that still hold Windows paths are
re-rooted there automatically.

Other options: `python training/train_model_b.py --help`.

## Windows laptop (RTX 4060, 8 GB)

Same commands, run with `.venv\Scripts\python`. The defaults point at `D:\NHAI_ModelB` and `C:\NHAI_Master_Dataset`.
On Windows, GPU memory also counts against RAM plus the page file. At batch 4 the training process needs about
9.5 GB of that, and each data worker another 2.2 GB. The script fits the number of workers to the free memory and stops
(resumable) if memory runs low, so close the browser before long runs.
