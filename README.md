# Worm locomotion analysis with a modified Tierpsy Tracker

Code and sample data accompanying *[paper title, to be added]*.

Worm videos are tracked with a modified version of Tierpsy Tracker (included
in `TierpsyTracker_modified/`). Per-worm features are exported to CSV, frames
where Tierpsy swapped head and tail are corrected manually via custom tool, and a Python pipeline turns
each worm's speed and track into general, active-only and normalized summary
tables and plots.

> **About Tierpsy Tracker.** Tierpsy Tracker is not our software. It was
> developed by the MRC-LMS Behavioural Phenomics Lab at Imperial College
> London and is published at <https://github.com/Tierpsy/tierpsy-tracker>
> (Javer et al., *Nature Methods* 2018). The copy in
> `TierpsyTracker_modified/tierpsy-tracker/` is a **modified version** of the
> original, not an official Tierpsy release: it starts from the original
> code at commit `2653ecb`, with four files changed. See
> [Tierpsy Tracker: original and modified version](#tierpsy-tracker-original-and-modified-version)
> for what changed, and [Citations](#citations) for the original papers. For the
> unmodified software, use the original repository.

## Repository layout

```
custom_python_scripts/       analysis code (run commands from this folder)
├── run_pipeline.py          batch analysis: CSVs → tables and plots
├── worm_analysis/           analysis package, notebook (worm_analysis.ipynb), environment.yml
├── video_processing/        Tierpsy CSV export, head/tail-corrected speeds,
│                            FPS table, sample-video download
├── head_tail_flips/         interactive tool for marking head/tail-swap frame ranges
└── USEFUL_COMMANDS.txt      every processing step, with commands
Sample_data/                 one real recording (071026_HML1630_01) in the layout
                             the code expects, with the paper's head/tail-corrected
                             speeds (and a backup copy); its README explains it
TierpsyTracker_modified/     modified version of Tierpsy Tracker (original:
                             github.com/Tierpsy/tierpsy-tracker), its conda
                             environment and INSTALL_INSTRUCTIONS.txt
```

## Quick start (sample data)

Needs conda (Miniforge or Anaconda).

```bash
git clone <this repository's URL>
cd <repository folder>/custom_python_scripts
conda env create -f worm_analysis/environment.yml
cd worm_analysis
conda activate worm-analysis
jupyter lab worm_analysis.ipynb
```

This analyses the sample recording and writes its outputs to
`custom_python_scripts/output/HML1630/`. This analysis can also be run through the run_pipeline.py script. 

The sample's head/tail-corrected speeds (`*_speed_fixed.csv`) are the
hand-corrected files used for this video in the paper, so the analysis gives
the same data as the paper for this recording. If you redo the whole process
yourself, including marking head/tail swaps with the flip-range tool, frame
choices that differ from the paper's can give very slightly different results.
A backup of the paper's files is in `Sample_data/Fixed_speeds_backup/`; see
`Sample_data/README.md`.

## Using your own videos

Run every command below from `custom_python_scripts/`. Each script reads from
and writes to one **data root**, a folder laid out like `Sample_data/` (see
`Sample_data/README.md`). The default data root is `Sample_data/`. To use your
own folder, pass `--data-root /path/to/my_data` to each script, or set it once
for the terminal session:

```bash
export WORM_DATA_ROOT=/path/to/my_data
```

| Step | What it does | Script | Environment |
|---|---|---|---|
| 1 | Track the worms and compute Tierpsy features | Tierpsy Tracker | `tierpsy` |
| 2 | Feature extraction: export per-worm CSVs | `video_processing/export_tierpsy_csvs.py` | `worm-analysis` |
| 3a | Mark the frames where head and tail are swapped | `head_tail_flips/flip_range_tool.py` | `ht_flip` |
| 3b | Write the head/tail-corrected speeds | `video_processing/make_fixed_speeds_from_excel.py` | `worm-analysis` |
| 4 | Build the FPS table | `video_processing/build_video_fps_table.py` | `worm-analysis` |
| 5 | Analyse | `run_pipeline.py` or `worm_analysis/worm_analysis.ipynb` | `worm-analysis` |

The examples use the sample video, `071026_HML1630_01`; replace it with your
own video's name. Video names follow `<MMDDYY>_<strain>_<NN>`, and the strain
(the part after the date) names the folder the CSVs go into (see the naming
rules in `Sample_data/README.md`).

### 1. Track with Tierpsy

Set up the `tierpsy` environment and install the modified Tierpsy Tracker with
`TierpsyTracker_modified/INSTALL_INSTRUCTIONS.txt` (steps 1–4), then process
the videos (step 5 of the same file). For each video,
Tierpsy writes `MaskedVideos/<video>.hdf5` and `Results/<video>_featuresN.hdf5`.
Keep the two folders side by side and put them anywhere under
`<data root>/Videos/`; the scripts search `Videos/` and its subfolders.

### 2. Feature extraction: export per-worm CSVs

Tierpsy stores every worm's features in `<video>_featuresN.hdf5`. The analysis
uses two of them, whole-body speed and blob perimeter, read from one CSV file
per worm and feature. `export_tierpsy_csvs.py` writes these files.

**Set up the `worm-analysis` environment** (once; skip this if you already
created it in the Quick start). It needs conda (Miniforge or Anaconda). From
`custom_python_scripts/`:

```bash
conda env create -f worm_analysis/environment.yml
```

This installs the exact package versions used for the paper. If conda cannot
resolve them on your platform, see [Environments](#environments). Steps 3b, 4
and 5 use the same environment. Activate it in each new terminal:

```bash
conda activate worm-analysis
```

**List the worms in the video.** `--video` takes the full video name or any
part of it that is unique (for example `HML1630_01`):

```bash
python video_processing/export_tierpsy_csvs.py --video 071026_HML1630_01 --list-worms
```

This prints one row per worm: its number (`W1`, `W2`, …), the number of frames
it was tracked in (`n_rows`), and its first and last frame. The sample video
has 19 tracked entities. The sample data uses W1–W8, W10 and W26 and real individual animals; the other nine (W40,
W253–W260) are track fragments of at most 471 frames.

The worm numbers are Tierpsy's `worm_index_manual`, the numbers shown in
Tierpsy Tracker Viewer. This column is present only in videos whose tracks
were curated in the Viewer. If your features file does not have it, the export
stops with an error.

**Export the worms you want to analyse:**

```bash
python video_processing/export_tierpsy_csvs.py --video 071026_HML1630_01 --animals 1-8,10,26
```

`--animals` takes numbers, ranges and `W` names (`1-8,10,26`, `W1 W3`,
`1 2 5`), or `all` for every worm in the file. With `all`, short fragments are
exported too; the analysis skips worms tracked in fewer than half of the
video's frames (`--min-frames` in `run_pipeline.py` changes this).

For each worm, the export writes two files to `<data root>/Tierpsy_csvs/<strain>/`:

| File | Columns | Contents |
|---|---|---|
| `<video>_TS_W<n>_speed.csv` | `time,speed` | Tierpsy's raw signed whole-body speed. Its sign depends on which end Tierpsy called the head (step 3). |
| `<video>_TS_W<n>_blob_perimeter.csv` | `time,blob_perimeter` | Blob perimeter |

`time` is the video frame number (0, 1, 2, …). Each file has one row per frame
in which Tierpsy tracked the worm. The speed is empty in some of these frames,
for example where Tierpsy has no skeleton for the worm.

Other options (`--help` lists them all):

| Option | Effect |
|---|---|
| `--dry-run` | Print what would be written, without writing |
| `--data-root PATH` | Read `PATH/Videos/` and write to `PATH/Tierpsy_csvs/` |
| `--features FILE` | Use this `featuresN.hdf5` file instead of searching for `--video` |
| `--search-root PATH` | Search this folder for the features file (default: `<data root>/Videos/`) |
| `--strain NAME` | Name of the strain folder (default: taken from the video name) |
| `--output DIR` | Write the CSVs to this folder instead |
| `--time-unit seconds` | Write seconds in the `time` column instead of frame numbers. The default, frame numbers, matches the frame numbers used in step 3. |

Running the export again replaces the `*_speed.csv` and `*_blob_perimeter.csv`
files it writes; with the default options it does not change
`*_speed_fixed.csv`. To export more Tierpsy features, add them to
`DEFAULT_EXPORTS` near the top of the script; the analysis ignores them.

### 3. Head/tail correction

Tierpsy decides which end of a worm is the head in every frame, and its speed
is positive when the worm moves toward that end. In some frames Tierpsy mislables 
the head and tail. There, the sign of the speed is wrong: forward movement is
recorded as reverse and reverse as forward. The analysis uses the sign to tell
forward from reverse movement, so these frames are corrected by hand, in two
steps:

- **3a.** Find the frames where head and tail are swapped, with the flip-range
  tool. It saves a list of frame ranges and does not change any speed file.
- **3b.** Write `*_speed_fixed.csv` files, which are the raw speeds with the
  sign reversed inside those ranges. The analysis reads these files.

#### 3a. Mark the swapped frames with the flip-range tool

**Set up the `ht_flip` environment** (once). The tool has its own conda
environment. From `custom_python_scripts/`:

```bash
conda env create -f head_tail_flips/environment.yml
```

Then activate it and start the tool. The tool opens an interactive window, so
run it on a computer with a screen:

```bash
conda activate ht_flip
python -m head_tail_flips.flip_range_tool --video 071026_HML1630_01 --worms 1-8,10,26
```

`--worms` takes numbers and ranges without the `W` (`1,2,5-8`). The tool reads
the masked video and the features file from `Sample_data/Videos/`, or from
`$WORM_DATA_ROOT/Videos/` if that is set; use `--root /path/to/folder` if your
Tierpsy output is somewhere else. It does not need the CSVs from step 2.
`python head_tail_flips/flip_range_tool.py ...` with the same options also
works.

**Clips to review.** For each worm, the tool proposes a short clip (31 frames)
around every point where a swap is likely to start or end:

| Proposal | Where |
|---|---|
| `tip_appear` | Tierpsy finds the worm's head and tail again, including the worm's first frame and its return after a gap in the track |
| `tip_disappear` | Tierpsy loses the head and tail, or the track has a gap |
| `tip_collapse` | Head and tail come close together (the worm is coiled or tightly bent) |
| `tip_jump` | While the worm is bent or coiled, the head and tail positions jump as if they had traded places |

The terminal prints how many clips each worm has; the sample's 10 worms have
425 in all. The clips are shown one after another, worm by worm, and each plays
in a loop.

**The window:**

- **SHAPE** (top left): the worm, centred, with the end Tierpsy calls the head
  (cyan **H**) and the tail (green **T**).
- **MOTION** (top right): a fixed view around the worm with its path, to see
  which way it is moving.
- **Speed panel**: Tierpsy's signed speed through the clip. Cyan band: the
  proposed event. Gold: ranges already marked. Red band: the range being
  marked. Red line: the frame being shown.
- **Frame strip**: thumbnails of the clip's frames. Click one to centre the
  clip on that frame.
- **Right**: the ranges already marked for this worm.
- **Top**: clip number, worm, frame number under the playhead, and the open
  range, if any.
- **Bottom**: the keys.

**Marking a range.** A swap is a run of frames in which the cyan **H** is on
the worm's tail. When Tierpsy swaps head and tail, H and T trade places in the
SHAPE panel, and the sign of the speed flips even though the worm's movement
has not changed. Mark the first and last swapped frames:

1. Move to the first swapped frame (`space` pauses, `,` and `.` step one frame,
   or click a thumbnail) and press `s`.
2. Move to the last swapped frame and press `e`. A swap can last much longer
   than one clip. The open range stays open while you go on to the worm's later
   clips with `j`, or while you show more frames around the clip with `+` (up
   to 801 frames). `g` and `h` jump to the open range's start and end.
3. Press `a` to accept the range. It is saved to the output file at once.

Frame numbers are absolute video frames, the same numbers as the `time` column
in the step 2 CSVs. If a clip shows no swap, press `j` to go to the next one.

| Key | Action |
|---|---|
| `space` | Pause or play |
| `,` / `.` | Step back / forward one frame |
| `r` | Replay the clip from its start |
| `j` / `k` (or → / ←) | Next / previous clip; an open range stays open |
| `+` / `-` | Show more / fewer frames around the clip centre |
| `c` | Centre the clip on the current frame |
| `[` / `]` | Move the clip centre 2 frames back / forward |
| `0` | Go back to the clip's original centre |
| click a thumbnail | Centre the clip on that frame |
| `s` / `e` | Set the start / end of a range at the current frame |
| `a` | Accept the open range (saves it) |
| `Esc` | Cancel the open range |
| `g` / `h` | Jump to the open range's start / end |
| `x` | Delete this worm's last accepted range |
| `d` | Delete the accepted range that covers the current frame |
| `t` | Type a range as `start,end` in the terminal |
| `q` | Save and quit |

**Output.** The ranges are saved to
`head_tail_flips/data/<video>_ht_flip_ranges.csv` (or to `--out FILE`), one row
per range:

```
video,worm,frame_start,frame_end,n_frames,source,note
```

`frame_start` and `frame_end` are both included in the range. `source` is the
kind of clip the range was started in (`typed` for ranges entered with `t`).
The file is saved after every accept or delete and when you quit. If you run
the tool again with the same output file, it loads the ranges already there,
so you can stop and continue later.

Other options: `--half` (half-length of a clip, default 15 frames),
`--max-half` (largest half-length `+` can reach, default 400),
`--tasks-out FILE` (save the list of proposed clips), and the thresholds that
decide which clips are proposed (`--tip-collapse-ratio`, `--tip-jump-score`,
`--tip-jump-max-ht-ratio`, `--tip-jump-min-compactness`; see `--help`).

**Ranges from Excel instead.** You can also list the ranges in an Excel
workbook: one sheet per video; in row 1, one column per worm whose header
contains its number (`W1`, `W2 (366)`, …); below it, one range per cell,
written `start, end` (both frames included). Cells that cannot be read are
skipped with a warning.

#### 3b. Write the corrected speeds

This step runs in the `worm-analysis` environment from step 2.

```bash
conda activate worm-analysis
python video_processing/make_fixed_speeds_from_excel.py --ranges head_tail_flips/data/071026_HML1630_01_ht_flip_ranges.csv
```

For every `<video>_TS_W<n>_speed.csv` of that video in
`<data root>/Tierpsy_csvs/<strain>/`, this writes
`<video>_TS_W<n>_speed_fixed.csv` next to it. The fixed file has the same rows
as the raw speed, with the sign of the speed reversed in every frame inside
one of that worm's ranges. Worms with no ranges get an unchanged copy, so every
worm has a fixed file. The script prints each worm's ranges and how many rows
it reversed, and warns about ranges for worms that have no speed CSV.

With an Excel workbook, or when nothing needs correcting:

```bash
# Ranges in an Excel workbook (one sheet per video)
python video_processing/make_fixed_speeds_from_excel.py --excel my_frame_flips.xlsx --sheet 1630_01 --video 071026_HML1630_01

# No swaps: every fixed file is a copy of the raw speed
python video_processing/make_fixed_speeds_from_excel.py --no-flips --video 071026_HML1630_01
```

Add `--dry-run` to print what would be written without writing,
`--data-root PATH` for your own data, or `--csv-dir DIR` to use another CSV
folder.

**This replaces the video's existing `*_speed_fixed.csv` files.** For the
sample video, those are the paper's corrected speeds. To put them back:

```bash
cp ../Sample_data/Fixed_speeds_backup/HML1630/*_speed_fixed.csv ../Sample_data/Tierpsy_csvs/HML1630/
```

After you change any ranges, run step 3b again, then the analysis.

### 4. Build the FPS table

In the `worm-analysis` environment from step 2:

```bash
conda activate worm-analysis
python video_processing/build_video_fps_table.py
```

This writes `<data root>/video_fps.csv`, with each video's true frame rate:
its number of frames divided by 600 s. The code assumes 10-minute recordings;
see `Sample_data/README.md` to change this.

### 5. Analyse

In the `worm-analysis` environment from step 2:

```bash
conda activate worm-analysis
python run_pipeline.py
```

This analyses every strain folder in `<data root>/Tierpsy_csvs/` and writes
the results to `output/<strain>/` (`python run_pipeline.py --help` lists the
options).

To use the notebook instead, open it and set `DATA_ROOT` in its setup cell:

```bash
jupyter lab worm_analysis/worm_analysis.ipynb
```

The notebook runs on the kernel "Python (worm-analysis)". If Jupyter does not
list that kernel, register the environment once (with it active), then reopen
the notebook:

```bash
python -m ipykernel install --user --name worm-analysis --display-name "Python (worm-analysis)"
```

`USEFUL_COMMANDS.txt` has all the
commands in one place.

## Large files (on Zenodo, not in this repository)

| What | Where | How to get it |
|---|---|---|
| Raw sample video `071026_HML1630_01.avi` (6.5 GB) | [doi:10.5281/zenodo.24546189](https://doi.org/10.5281/zenodo.24546189) | `python video_processing/download_sample_video.py` (from `custom_python_scripts/`) |
| Tierpsy Tracker test data (901 MB) | [Zenodo record 3837679](https://zenodo.org/records/3837679), published by the Tierpsy developers | `tierpsy_tests --download_files` (`TierpsyTracker_modified/INSTALL_INSTRUCTIONS.txt`, step 6) |

Neither is needed to run the analysis on the sample data.

## Environments

Three conda environments, each with an exact-version `environment.yml`:

| Environment | File | Used for |
|---|---|---|
| `worm-analysis` | `custom_python_scripts/worm_analysis/environment.yml` | analysis, notebook, CSV export, fixed speeds, FPS table |
| `ht_flip` | `custom_python_scripts/head_tail_flips/environment.yml` | head/tail flip-range tool |
| `tierpsy` | `TierpsyTracker_modified/environment.yml` | modified Tierpsy Tracker |

All three were recorded on macOS on Apple silicon (osx-arm64). Other platforms
were not tested; comments in each file say which entries to delete if conda
cannot resolve them.

## Tierpsy Tracker: original and modified version

### Original

Tierpsy Tracker was developed by the MRC-LMS Behavioural Phenomics Lab at
Imperial College London.

- Source code: <https://github.com/Tierpsy/tierpsy-tracker>
- Website: <https://tierpsy.com>
- License: MIT, Copyright (c) 2017 Medical Research Council
- Papers: see [Citations](#citations)

### Modified version in this repository

`TierpsyTracker_modified/tierpsy-tracker/` is a modified version of the
original. It was copied from the original repository at commit
[`2653ecb`](https://github.com/Tierpsy/tierpsy-tracker/commit/2653ecb3697602e3d6d763c92bc5fb1864c60f15)
(`development` branch, 18 May 2026). Compared with that commit:

- 298 files are unchanged.
- 4 files were modified:
  - `tierpsy/features/open_worm_analysis_toolbox/prefeatures/basic_worm.py`
  - `tierpsy/gui/GetAllParameters.py`
  - `tierpsy/gui/MWTrackerViewer.py`
  - `tierpsy/gui/PlotFeatures.py`
- 1 file was added: `requirements-macos_fixed.txt`.

To see every change, compare the original commit with the modified copy (from
this repository's top folder):

```bash
git clone https://github.com/Tierpsy/tierpsy-tracker.git tierpsy-original
git -C tierpsy-original checkout 2653ecb3697602e3d6d763c92bc5fb1864c60f15
diff -ru tierpsy-original/tierpsy TierpsyTracker_modified/tierpsy-tracker/tierpsy
```

The modified version keeps the original's MIT license and copyright notice
(`TierpsyTracker_modified/tierpsy-tracker/LICENSE`) and its README
(`TierpsyTracker_modified/tierpsy-tracker/README.md`). Install it with
`TierpsyTracker_modified/INSTALL_INSTRUCTIONS.txt`.

## License

The code written for this repository is released under the MIT License
(`LICENSE`). The modified Tierpsy Tracker in
`TierpsyTracker_modified/tierpsy-tracker/` remains under Tierpsy Tracker's
original MIT License, Copyright (c) 2017 Medical Research Council
(`TierpsyTracker_modified/tierpsy-tracker/LICENSE`). The raw sample video on
Zenodo is licensed CC BY 4.0.

## Citations

### Tierpsy Tracker

If you use Tierpsy Tracker, including the modified version in this
repository, please cite the original Tierpsy Tracker papers:

- Javer, A., Currie, M., Lee, C. W., Hokanson, J., Li, K., Martineau, C. N.,
  Yemini, E., Grundy, L. J., Li, C., Ch'ng, Q., Schafer, W. R., Nollen, E. A. A.,
  Kerr, R. & Brown, A. E. X. An open-source platform for analyzing and sharing
  worm-behavior data. *Nature Methods* **15**, 645–646 (2018).
  <https://doi.org/10.1038/s41592-018-0112-1>
- Javer, A., Ripoll-Sánchez, L. & Brown, A. E. X. Powerful and interpretable
  behavioural features for quantitative phenotyping of *Caenorhabditis
  elegans*. *Philosophical Transactions of the Royal Society B* **373**,
  20170375 (2018). <https://doi.org/10.1098/rstb.2017.0375>
