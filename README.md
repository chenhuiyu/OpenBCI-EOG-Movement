# OpenBCI eye movement recognition

**From two electrooculography channels to five gaze directions.** This project pairs an OpenBCI Cyton acquisition experiment with a small convolutional classifier. Replay the bundled recordings locally without a board, a GUI or mouse control.

[Replay](replay.py) · [Window extraction](getDataFromCSV.py) · [Training experiment](07-buildModel.py) · [中文说明](#离线回放)

![Two EOG channels, per-channel standardization, two convolutional layers and a five-direction classifier](docs/model.svg)

## Try the recorded experiment

From the repository root in a fresh Python 3.12 environment, run

```bash
python -m pip install -r requirements-replay.txt
python replay.py
```

Open `outputs/replay.csv`. Each row contains a recording name, zero-based start sample, stimulus cue, predicted direction and five probabilities. The supplied `best_model.h5` accepts `(batch, 2, 450)`. The class order is forward, right, left, up and down.

**Expected replay on the four bundled files** · 62 eligible windows and 35 short runs skipped. The recordings may overlap with checkpoint training data. This replay checks the full path from CSV to predictions and cannot establish generalization.

### How a window is selected

1. Read the first two signal columns and the last column of integer cue IDs from each headerless CSV.
2. Split each file at cue changes. Skip the first 10 samples of each run, take the next 450 and discard runs shorter than 460 samples. Equal adjacent cue IDs within a file form one run.
3. Standardize each channel separately. A flat channel becomes zeros. Preserve the original file boundaries and final run.

```bash
python replay.py --data data/CHY_202112311552.csv --output outputs/one.csv
python -m pip install pytest
python -m pytest -q tests
```

### Live experiment

[Stimulus presentation](Simulation.py) and [recording](05-TrainingDataSaver.py) use Windows-specific dependencies and a configured serial port. [Online prediction](10-OnlinePredict.py) **moves the system pointer**. The replay command does not import or invoke these scripts. The replay requirements cover offline use only.

## 离线回放

无需连接 OpenBCI 设备。按上方命令安装依赖并运行 `python replay.py`，即可用仓库自带的模型处理四份眼电记录。输出文件包含提示方向、预测方向和五类概率。程序逐文件切分动作，跳过不足 460 个采样点的片段，避免混入下一个动作。离线回放不会移动鼠标。

Related work by Huiyu Chen · [SleepZzNet](https://github.com/chenhuiyu/SleepZzNet) · [VitEmoNet](https://github.com/chenhuiyu/VitEmoNet)
