# OpenBCI eye movement recognition

[![CI](https://github.com/chenhuiyu/OpenBCI-EOG-Movement/actions/workflows/test.yml/badge.svg)](https://github.com/chenhuiyu/OpenBCI-EOG-Movement/actions/workflows/test.yml) [![Last commit](https://img.shields.io/github/last-commit/chenhuiyu/OpenBCI-EOG-Movement)](https://github.com/chenhuiyu/OpenBCI-EOG-Movement/commits) [![Stars](https://img.shields.io/github/stars/chenhuiyu/OpenBCI-EOG-Movement?style=flat)](https://github.com/chenhuiyu/OpenBCI-EOG-Movement/stargazers)

Decode five gaze directions from two electrooculography channels. This repository includes four recorded sessions, an offline benchmark and an experimental Cyton streaming client.

[Granted patent · CN114970608B](https://patentimages.storage.googleapis.com/75/74/13/78f379a096ec06/CN114970608B.pdf) · [中文说明](#中文说明) · [Protocol](#what-the-score-measures) · [Fold results](results/adaptive.json) · [Live client](10-OnlinePredict.py)

![Holding out each recording in turn, adaptive motion features classify 68 of 97 cue runs correctly.](docs/benchmark.svg)

**68 of 97 cue runs correct** using an Extra Trees classifier on motion features. The same classifier with a fixed 240-sample window gets 51 right. Every scored run belongs to a file excluded from fitting. These are exploratory, cue-aligned results across **four recordings**. They do not establish performance on a new person or a continuous stream.

## What changed when the window changed?

Read one row of the [fold report](results/adaptive.json) as a held-out recording. The unit counted in the headline is a **cue run**. A long run still gets one vote.

| Decision | Evidence to inspect |
| --- | --- |
| Does the window matter? | Compare 51/97 with 68/97 using the same classifier. The aggregate gain is 17 correct runs. |
| Is the effect consistent? | Compare recordings individually. A pooled count can hide a weak session. |
| Would this work without cues? | The benchmark already knows where cues occur. Continuous detection also needs a way to find event boundaries. |

## Related patent

**基于眼电信号的人机交互方法及系统**  
*Human–computer interaction using electrooculography*

Zhigang Yin (尹志刚) and Huiyu Chen (陈惠宇) · Institute of Automation, Chinese Academy of Sciences

The invention combines EOG signals from multiple directions to classify gaze and translate it into input-device movement. The offline results above evaluate the repository’s current decoder separately.

| Milestone | Date | Document |
| --- | --- | --- |
| Filed | 2022-05-06 | 202210489333.X |
| Published | 2022-08-30 | [CN114970608A · original application PDF](docs/CN114970608A.pdf) · [Source](https://patentimages.storage.googleapis.com/7f/4e/72/a05e443c7759ec/CN114970608A.pdf) |
| Granted | 2023-06-02 | [CN114970608B · grant PDF](https://patentimages.storage.googleapis.com/75/74/13/78f379a096ec06/CN114970608B.pdf) · [Claims and drawings](https://patents.google.com/patent/CN114970608B/zh) |

### How stable is the result?

Run `python stability.py` to repeat the motion classifier on the same four held-out files. Seeds 7, 42 and 123 scored **66, 68 and 66** correct out of 97 (mean 68.73%). [Fold reports](results/stability.json) measure variation from the classifier seed only.

## Try a held-out file

Use Python 3.12 from the repository root. This path needs no hardware, GPU or TensorFlow. It trains on the other recordings and exports predictions for the named file.

```bash
python -m pip install -r requirements-benchmark.txt
python decode.py data/CHY_202112311552.csv --output outputs/cues.csv
```

Each CSV row lists a cue number, target, prediction and five tree scores in forward, right, left, up and down order. Use a fresh output filename for a new run.

## What the score measures

1. Read the first two signal columns and the last cue column from each headerless file. Treat a run of identical cue IDs as one segment. Skip the first 10 samples. Retain segments with at least 240 samples left.
2. Compare a fixed 240-sample slice with the first 240–450 available samples resampled to 240. Neither path crosses a cue boundary. **Cue boundaries are known at evaluation time.** The adaptive design uses the duration of each run, so timing can influence the result.
3. Compare standardized waveforms with smoothed channel trajectories, slopes, excursions and extrema. Hold out one complete recording at a time. The nested variant chooses a classifier by macro-F1 on the remaining recording folds.
4. Pool the four test confusion matrices. The adaptive window was explored after inspecting the fixed baseline. Independent sessions would be needed for a confirmatory estimate.

| Window and classifier | Accuracy | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Training majority | 20.62% | 20.00% | 6.84% |
| Fixed · waveform logistic regression | 42.27% | 41.98% | 40.43% |
| Fixed · motion Extra Trees | 52.58% | 52.35% | 52.28% |
| Adaptive · waveform logistic regression | 45.36% | 45.30% | 45.02% |
| Adaptive · motion Extra Trees | **70.10%** | **69.96%** | **70.04%** |

The inner folds also selected the motion model in each adaptive run. See [fixed](results/benchmark.json) and [adaptive](results/adaptive.json) for all candidates and per-file counts.

```bash
python benchmark.py
python benchmark.py --adaptive --output results/adaptive.json
python plot_results.py
python -m pip install pytest
python -m pytest -q tests
```

## Replay the original CNN

![The legacy CNN uses two channels of 450 samples and two convolution layers.](docs/model.svg)

```bash
python -m pip install -r requirements-replay.txt
python replay.py
```

The bundled checkpoint accepts only 450 samples after the 10-sample offset. It covers **62 runs**, skipping 35 short runs. Its training data may overlap these recordings, so replay only checks that predictions can be produced. The [training script](07-buildModel.py) now requires separate validation and test files and writes a new checkpoint outside the bundled model.

### Evaluate a newly trained CNN

Run from the repository root after installing the replay requirements. This example uses the historical recordings. For new recordings made with the stateful recorder, use `--root recordings`, paths under that directory and `--filter stateful`.

```bash
python 07-buildModel.py --validation data/CHY_202112311554.csv --test data/CHY_202112311558.csv --filter legacy --output outputs/cnn
python 09-ConfuseMatrix.py outputs/cnn/best.keras data/CHY_202112311558.csv
```

Keep `best.json` beside `best.keras`. The plotter verifies the saved checkpoint and held-out file hashes, then writes all five classes to `outputs/confusion.png`. The historical checkpoint lacks split provenance and is for replay only.

## Experimental live client

The [recorder](05-TrainingDataSaver.py) and [visual cues](Simulation.py) require Windows, pygame and a configured board. New captures go into `recordings/` to keep the benchmark fixed. The recorder now retains IIR state between samples. Recalibrate on fresh data when changing filters.

```bash
python -m pip install pyserial
python 10-OnlinePredict.py --port COM12
```

The client prints one prediction every 50 samples after an initial 450 samples. It reads the filter from the training manifest and rejects a conflicting override. The bundled `best_model.h5` uses legacy preprocessing. For other external models without metadata, specify `--filter` explicitly. Pointer control requires PyAutoGUI and an explicit `--move-pointer` flag. Only the buffer and offline paths have been tested here. The live client uses the legacy CNN, independently of the cue-level benchmark.

## 中文说明

**相关发明专利** · 尹志刚、陈惠宇《基于眼电信号的人机交互方法及系统》，授权公告所列专利权人为中国科学院自动化研究所。[申请公布原文](docs/CN114970608A.pdf) · [授权公告原文](https://patentimages.storage.googleapis.com/75/74/13/78f379a096ec06/CN114970608B.pdf)

四份眼电记录共提取 97 个动作段，每次留出整份文件做测试。固定窗口下，运动特征和 Extra Trees 分类器正确识别 51 段。根据动作长度自适应取窗后，正确识别 68 段，准确率为 **70.10%**。离线实验已知动作边界，不能把成绩外推到陌生用户或连续实时控制。

运行上方的 `decode.py` 即可体验跨文件预测。旧 CNN 的 `replay.py` 能处理 62 个长片段。两种离线流程都不连接设备，也不会移动鼠标。

Related EEG projects · [SleepZzNet](https://github.com/chenhuiyu/SleepZzNet) · [VitEmoNet](https://github.com/chenhuiyu/VitEmoNet)

---

[Project map · 项目地图](https://github.com/chenhuiyu/chenhuiyu.github.io#项目地图--project-map) · [Sleep staging](https://github.com/chenhuiyu/SleepZzNet) · [EEG emotion recognition](https://github.com/chenhuiyu/VitEmoNet)
