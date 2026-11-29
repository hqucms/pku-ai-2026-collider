# 🕵️ The Case of the Too-Good Tagger

Hands-on session of the guest lecture **"AI在对撞机实验中应用 / AI at collider experiments"**
(PKU AI course, 2026-11-30, final 50 minutes).

At the LHC, quarks and gluons show up as **jets**: sprays of tens of particles. You will build taggers that tell
ordinary quark/gluon (QCD) jets from the jets of **W bosons** and **top quarks**, from a single physics cut to a
particle-level neural network that you write yourself. Then you will run your tagger on "real data"... and something
will go wrong. Your job: find out what, using interpretability tools, and unlock the secret reward. 🥚

No particle physics background needed; Python, basic ML and PyTorch are enough. Everything runs on a laptop CPU.

## Before the lecture (10 minutes, please!)

0. Get the files: `git clone https://github.com/hqucms/pku-ai-2026-collider.git`
   (or [download the ZIP](https://github.com/hqucms/pku-ai-2026-collider/archive/refs/heads/main.zip)).
1. Install Python + the packages: **[INSTALL.md](INSTALL.md)** (Windows, macOS, Linux; Tsinghua mirror).
2. Check your setup and download the data (~30 MB):
   ```
   python check_env.py
   ```
   You should see `All good!` at the end.
3. Start Jupyter and open the notebook:
   ```
   jupyter lab handson.ipynb
   ```

## Schedule (50')

| part | | time |
|---|---|---|
| 0 | Meet the jets: event displays, jet mass, substructure | 5' |
| 1 | Physicist baseline: a mass cut and a BDT | 7' |
| 2 | Particle-level network (Deep Sets): write it, train it (≤ 2 min on a CPU) | 12' |
| 3 | The moment of truth: real data | 3' |
| 4 | Detective work: interpretability toolbox | 13' |
| 5 | Unlock the case | 3' |
| | Wrap-up by the lecturer | 7' |
| ★ | Stretch goals: IRC safety, a mini Particle Transformer, fixing the tagger | optional |

## Files

| file | |
|---|---|
| `handson.ipynb` | the notebook |
| `jetutils.py` | helpers: data loading, features, event displays, metrics, interpretability toolbox, `unlock()` |
| `check_env.py` | environment check + data download |
| `requirements.txt`, `INSTALL.md` | installation |
| `data/` | the data files (created by `check_env.py`; not in git) |

## Data

Two small Parquet files (one row per jet, particles stored as lists), downloaded automatically from
[ModelScope](https://modelscope.cn/datasets/hquphy/PKU-AI2026-collider-jets) (mirror:
`https://hqu.web.cern.ch/datasets/PKU-AI2026/`):

| file | content |
|---|---|
| `jets_sim.parquet` | 60 000 labelled simulated jets (*simulation v1*): for training |
| `jets_data.parquet` | 30 000 jets from "real collisions" (labelled control samples) |

No internet in the classroom? Get the two files from a classmate / USB stick / the course chat and put them into
the folder `data/` next to the notebook; `jetutils` verifies their SHA-256 checksums.

The jets were produced with a toy event generator (parton shower, hadronisation and a simplified detector) whose
output follows the format of the public [JetClass](https://zenodo.org/records/6619768) dataset.

## Further reading

* JetClass and the Particle Transformer: H. Qu, C. Li, S. Qian, *Particle Transformer for Jet Tagging*,
  [arXiv:2202.03772](https://arxiv.org/abs/2202.03772)
* Deep Sets / Energy Flow Networks: P. Komiske, E. Metodiev, J. Thaler, [arXiv:1810.05165](https://arxiv.org/abs/1810.05165)
* Jet tagging review: R. Kogler et al., *Jet substructure at the LHC*, [arXiv:1803.06991](https://arxiv.org/abs/1803.06991)
