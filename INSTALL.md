# Installation

You need **Python ≥ 3.9** (3.11 or 3.12 recommended) and six packages: numpy, pandas, pyarrow, matplotlib,
scikit-learn, torch, plus JupyterLab. Total download ≈ 300 MB (Windows/macOS) and 30 MB of data. **No GPU needed.**

In mainland China use the Tsinghua mirror: add `-i https://pypi.tuna.tsinghua.edu.cn/simple` to every
`pip install` (shown below). Choose **one** of the two ways:

* **A. Plain Python + venv** (lightweight; recommended if you already have Python)
* **B. Miniconda / Anaconda** (if you already use conda, or Python is a mess on your machine)

First get the files:

```
git clone https://github.com/hqucms/pku-ai-2026-collider.git
cd pku-ai-2026-collider
```

No git? Download the ZIP instead, <https://github.com/hqucms/pku-ai-2026-collider/archive/refs/heads/main.zip>, and unpack it. Then open a terminal *in that
folder* (Windows: in the folder, Shift + right-click → "Open PowerShell window here", or type `powershell` in the
Explorer address bar).

---

## A1. Linux / macOS (venv)

```bash
python3 --version                       # 3.9 or newer
python3 -m venv .venv                   # creates the environment in ./.venv
source .venv/bin/activate               # the prompt now starts with (.venv)
python -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple

# Linux only (optional but recommended): the small CPU-only PyTorch (~200 MB instead of ~2.5 GB with CUDA)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
#   (if download.pytorch.org is too slow from your network, skip this line: the next line then installs the
#    standard torch from the Tsinghua mirror, which works too -- it is just a bigger download)

python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python check_env.py
jupyter lab handson.ipynb
```

**macOS:** if `python3` is missing, install it from <https://www.python.org/downloads/> or with `brew install python`.
On Apple Silicon (M1–M4) the standard torch wheel is native arm64 and fast; make sure you do *not* run an x86 Python
under Rosetta (`python -c "import platform; print(platform.machine())"` must print `arm64`).

## A2. Windows (PowerShell, venv)

Install Python from <https://www.python.org/downloads/windows/> (tick **"Add python.exe to PATH"** and allow the
**long path** option at the end of the installer). Then in PowerShell:

```powershell
py --version                            # the "py" launcher; 3.9 or newer
py -m venv .venv
.\.venv\Scripts\Activate.ps1            # the prompt now starts with (.venv)
python -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python check_env.py
jupyter lab handson.ipynb
```

* If `Activate.ps1` fails with *"running scripts is disabled on this system"*, run once
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (answer `Y`), then activate again.
  Or use the classic command prompt (`cmd`): `.venv\Scripts\activate.bat`.
* If you have several Pythons, pick one explicitly: `py -3.12 -m venv .venv`.
* The PyTorch wheels for Windows on PyPI are CPU-only already: nothing special to do.

## B. Miniconda / Anaconda (all systems)

Install Miniconda (Tsinghua mirror: <https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/>), then open
"Anaconda Prompt" (Windows) or a terminal (Linux/macOS):

```bash
conda create -n jets python=3.12 -y
conda activate jets
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
# Linux: optionally first  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python check_env.py
jupyter lab handson.ipynb
```

(We install the packages with pip inside the conda environment: this is the fastest and most reliable way.
If `conda create` is slow, configure the Tsinghua conda mirror, see the help page of the mirror site.)

## Using VS Code or PyCharm instead of JupyterLab

Fine! Open `handson.ipynb` and select the interpreter of the environment you created (`.venv` or `jets`) as the
kernel. If it does not show up: `python -m ipykernel install --user --name jets --display-name "Python (jets)"`
in the activated environment, then pick "Python (jets)".

---

## Troubleshooting (FAQ)

**`check_env.py` cannot download the data.** Download the two files with a browser from
<https://modelscope.cn/datasets/hquphy/PKU-AI2026-collider-jets/files> or
`https://hqu.web.cern.ch/datasets/PKU-AI2026/jets_sim.parquet` and `.../jets_data.parquet` (or get them from a
classmate / USB stick / the course chat) and put them into the `data/` folder next to the notebook. The checksums are
verified automatically. Behind a proxy, set `HTTPS_PROXY=http://host:port` before starting Python.

**`pip` is very slow or times out.** Make sure you added `-i https://pypi.tuna.tsinghua.edu.cn/simple`. To make the
mirror permanent: `python -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`.
Corporate/university proxy: `python -m pip install --proxy http://host:port ...`.

**`jupyter: command not found` / `'jupyter' is not recognized`.** The environment is not activated (activate it
again, see above), or use `python -m jupyter lab handson.ipynb`.

**The notebook says `ModuleNotFoundError: No module named 'torch'` (or numpy, ...) although I installed it.**
Jupyter is running a different Python ("kernel") than the one you installed into. Start Jupyter *from the activated
environment* (`python -m jupyter lab`), or in JupyterLab choose *Kernel → Change Kernel* and pick the right one
(see the `ipykernel install` line above).

**`ModuleNotFoundError: No module named 'jetutils'`.** Start Jupyter in the folder that contains `jetutils.py`
(or open the notebook from that folder).

**Windows: errors mentioning a path that is too long.** Enable long paths (rerun the Python installer → "Disable path
length limit", or put the folder close to the drive root, e.g. `C:\handson`). Avoid folder names with Chinese
characters or spaces if you see strange path errors.

**Windows: `OSError: [WinError 126]` / `fbgemm.dll` / `c10.dll` when importing torch.** Install the
"Microsoft Visual C++ Redistributable" (x64) from Microsoft's website and restart.

**`import torch` crashes on an old Intel Mac.** Recent torch versions no longer support Intel Macs. Use
`python -m pip install "torch<2.3" "numpy<2" -i https://pypi.tuna.tsinghua.edu.cn/simple`, or use conda
(option B) with Python 3.11.

**Training is slow.** In the notebook, `ju.set_threads(4)` uses 4 CPU threads; if your laptop has more physical cores,
increase it. Close other heavy programs, plug in the power cable, or reduce `epochs` (5 is enough to see everything).

**Python 3.13 / 3.14 trouble installing a package.** Use Python 3.12 (`py -3.12 -m venv .venv` on Windows, or the
conda route with `python=3.12`).
