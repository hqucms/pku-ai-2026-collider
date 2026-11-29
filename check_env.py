#!/usr/bin/env python
"""Check that your laptop is ready for the hands-on.   Run:  python check_env.py

It checks the Python version and the packages, runs a tiny PyTorch training step (and estimates how long the
training in the notebook will take), downloads the two data files (~30 MB) and verifies their checksums.
Use  python check_env.py --no-download  to skip the download.
"""
import importlib
import os
import platform
import sys
import time

try:  # make the ✅/❌ printable on Windows consoles
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass
_utf = (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "").startswith("utf8")
OK, BAD, WARN = ("✅", "❌", "⚠️ ") if _utf else ("[ OK ]", "[FAIL]", "[WARN]")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)  # data/ is created next to this script

results = []


def report(ok, what, detail=""):
    results.append((ok, what))
    mark = OK if ok is True else (WARN if ok is None else BAD)
    print(f"{mark} {what}" + (f"  ({detail})" if detail else ""), flush=True)


def main():
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"executable: {sys.executable}\n")
    report(sys.version_info >= (3, 9), "Python >= 3.9", sys.version.split()[0])

    mods = {"numpy": "1.22", "pandas": "1.4", "pyarrow": "10", "matplotlib": "3.5", "sklearn": "1.1", "torch": "2.0"}
    have = {}
    for name, minv in mods.items():
        try:
            m = importlib.import_module(name)
            v = getattr(m, "__version__", "?")
            vt = tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in v.split("+")[0].split(".")[:2])
            mt = tuple(int(p) for p in (minv.split(".") + ["0"])[:2])
            have[name] = m
            report(vt >= mt, f"{name} {v}", f"need >= {minv}" if vt < mt else "")
        except Exception as e:  # noqa: BLE001
            report(False, f"import {name}", f"{type(e).__name__}: {e}  -> pip install -r requirements.txt")

    try:
        import jupyterlab  # noqa: F401
        report(True, f"jupyterlab {jupyterlab.__version__}")
    except Exception:  # noqa: BLE001
        try:
            import notebook  # noqa: F401
            report(True, f"notebook {notebook.__version__} (jupyterlab not found, the classic notebook is fine)")
        except Exception:  # noqa: BLE001
            report(False, "jupyterlab / notebook", "pip install jupyterlab")

    if "matplotlib" in have:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots()
            ax.plot([0, 1], [0, 1])
            plt.close(fig)
            report(True, "matplotlib can draw")
        except Exception as e:  # noqa: BLE001
            report(False, "matplotlib can draw", str(e))

    if "torch" in have:
        torch = have["torch"]
        try:
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            nn = torch.nn
            model = nn.Sequential(nn.Linear(13, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64),
                                  nn.ReLU())
            head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
            opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
            x, y = torch.randn(256, 64, 13), torch.randint(0, 3, (256,))
            m = torch.rand(256, 64) > 0.4

            def step():
                logits = head((model(x) * m.unsqueeze(-1)).sum(1) / 32)
                loss = nn.functional.cross_entropy(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                return loss.item()

            for _ in range(3):
                step()
            t0 = time.time()
            n = 20
            for _ in range(n):
                loss = step()
            dt = (time.time() - t0) / n
            ok = bool(loss == loss)  # not NaN
            est = dt * 165 * 10 * 1.15
            report(ok, f"PyTorch forward/backward works ({torch.get_num_threads()} threads)",
                   f"{1000 * dt:.0f} ms per batch")
            if est < 150:
                report(True, f"estimated Deep Sets training time in the notebook: ~{est:.0f} s")
            else:
                report(None, f"estimated Deep Sets training time in the notebook: ~{est:.0f} s",
                       "slow laptop: in the notebook use epochs=5, or close other programs")
        except Exception as e:  # noqa: BLE001
            report(False, "PyTorch forward/backward", f"{type(e).__name__}: {e}")

    if "--no-download" in sys.argv:
        print("(skipping the data download)")
    else:
        try:
            import jetutils as ju
            for name in ju.FILES:
                t0 = time.time()
                path = ju.download(name)
                size = os.path.getsize(path) / 1e6
                report(True, f"data file {path} ({size:.1f} MB, checksum OK)", f"{time.time() - t0:.1f} s")
            t0 = time.time()
            jets = ju.load_jets("jets_data.parquet")
            X, M = ju.particle_inputs(jets)
            report(X.shape[1:] == (64, 13), f"load + preprocess {len(jets)} jets", f"{time.time() - t0:.1f} s")
        except Exception as e:  # noqa: BLE001
            report(False, "data download / loading", f"{type(e).__name__}: {e}")

    n_bad = sum(1 for ok, _ in results if ok is False)
    print()
    if n_bad == 0:
        print(f"{OK} All good! Start Jupyter with:   jupyter lab handson.ipynb")
    else:
        print(f"{BAD} {n_bad} problem(s) found: see INSTALL.md (troubleshooting) or ask a TA.")
    return n_bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
