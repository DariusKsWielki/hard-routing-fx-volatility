"""Measured inference time of the experts, the static stack, expert averaging and the routed hybrid.

For every window length L and batch size, each model (randomly initialised, eval mode, no gradients)
is run ``--warmup`` times and then timed ``--reps`` times; the median is reported. On a GPU every
timed call is wrapped in torch.cuda.synchronize(). Models:

  Mamba, Transformer   one expert (Net)
  StaticHybrid         Mamba layer over the whole sequence followed by the Transformer block
  AvgMT                two separately trained experts, both executed, forecasts averaged
  Hybrid_p<share>      the routed hybrid with hard routing: the router runs for every input and its
                       decision is forced so that a share p of the inputs goes to the Transformer.
                       Batch 1: the expected time p * t(Transformer path) + (1 - p) * t(Mamba path),
                       both paths timed separately (router included). Batch B: one call in which
                       round(p * B) inputs of the batch take the Transformer path.

Default shares: 0.21 and 0.99, the Transformer usage of the hybrid for y_abs and y_rv24 on GBP/USD
(results/7_mse_full_oos_and_usage.csv); pass --shares to change them.

    python benchmark_latency.py                      # CPU and, if available, GPU
    python benchmark_latency.py --devices cpu --reps 100
Writes results/latency.csv (one row per device, model, L and batch size).
"""
import argparse
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mtr import config as C
from mtr.models import Net, StaticHybrid


class ForcedHybrid(Net):
    """Routed hybrid whose router is evaluated as usual but whose decision is replaced by ``force``
    (a boolean mask: True = Transformer). Only the selected expert runs for each input."""

    force = None

    def router_prob(self, h):
        p = super().router_prob(h)                    # the router's cost is incurred
        return self.force.to(p.dtype) + 0 * p


def device_name(dev):
    if dev == "cuda":
        return torch.cuda.get_device_name(0)
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def timeit(fn, dev, warmup, reps):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if dev == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=[48, 96, 192, 336, 720])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 256])
    ap.add_argument("--shares", type=float, nargs="+", default=[0.21, 0.99])
    ap.add_argument("--devices", nargs="+", default=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--features", type=int, default=23, help="input channels (23 in the experiments)")
    ap.add_argument("--out", default=str(C.OUT / "latency.csv"))
    a = ap.parse_args()

    env = dict(torch=torch.__version__, cuda=torch.version.cuda or "", python=platform.python_version(),
               numpy=np.__version__, os=f"{platform.system()} {platform.release()}", threads=torch.get_num_threads())
    rows = []
    for dev in a.devices:
        hw = device_name(dev)
        print(f"\n=== {dev}: {hw} | torch {env['torch']} | threads {env['threads']} ===", flush=True)
        for L in a.lengths:
            C.SEQ_LEN = L                                      # positional embedding size
            torch.manual_seed(0)
            nets = {"Mamba": Net(a.features, "Mamba"), "Transformer": Net(a.features, "Transformer"),
                    "StaticHybrid": StaticHybrid(a.features), "Hybrid": ForcedHybrid(a.features, "Hybrid")}
            for n in nets.values():
                n.to(dev).eval()
            for B in a.batches:
                x = torch.randn(B, L, a.features, device=dev)
                fns = {"Mamba": lambda: nets["Mamba"].forward_hard(x),
                       "Transformer": lambda: nets["Transformer"].forward_hard(x),
                       "StaticHybrid": lambda: nets["StaticHybrid"].forward_hard(x),
                       "AvgMT": lambda: 0.5 * (nets["Mamba"].forward_hard(x)[0] + nets["Transformer"].forward_hard(x)[0])}
                res = {}
                for name, fn in fns.items():
                    try:
                        res[name] = timeit(fn, dev, a.warmup, a.reps)
                    except torch.cuda.OutOfMemoryError:
                        res[name] = np.nan
                        torch.cuda.empty_cache()
                hyb = nets["Hybrid"]
                for p in a.shares:
                    try:
                        if B == 1:
                            hyb.force = torch.zeros(1, dtype=torch.bool, device=dev)
                            tm = timeit(lambda: hyb.forward_hard(x), dev, a.warmup, a.reps)
                            hyb.force = torch.ones(1, dtype=torch.bool, device=dev)
                            tt = timeit(lambda: hyb.forward_hard(x), dev, a.warmup, a.reps)
                            res[f"Hybrid_p{p:.2f}"] = p * tt + (1 - p) * tm
                        else:
                            k = int(round(p * B))
                            hyb.force = (torch.arange(B, device=dev) < k)
                            res[f"Hybrid_p{p:.2f}"] = timeit(lambda: hyb.forward_hard(x), dev, a.warmup, a.reps)
                    except torch.cuda.OutOfMemoryError:
                        res[f"Hybrid_p{p:.2f}"] = np.nan
                        torch.cuda.empty_cache()
                for name, t in res.items():
                    rows.append(dict(device=dev, hardware=hw, model=name, L=L, batch=B,
                                     median_ms_per_call=1e3 * t, ms_per_input=1e3 * t / B,
                                     throughput_inputs_per_s=B / t if t == t else np.nan,
                                     reps=a.reps, warmup=a.warmup, **env))
                line = " | ".join(f"{k} {1e3 * v:8.3f}" for k, v in res.items())
                print(f"L={L:<4} B={B:<4} ms/call: {line}", flush=True)
                pd.DataFrame(rows).to_csv(a.out, index=False)         # save as we go
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    piv = df.pivot_table(index=["device", "batch", "L"], columns="model", values="ms_per_input")
    pd.set_option("display.width", 220)
    print("\n=== Median time per input [ms] ===")
    print(piv.round(4).to_string())
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
