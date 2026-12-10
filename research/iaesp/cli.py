"""Command line:  iaesp data us | run | experiments | e7 ... e11 | figures | manifest | serve  (see --help)"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import DATA_DIR, OUT_DIR, Config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="iaesp", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data", help=f"download a public dataset and write {DATA_DIR}/<name>_firms.csv")
    d.add_argument("name", help="dataset name, e.g. us")
    d.add_argument("--dir", default=DATA_DIR)
    d.add_argument("--refresh", action="store_true", help="download again")

    r = sub.add_parser("run", help=f"run the full experiment and write {OUT_DIR}/")
    r.add_argument("--dataset", default="us", help="public dataset whose settings to use (default: us)")
    r.add_argument("--data", default=None, help=f"firm-year CSV; default {DATA_DIR}/<dataset>_firms.csv")
    r.add_argument("--custom", action="store_true", help="--data is your own CSV: ignore dataset settings")
    r.add_argument("--train-end", type=int, default=None, help="last observation year of the training split")
    r.add_argument("--valid-end", type=int, default=None, help="last observation year of the validation split")
    r.add_argument("--out", default=OUT_DIR)
    r.add_argument("--quick", action="store_true", help="150 bootstrap draws instead of 500")
    r.add_argument("--no-ablation", action="store_true")
    r.add_argument("--no-selection", action="store_true", help="skip the W x rho grid, keep config defaults")
    r.add_argument("--seed", type=int, default=42)

    x = sub.add_parser("experiments", help="follow-up experiments on a finished run (writes <out>/experiments)")
    x.add_argument("--out", default=OUT_DIR, help="directory written by `iaesp run`")

    e7 = sub.add_parser("e7", help="miner correctness + scalability on a finished run (writes <out>/experiments)")
    e7.add_argument("--out", default=OUT_DIR, help="directory written by `iaesp run`")
    e7.add_argument("--parts", default="abcde", help="which of E7a-f to run: abcde (default), f, ...")
    e7.add_argument("--spmf", default=None, help="path to spmf.jar, needed by E7f")
    e7.add_argument("--java", default="java", help="Java 25+ executable for E7f")

    e8 = sub.add_parser("e8", help="stricter protocol + new-firm check on a finished run (writes <out>/experiments)")
    e8.add_argument("--out", default=OUT_DIR, help="directory written by `iaesp run`")
    e8.add_argument("--fresh", action="store_true", help="redo the W x rho x top_k selection")
    e8.add_argument("--parts", default="ac", help="a = protocol variants + new firms, c = GBDT seeds (default: ac)")

    e9 = sub.add_parser("e9", help="2x2 design: symbolization x mining level (writes <out>/experiments)")
    e9.add_argument("--out", default=OUT_DIR, help="directory written by `iaesp run`")

    e10 = sub.add_parser("e10", help="permutation test, stability selection, hierarchical ESP-LR")
    e10.add_argument("--out", default=OUT_DIR, help="directory written by `iaesp run`")
    e10.add_argument("--parts", default="psh", help="p = permutation, s = stability, h = hierarchical")
    fg = sub.add_parser("figures", help="redraw the report figures from saved results")
    fg.add_argument("--out", default=OUT_DIR, help="directory written by `iaesp run`")
    e11 = sub.add_parser("e11", help="point differences, ablation intervals, 100 random partitions, wider grid")
    e11.add_argument("--out", default=OUT_DIR, help="directory written by `iaesp run`")
    e11.add_argument(
        "--parts", default="dagr", help="d = point differences, a = ablation CIs, g = wider grid, r = 100 partitions"
    )

    mf = sub.add_parser("manifest", help="write <out>/manifest.json (versions, config, file hashes)")
    mf.add_argument("--out", default=OUT_DIR, help="directory written by `iaesp run`")

    s = sub.add_parser("serve", help="start the web app (FastAPI + SPA)")
    s.add_argument("--out", default=OUT_DIR, help="directory written by `iaesp run`")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "data":
        from .datasets import prepare

        prepare(a.name, a.dir, refresh=a.refresh)
    elif a.cmd == "experiments":
        from .experiments import run as run_experiments

        run_experiments(a.out)
    elif a.cmd == "e7":
        from .scalability import run as run_e7

        run_e7(a.out, a.parts, a.spmf, a.java)
    elif a.cmd == "e8":
        from .protocol import run as run_e8

        run_e8(a.out, a.fresh, a.parts)
    elif a.cmd == "e9":
        from .factorial import run as run_e9

        run_e9(a.out)
    elif a.cmd == "e10":
        from .extended import run as run_e10

        run_e10(a.out, a.parts)
    elif a.cmd == "e11":
        from .followup import run as run_e11

        run_e11(a.out, a.parts)
    elif a.cmd == "figures":
        from .redraw import run as run_figures

        run_figures(a.out)
    elif a.cmd == "manifest":
        from .manifest import write

        print(write(a.out))
    elif a.cmd == "run":
        from . import datasets
        from .pipeline import run

        cfg = Config(out_dir=a.out, seed=a.seed)
        if a.data:
            cfg.data_path = a.data
        else:
            path = Path(DATA_DIR) / f"{a.dataset}_firms.csv"
            cfg.data_path = str(path if path.exists() else datasets.prepare(a.dataset, DATA_DIR))
        if not a.custom:
            cfg.dataset = a.dataset
            for k, v in datasets.config_overrides(a.dataset).items():
                setattr(cfg, k, v)
        if a.train_end is not None:
            cfg.train_end = a.train_end
        if a.valid_end is not None:
            cfg.valid_end = a.valid_end
        if a.quick:
            cfg.n_boot = 150
        run(cfg, ablation=not a.no_ablation, selection=not a.no_selection)
    else:
        import os

        import uvicorn

        os.environ["IAESP_OUT"] = a.out
        uvicorn.run("riskradar.api:create_app", factory=True, host=a.host, port=a.port, reload=a.reload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
