import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from kitanin.run_gm import initialize
from ligankina.gradient_norm import hybrid_match_loss
from ligankina.mixed_matching import (
    mixed_gradient_loss,
    original_mixed_gradient_loss,
    zero_class_loss,
)
from utils.condensation import condense
from utils.datasets import load_data
from utils.matching import match_loss
from utils.models import get_model
from utils.results import save_csv
from utils.train import evaluate_model, synchronize, train_model


ROOT = Path(__file__).resolve().parent
DATASETS = ("FashionMNIST", "CIFAR10")
METHODS = ("original", "norm", "mixed_only", "mixed", "combined1", "combined2")
IPC_LOOPS = {1: (1, 1), 10: (10, 50), 50: (50, 10)}
NORM_MODES = ("absolute", "relative", "logarithmic")
NORM_LEVELS = ("layer", "channel")


CALIBRATION = ROOT / "results" / "calibration"
DEFAULT_SCREENING = ROOT / "results" / "screening"
SETTINGS = {
    "dataset": "FashionMNIST",
    "ipc": 10,
    "k": 20,
    "steps": 2,
    "inner_epochs": 5,
    "batch_real": 64,
    "batch_train": 256,
    "lr_img": 0.1,
    "lr_net": 0.01,
    "seed": 42,
    "eval_seeds": [100],
    "epochs": 100,
    "split_seed": 42,
    "eps": 1e-6,
    "checkpoint": False,
}
METRICS = ["accuracy", "macro_f1", "synth_seconds", "train_seconds", "eval_seconds"]
ENVIRONMENT = ["device", "gpu", "torch", "cuda"]
DEFAULT_TUNING = ROOT / "results" / "tuning"
DEFAULT_EXTENDED = ROOT / "results" / "extended_tuning"
DEFAULT_COMBINED = ROOT / "results" / "combined"


def run_experiment(
    dataset="FashionMNIST",
    method="original",
    ipc=1,
    k=2,
    seed=42,
    eval_seeds=(100,),
    epochs=5,
    device="cpu",
    batch_real=16,
    batch_train=256,
    steps=None,
    inner_epochs=None,
    lr_img=0.1,
    lr_net=0.01,
    alpha=0.1,
    beta=1.0,
    mode="logarithmic",
    level="channel",
    eps=1e-6,
    split_seed=42,
    data_dir=None,
    results_dir=None,
    checkpoint=False,
):
    default_steps, default_inner_epochs = IPC_LOOPS[ipc]
    if steps is None:
        steps = default_steps
    if inner_epochs is None:
        inner_epochs = default_inner_epochs
    eval_seeds = list(eval_seeds)

    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"Выбрано устройство {device}, но CUDA недоступна")
    gpu = None
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        gpu = torch.cuda.get_device_name(device)
    torch.set_num_threads(4)
    data_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    results_dir = Path(results_dir) if results_dir is not None else ROOT / "results"

    def norm_match(g_syn, g_real):
        return hybrid_match_loss(
            g_syn,
            g_real,
            alpha=alpha,
            mode=mode,
            level=level,
            eps=eps
        )
    callbacks = {
        "original": (match_loss, None),
        "norm": (norm_match, None),
        "mixed_only": (zero_class_loss, original_mixed_gradient_loss),
        "mixed": (match_loss, mixed_gradient_loss),
        "combined1": (norm_match, original_mixed_gradient_loss),
        "combined2": (norm_match, mixed_gradient_loss),
    }
    match_fn, mixed_fn = callbacks[method]
    mixed_weight = beta if mixed_fn is not None else 0
    engine = {
        "ipc": ipc,
        "k": k,
        "steps": steps,
        "inner_epochs": inner_epochs,
        "batch_real": batch_real,
        "batch_train": batch_train,
        "device": str(device),
        "lr_img": lr_img,
        "lr_net": lr_net,
        "mixed_weight": mixed_weight,
    }

    images, labels, train_indices, val_indices, info = load_data(
        data_dir,
        dataset,
        split_seed=split_seed
    )
    train = TensorDataset(images[train_indices], labels[train_indices])
    val_images, val_labels = images[val_indices], labels[val_indices]
    del images, labels
    initial_images = initialize(train, info, ipc, seed).detach().cpu()
    initial_labels = torch.arange(info["num_classes"]).repeat_interleave(ipc)

    def use_initial_images(train, info, ipc, seed):
        return initial_images

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{dataset}_{method}_ipc{ipc}_k{k}_{stamp}_s{seed}"
    path = results_dir / run_id
    path.mkdir(parents=True)

    record = {
        **engine,
        "run_id": run_id,
        "method": method,
        "dataset": dataset,
        "protocol": "research",
        "info": info,
        "seed_data": seed,
        "seed_eval": eval_seeds,
        "eval_epochs": epochs,
        "split": "val",
        "split_seed": split_seed,
        "train_size": len(train),
        "val_size": len(val_indices),
        "data_dir": str(data_dir.resolve()),
        "normalization": "train statistics",
        "initialization": "standard normal, independent CPU generator seeded with seed_data",
        "model": "ConvNet",
        "eval_model": "ConvNet",
        "augmentation": False,
        "momentum_img": 0.5,
        "lr_eval": 0.01,
        "momentum_eval": 0.9,
        "weight_decay": 0.0005,
        "eval_batch_size": 256,
        "eval_lr_drop_epoch_index": epochs // 2,
        "eval_lr_drop_factor": 0.1,
        "alpha": alpha,
        "beta": beta,
        "mode": mode,
        "level": level,
        "eps": eps,
        "class_match": "hybrid_match_loss" if match_fn is norm_match else match_fn.__name__,
        "mixed_callback": mixed_fn.__name__ if mixed_fn is not None else None,
        "mixed_active": mixed_weight != 0,
        "norm_active": match_fn is norm_match and alpha != 0,
        "diversity_weight": 0,
        "checkpoint": checkpoint,
        "checkpoint_path": "checkpoint.pt" if checkpoint else None,
        "synth_seconds_include_checkpoint_writes": checkpoint,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "torch_threads": torch.get_num_threads(),
    }
    config_text = json.dumps(record, indent=2, ensure_ascii=False)
    (path / "config.json").write_text(config_text + "\n", encoding="utf-8")
    np.savez(path / "split.npz", train=train_indices, val=val_indices)
    torch.save(
        {"images": initial_images, "labels": initial_labels},
        path / "initial.pt"
    )
    print(f"Папка эксперимента: {path.resolve()}\n{config_text}", flush=True)

    engine["model_fn"] = get_model
    if checkpoint:
        engine["checkpoint_path"] = path / "checkpoint.pt"
    synchronize(device)
    start = perf_counter()
    images, labels, history = condense(
        train,
        info,
        engine,
        seed=seed,
        init_fn=use_initial_images,
        match_fn=match_fn,
        mixed_fn=mixed_fn,
    )
    synchronize(device)
    synth_seconds = perf_counter() - start

    torch.save(
        {"images": images.detach().cpu(), "labels": labels.detach().cpu()},
        path / "synthetic.pt"
    )
    save_csv(path / "history.csv", history)

    metrics, curves, confusions = [], [], []
    for eval_seed in eval_seeds:
        model, model_history, train_seconds = train_model(
            images,
            labels,
            eval_seed,
            epochs,
            device
        )
        synchronize(device)
        start = perf_counter()
        scores = evaluate_model(model, val_images, val_labels, device)
        synchronize(device)
        eval_seconds = perf_counter() - start
        metrics.append({
            "run_id": run_id,
            "method": method,
            "dataset": dataset,
            "protocol": "research",
            "ipc": ipc,
            "k": k,
            "seed_data": seed,
            "seed_eval": eval_seed,
            "model": "ConvNet",
            "split": record["split"],
            "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"],
            "prep_seconds": 0,
            "synth_seconds": synth_seconds,
            "train_seconds": train_seconds,
            "eval_seconds": eval_seconds,
            "device": str(device),
        })
        for row in model_history:
            curve = {"seed_eval": eval_seed}
            curve.update(row)
            curves.append(curve)
        confusions.append(scores["confusion"])
        print(
            f"Оценка с seed {eval_seed}: точность={scores['accuracy']:.6f}",
            flush=True
        )

    save_csv(path / "metrics.csv", metrics)
    save_csv(path / "eval_history.csv", curves)
    np.save(path / "confusion.npy", np.stack(confusions))
    print(f"Результаты сохранены: {path.resolve()}", flush=True)
    return path


def read_table(path):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=False)


def save_table(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_config(path, config):
    path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )


def reference_path(folder, row):
    path = folder / row["run_dir"]
    if not path.is_dir():
        path = folder / "runs" / row["variant"] / Path(row["run_dir"]).name
    return path


def read_reference(folder, series, variant):
    summary = read_table(folder / (series + "_summary.csv"))
    row = summary.set_index("variant", drop=False).loc[variant]
    if row["status"] != "completed":
        raise ValueError(f"{variant}: эксперимент не завершён")
    path = reference_path(folder, row)
    config = read_config(path / "config.json")
    scores = read_table(path / "metrics.csv").iloc[0]
    result = {key: scores[key] for key in METRICS}
    for key in ENVIRONMENT:
        result[key] = config[key]
    result["run_dir"] = str(path.relative_to(folder))
    return result


def run_series(args, series, plan, references=None):
    references = references or {}
    folder = args.results_dir
    summary_path = folder / (series + "_summary.csv")
    config_path = folder / (series + "_config.json")
    settings = SETTINGS.copy()
    settings["device"] = args.device
    settings["data_dir"] = str(args.data_dir)
    if summary_path.exists():
        rows = read_table(summary_path).to_dict("records")
        if pd.DataFrame(rows)[list(plan[0])].to_dict("records") != plan:
            raise ValueError("Сохранённый план отличается. Выберите другую папку результатов.")
    else:
        rows = []
        for item in plan:
            row = item.copy()
            for key in METRICS + ENVIRONMENT:
                row[key] = ""
            row["run_dir"] = ""
            row["status"] = "pending"
            row["error"] = ""
            if item["variant"] in references:
                row.update(references[item["variant"]], status="completed")
            rows.append(row)
    print(pd.DataFrame(rows)[[
        "variant",
        "alpha",
        "beta",
        "status"
    ]].to_string(index=False))
    if args.dry_run:
        return
    pending = []
    for row in rows:
        if row["status"] != "completed":
            pending.append(row)
    if not pending:
        print("Все эксперименты завершены.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        save_config(config_path, {"settings": settings, "protocol": {
            "synthesis_model": "ConvNet",
            "evaluation_model": "ConvNet",
            "initialization": "Gaussian",
            "evaluation_split": "val"
        }})
    else:
        previous = read_config(config_path)["settings"]
        if any(previous[key] != SETTINGS[key] for key in SETTINGS):
            raise ValueError("Сохранённые параметры синтеза отличаются.")
    save_table(folder / (series + "_plan.csv"), plan)
    for row in pending[:args.limit]:
        row.update(status="running", error="")
        save_table(summary_path, rows)
        print("Запуск:", row["variant"], flush=True)
        params = {key: row[key] for key in ("method", "alpha", "beta", "mode", "level")}
        run_settings = settings.copy()
        run_settings["lr_img"] = row.get("lr_img", settings["lr_img"])
        try:
            path = run_experiment(
                **run_settings,
                **params,
                results_dir=folder / "runs" / row["variant"]
            )
            scores = read_table(path / "metrics.csv").iloc[0]
            config = read_config(path / "config.json")
            if not all(torch.isfinite(torch.tensor(float(scores[key]))) for key in METRICS):
                raise ValueError("Метрики содержат NaN или бесконечность")
            for key in METRICS:
                row[key] = scores[key]
            for key in ENVIRONMENT:
                row[key] = config[key]
            row.update(
                run_dir=str(path.relative_to(folder)),
                status="completed",
                error=""
            )
        except KeyboardInterrupt:
            row.update(status="interrupted", error="KeyboardInterrupt")
            save_table(summary_path, rows)
            raise
        except Exception as error:
            row.update(status="failed", error=str(error))
            print(error)
        save_table(summary_path, rows)


def screening_plan():
    weights = read_table(CALIBRATION / "weights.csv")
    weights = weights[weights["r"] == 0.5]
    plan = [{
        "variant": "original",
        "method": "original",
        "mode": "logarithmic",
        "level": "channel",
        "r": 0.0,
        "alpha": 0.0,
        "beta": 0.0
    }]
    for mode in ["absolute", "relative", "logarithmic"]:
        for level in ["layer", "channel"]:
            row = weights[(weights["mode"] == mode) & (weights["level"] == level)].iloc[0]
            plan.append({
                "variant": f"norm_{mode}_{level}",
                "method": "norm",
                "mode": mode,
                "level": level,
                "r": 0.5,
                "alpha": float(row["alpha"]),
                "beta": 0.0
            })
    beta = float(weights[weights["objective"] == "mixed"].iloc[0]["beta"])
    plan.append({
        "variant": "mixed",
        "method": "mixed",
        "mode": "logarithmic",
        "level": "channel",
        "r": 0.5,
        "alpha": 0.0,
        "beta": beta
    })
    return plan


def tuning_plan():
    weights = pd.read_csv(CALIBRATION / "weights.csv", float_precision="round_trip")
    plan = [{
        "variant": "original",
        "method": "original",
        "mode": "logarithmic",
        "level": "channel",
        "r": 0.0,
        "alpha": 0.0,
        "beta": 0.0,
        "source": "screening",
        "screening_variant": "original"
    }]
    for name, method, mode in [
        ("norm_absolute_channel", "norm", "absolute"),
        ("norm_logarithmic_channel", "norm", "logarithmic"),
        ("mixed", "mixed", "logarithmic"),
    ]:
        for r in (0.1, 0.5, 1.0, 2.0):
            rows = weights[(weights["objective"] == method) & (weights["r"] == r)]
            if method == "norm":
                rows = rows[(rows["mode"] == mode) & (rows["level"] == "channel")]
            coefficient = "alpha" if method == "norm" else "beta"
            weight = float(rows.iloc[0][coefficient])
            reused = r == 0.5
            plan.append({
                "variant": f"{name}_r{r:g}",
                "method": method,
                "mode": mode,
                "level": "channel",
                "r": r,
                "alpha": weight if method == "norm" else 0.0,
                "beta": weight if method == "mixed" else 0.0,
                "source": "screening" if reused else "tuning",
                "screening_variant": name if reused else "",
            })
    return plan


def extended_plan(tuning_dir):
    plan = []
    for item in read_table(tuning_dir / "tuning_plan.csv").to_dict("records"):
        if item["r"] != 2:
            continue
        name = item["variant"].removesuffix("_r2")
        for r in (4, 8):
            plan.append({
                "variant": f"{name}_r{r}",
                "method": item["method"],
                "mode": item["mode"],
                "level": item["level"],
                "r": r,
                "alpha": item["alpha"] * (r / 2),
                "beta": item["beta"] * (r / 2),
                "source": "extended_tuning",
            })
    return plan


def combined_plan(extended_dir):
    results = read_table(extended_dir / "extended_tuning_summary.csv").set_index("variant")
    alpha = float(results.loc["norm_absolute_channel_r8", "alpha"])
    beta = float(results.loc["mixed_r8", "beta"])
    rows = [
        ("original", "original", "logarithmic", 0.0, 0.0, "screening"),
        ("norm", "norm", "absolute", alpha, 0.0, "extended_tuning"),
        ("mixed", "mixed", "logarithmic", 0.0, beta, "extended_tuning"),
        ("mixed_only", "mixed_only", "logarithmic", 0.0, beta, "combined"),
        ("combined1", "combined1", "absolute", alpha, beta, "combined"),
        ("combined2", "combined2", "absolute", alpha, beta, "combined"),
        ("combined1_half", "combined1", "absolute", alpha / 2, beta / 2, "combined"),
    ]
    plan = []
    for variant, method, mode, a, b, source in rows:
        plan.append({
            "variant": variant,
            "method": method,
            "mode": mode,
            "level": "channel",
            "alpha": a,
            "beta": b,
            "source": source
        })
    return plan


def previous_results(screening_dir, extended_dir):
    return {
        "original": read_reference(screening_dir, "screening", "original"),
        "norm": read_reference(
            extended_dir,
            "extended_tuning",
            "norm_absolute_channel_r8"
        ),
        "mixed": read_reference(extended_dir, "extended_tuning", "mixed_r8"),
    }


def control_plan(extended_dir, combined_dir):
    previous_plan = combined_plan(extended_dir)
    expected = next(item for item in previous_plan if item["variant"] == "combined1")
    diagnostics_path = combined_dir / "gradient_diagnostics.csv"
    if not diagnostics_path.exists():
        diagnostics_path = DEFAULT_COMBINED / "gradient_diagnostics.csv"
    diagnostics = read_table(diagnostics_path).sort_values("case")
    calibration, rates = [], {}
    baseline = 0.1
    for method in ("norm", "mixed", "combined1"):
        norms = diagnostics[["norm_original", "norm_" + method]]
        ratios = (norms.iloc[:, 1] / norms["norm_original"]).tolist()
        median_ratio = median(ratios)
        rates[method] = baseline * median_ratio
        for (_, case), ratio in zip(diagnostics.iterrows(), ratios):
            calibration.append({
                "target": method,
                "case": int(case["case"]),
                "seed": int(case["seed"]),
                "model_seed": int(case["model_seed"]),
                "batch_seed": int(case["batch_seed"]),
                "norm_original": float(case["norm_original"]),
                "norm_modified": float(case["norm_" + method]),
                "ratio": ratio,
                "median_ratio": median_ratio,
                "lr_img": rates[method],
            })

    original = previous_plan[0].copy()
    original["lr_img"] = baseline
    original["target"] = "original"
    plan = [original]

    for method, lr_img in rates.items():
        row = previous_plan[0].copy()
        row["variant"] = "original_lr_" + method
        row["lr_img"] = lr_img
        row["target"] = method
        row["source"] = "lr_control"
        plan.append(row)

    for item in previous_plan[1:3] + [expected]:
        row = item.copy()
        row["lr_img"] = baseline
        row["target"] = item["variant"]
        plan.append(row)
    return plan, calibration


def single_arguments(parser):
    parser.add_argument("--dataset", choices=DATASETS, default="FashionMNIST")
    parser.add_argument("--method", choices=METHODS, default="original")
    parser.add_argument("--ipc", type=int, choices=IPC_LOOPS, default=1)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[100])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-real", type=int, default=16)
    parser.add_argument("--batch-train", type=int, default=256)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--inner-epochs", type=int)
    parser.add_argument("--lr-img", type=float, default=0.1)
    parser.add_argument("--lr-net", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--mode", choices=NORM_MODES, default="logarithmic")
    parser.add_argument("--level", choices=NORM_LEVELS, default="channel")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Папка с данными (по умолчанию: ligankina/data)."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Папка результатов (по умолчанию: ligankina/results)."
    )
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="Сохранять промежуточные состояния нового запуска."
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="series", required=True)
    single_arguments(commands.add_parser("single"))

    for series in ("screening", "tuning", "extended_tuning", "combined", "lr_control"):
        command = commands.add_parser(series)
        command.add_argument("--device", default="cuda")
        command.add_argument("--data-dir", type=Path, default=ROOT / "data")
        command.add_argument("--results-dir", type=Path, default=ROOT / "results" / series)
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--limit", type=int)
        command.add_argument("--screening-dir", type=Path, default=DEFAULT_SCREENING)
        command.add_argument("--tuning-dir", type=Path, default=DEFAULT_TUNING)
        command.add_argument("--extended-tuning-dir", type=Path, default=DEFAULT_EXTENDED)
        command.add_argument("--combined-dir", type=Path, default=DEFAULT_COMBINED)

    args = parser.parse_args()
    series = args.series
    if series == "single":
        params = vars(args).copy()
        params.pop("series")
        run_experiment(**params)
        return

    references = {}
    if series == "screening":
        plan = screening_plan()
    elif series == "tuning":
        plan = tuning_plan()
        for item in plan:
            if item["source"] == "screening":
                references[item["variant"]] = read_reference(
                    args.screening_dir,
                    "screening",
                    item["screening_variant"]
                )
    elif series == "extended_tuning":
        plan = extended_plan(args.tuning_dir)
    else:
        references = previous_results(args.screening_dir, args.extended_tuning_dir)
        if series == "combined":
            plan = combined_plan(args.extended_tuning_dir)
        else:
            plan, calibration = control_plan(args.extended_tuning_dir, args.combined_dir)
            references["combined1"] = read_reference(args.combined_dir, "combined", "combined1")

    run_series(args, series, plan, references)
    if series == "lr_control" and not args.dry_run:
        path = args.results_dir / "lr_calibration.csv"
        if not path.exists():
            save_table(path, calibration)


if __name__ == "__main__":
    main()
