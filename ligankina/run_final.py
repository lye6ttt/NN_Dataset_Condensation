import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset
from torchvision.datasets import FashionMNIST

from kitanin.run_gm import initialize
from ligankina.fast_mixed_matching import fast_mixed_callbacks
from ligankina.gradient_norm import hybrid_match_loss
from ligankina.experiments import (
    ROOT,
    read_table,
    read_config,
    save_config,
    save_table,
    reference_path,
)
from utils.condensation import condense
from utils.datasets import load_data
from utils.matching import match_loss
from utils.models import get_model
from utils.train import evaluate_model, synchronize, train_model


RESULTS_ROOT = ROOT / "results"
SETTINGS = {
    "dataset": "FashionMNIST",
    "ipc": 10,
    "k": 20,
    "steps": 2,
    "inner_epochs": 5,
    "batch_real": 64,
    "batch_train": 256,
    "lr_net": 0.01,
    "split_seed": 42,
    "eps": 1e-6,
}
METHODS = {
    "original": {
        "lr_img": 0.1,
        "alpha": 0.0,
        "beta": 0.0,
        "mode": "logarithmic",
        "level": "channel"
    },
    "original_lr_combined1": {
        "lr_img": 1.1802771927857527,
        "alpha": 0.0,
        "beta": 0.0,
        "mode": "logarithmic",
        "level": "channel",
    },
    "combined1_fast": {
        "lr_img": 0.1,
        "alpha": 3317.7262755305305,
        "beta": 30.39220326203686,
        "mode": "absolute",
        "level": "channel",
    },
}
SYNTHESIS_SEEDS = (42, 43, 44)
EVAL_SEEDS = (100, 101, 102)
EPOCHS = 100
SPLITS = ("val", "test")


def final_plan():
    sources = {
        "original": "screening",
        "original_lr_combined1": "lr_control",
        "combined1_fast": "fast_validation"
    }
    plan = []
    for seed in SYNTHESIS_SEEDS:
        for method, settings in METHODS.items():
            row = {"method": method, "seed_data": seed}
            row.update(settings)
            row["source"] = "new"
            if seed == 42:
                row["source"] = sources[method]
            row["run_dir"] = f"runs/{method}/seed_{seed}"
            plan.append(row)
    return plan


def synthesize(train, info, item, device, environment):
    method = item["method"]
    settings = METHODS[method]
    class_match, mixed = match_loss, None
    if method == "combined1_fast":
        def loss(g_syn, g_real):
            return hybrid_match_loss(
                g_syn,
                g_real,
                alpha=settings["alpha"],
                mode=settings["mode"],
                level=settings["level"],
                eps=SETTINGS["eps"]
            )
        class_match, mixed = fast_mixed_callbacks(
            loss,
            match_loss,
            info["num_classes"],
            settings["beta"]
        )
    engine = SETTINGS.copy()
    engine["device"] = device
    engine["lr_img"] = settings["lr_img"]
    engine["model_fn"] = get_model
    engine["mixed_weight"] = settings["beta"]
    synchronize(device)
    start = perf_counter()
    images, labels, history = condense(
        train,
        info,
        engine,
        seed=item["seed_data"],
        init_fn=initialize,
        match_fn=class_match,
        mixed_fn=mixed
    )
    synchronize(device)
    return {
        "images": images,
        "labels": labels,
        "history": history,
        "synth_seconds": perf_counter() - start,
        "source": "new",
        "environment": environment
    }


def load_splits(data_dir, normalization, saved_split, classes):
    mean, std = normalization["mean"], normalization["std"]
    normalization = {"mean": mean, "std": std}
    images, labels, train, val, info = load_data(
        data_dir,
        SETTINGS["dataset"],
        SETTINGS["split_seed"],
        normalization
    )
    same_train = np.array_equal(train, saved_split["train"])
    same_val = np.array_equal(val, saved_split["val"])
    same_classes = info["classes"] == classes
    if not (same_train and same_val and same_classes):
        raise ValueError("Разбиение FashionMNIST или порядок классов отличается от исходного")
    test = FashionMNIST(data_dir, train=False, download=True)
    if test.classes != classes or len(test) != 10000:
        raise ValueError("Неожиданные параметры официальной тестовой выборки FashionMNIST")
    test_images = test.data.to(torch.float32).unsqueeze(1)
    test_images.div_(255)
    test_images.sub_(mean[0])
    test_images.div_(std[0])
    return TensorDataset(
        images[train],
        labels[train]
    ), info, [(images[val], labels[val]), (test_images, test.targets)]


def metric_rows(item, seed, result):
    environment = json.loads(result["environment"].item())
    rows = []
    for i, split in enumerate(SPLITS):
        row = {
            "method": item["method"],
            "seed_data": item["seed_data"],
            "seed_eval": seed,
            "split": split,
            "accuracy": float(result["accuracy"][i]),
            "macro_f1": float(result["macro_f1"][i]),
            "train_seconds": float(result["train_seconds"]),
            "eval_seconds": float(result["eval_seconds"][i]),
        }
        row.update(environment)
        rows.append(row)
    return rows


def evaluate(record, splits, seed, device, environment):
    model, history, train_seconds = train_model(
        record["images"],
        record["labels"],
        seed,
        EPOCHS,
        device,
        batch_size=SETTINGS["batch_train"],
        model_name="ConvNet"
    )
    scores, seconds = [], []
    for images, labels in splits:
        synchronize(device)
        start = perf_counter()
        scores.append(evaluate_model(model, images, labels, device))
        synchronize(device)
        seconds.append(perf_counter() - start)
    return {
        "accuracy": [row["accuracy"] for row in scores],
        "macro_f1": [row["macro_f1"] for row in scores],
        "confusion": np.stack([row["confusion"] for row in scores]),
        "eval_seconds": seconds,
        "train_loss": [row["train_loss"] for row in history],
        "train_seconds": train_seconds,
        "seed_eval": seed,
        "splits": SPLITS,
        "environment": json.dumps(environment),
    }


def reference_syntheses(root):
    def folder_for(series):
        folder = root / series
        if folder.exists():
            return folder
        return RESULTS_ROOT / series

    screening = read_table(folder_for("screening") / "screening_summary.csv")
    original = screening.set_index("variant", drop=False).loc["original"]
    original_dir = reference_path(folder_for("screening"), original)
    info = read_config(original_dir / "config.json")["info"]
    normalization = {"mean": info["mean"], "std": info["std"]}
    with np.load(original_dir / "split.npz") as saved:
        split = dict(saved)
    initial = torch.load(
        original_dir / "initial.pt",
        map_location="cpu",
        weights_only=True
    )
    references = {}
    for method, series in [
        ("original", "screening"),
        ("original_lr_combined1", "lr_control"),
        ("combined1_fast", "fast_validation")
    ]:
        folder = folder_for(series)
        if series == "fast_validation":
            row = read_table(folder / "synthesis.csv").set_index("variant").loc[method]
            directory = folder / row["run_dir"]
            config = read_config(folder / "config.json")
            comparison_dir = folder
            seed = config["synthesis_seed"]
            norm = config["normalization"]
        else:
            summary = read_table(folder / (series + "_summary.csv"))
            row = summary.set_index("variant", drop=False).loc[method]
            directory = reference_path(folder, row)
            config = read_config(directory / "config.json")
            comparison_dir = directory
            seed = config["seed_data"]
            norm = {key: config["info"][key] for key in normalization}
        expected = SETTINGS.copy()
        expected.update(METHODS[method])
        for key, value in expected.items():
            if config[key] != value:
                raise ValueError(f"{method}: отличается параметр {key}")
        if seed != 42 or norm != normalization:
            raise ValueError(f"{method}: отличается seed или нормализация")
        with np.load(comparison_dir / "split.npz") as other:
            if any(not np.array_equal(other[key], split[key]) for key in split):
                raise ValueError(f"{method}: отличается разбиение")
        other = torch.load(
            comparison_dir / "initial.pt",
            map_location="cpu",
            weights_only=True
        )
        if any(not torch.equal(other[key], initial[key]) for key in initial):
            raise ValueError(f"{method}: отличаются начальные изображения")
        record = torch.load(
            directory / "synthetic.pt",
            map_location="cpu",
            weights_only=True
        )
        record.update(
            history=read_table(directory / "history.csv").to_dict("records"),
            synth_seconds=float(row["synth_seconds"]),
            source=series,
            environment={key: config[key] for key in ("device", "gpu", "torch", "cuda")}
        )
        references[method] = record
    return references, normalization, split, info["classes"]


def progress_table(output, plan):
    progress, metrics = [], []
    for item in plan:
        directory = output / item["run_dir"]
        path = directory / "synthetic.pt"
        row = item.copy()
        row["synthesis"] = "pending"
        row["synth_seconds"] = ""
        row["synthesis_gpu"] = ""
        row["eval_completed"] = 0
        if path.exists():
            record = torch.load(path, map_location="cpu", weights_only=True)
            if record["method"] != item["method"] or record["seed_data"] != item["seed_data"]:
                raise ValueError(f"Другой синтез в {path}")
            row.update(
                synthesis="completed",
                synth_seconds=record["synth_seconds"],
                synthesis_gpu=record["environment"]["gpu"]
            )
            for seed in EVAL_SEEDS:
                evaluation = directory / f"eval_{seed}.npz"
                if evaluation.exists():
                    with np.load(evaluation, allow_pickle=False) as stored:
                        metrics.extend(metric_rows(item, seed, dict(stored)))
                    row["eval_completed"] += 1
        elif item["source"] != "new":
            row["synthesis"] = "reusable"
        progress.append(row)
    return progress, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    output = args.results_root / "final"
    plan = final_plan()
    references, normalization, split, classes = reference_syntheses(args.results_root)
    config = {
        **SETTINGS,
        "methods": METHODS,
        "synthesis_seeds": list(SYNTHESIS_SEEDS),
        "evaluation_seeds": list(EVAL_SEEDS),
        "evaluation_epochs": EPOCHS,
        "splits": list(SPLITS),
        "normalization": normalization,
        "classes": classes,
        "model": "ConvNet",
        "initialization": "Gaussian",
        "dtype": "torch.float32",
        "cudnn_enabled": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "device_type": device.type,
        "data_dir": str(args.data_dir)
    }
    config_path = output / "final_config.json"
    if config_path.exists():
        previous = read_config(config_path)
        for key in [
            *SETTINGS,
            "methods",
            "synthesis_seeds",
            "evaluation_seeds",
            "evaluation_epochs",
            "normalization"
        ]:
            if previous[key] != config[key]:
                raise ValueError(f"Отличаются настройки: {key}")
    progress, metrics = progress_table(output, plan)
    print(pd.DataFrame(progress)[[
        "method",
        "seed_data",
        "synthesis",
        "eval_completed"
    ]].to_string(index=False))
    print(f"Завершено оценок классификаторов: {len(metrics) // 2}/27.")
    jobs = []
    for row in progress:
        if row["eval_completed"] < len(EVAL_SEEDS):
            jobs.append(row)
    if args.dry_run or not jobs:
        return
    output.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        save_config(config_path, config)
    save_table(output / "final_plan.csv", plan)
    environment = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "",
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda or ""
    }
    train, info, splits = load_splits(args.data_dir, normalization, split, classes)
    for item in jobs[:args.limit]:
        directory = output / item["run_dir"]
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "synthetic.pt"
        if path.exists():
            record = torch.load(path, map_location="cpu", weights_only=True)
        else:
            if item["source"] == "new":
                record = synthesize(train, info, item, device, environment)
            else:
                record = dict(references[item["method"]])
            record.update(method=item["method"], seed_data=item["seed_data"])
            if not torch.isfinite(record["images"]).all():
                raise ValueError("Синтетические изображения содержат NaN или бесконечность")
            torch.save(record, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            item.update(
                synthesis="completed",
                synth_seconds=record["synth_seconds"],
                synthesis_gpu=record["environment"]["gpu"]
            )
            save_table(output / "final_progress.csv", progress)
        for seed in EVAL_SEEDS:
            evaluation = directory / f"eval_{seed}.npz"
            if evaluation.exists():
                continue
            print(item["method"], item["seed_data"], seed, flush=True)
            result = evaluate(record, splits, seed, device, environment)
            temporary = evaluation.with_suffix(".tmp.npz")
            np.savez(temporary, **result)
            temporary.replace(evaluation)
            metrics.extend(metric_rows(
                item,
                seed,
                {key: np.asarray(value) for key, value in result.items()}
            ))
            item["eval_completed"] += 1
            save_table(output / "final_metrics.csv", metrics)
            save_table(output / "final_progress.csv", progress)


if __name__ == "__main__":
    main()
