import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
from src import TimeSeriesDataset, GRUClassifier, LSTMClassifier, RNNClassifier, time_series_train_loop, read_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support, confusion_matrix, cohen_kappa_score
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import os
from pathlib import Path
import random
import argparse
import time
import re

parser = argparse.ArgumentParser()
parser.add_argument("--retrain", default="false", help="Retrain model")
parser.add_argument("--skip-test", default="false", help="Retrain model")
args = parser.parse_args()

def parse_bool(arg):
    is_true = arg.strip().lower() == "true"
    is_false = arg.strip().lower() == "false"
    
    if is_true:
        return True
    elif is_false:
        return False
    else:
        raise ValueError("Retrain argument is neither 'true' nor 'false'")


class TrainingProcedure:
    
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_sizes = [16, 32, 64]
        self.num_layers = [1, 2]
        self.batch_size = 128
        self.epochs = 200
        self.seed = 42
    
    def run(self):
        
        print(f"Device used: {str(self.device)}")
        
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
        
        os.makedirs("models", exist_ok=True)
        os.makedirs("logs/training", exist_ok=True)
        
        datasets = {
            "A": "data/SerieA_train.csv",
            "B": "data/SerieB_train.csv",
            "C": "data/SerieC_train.csv"
        }
        
        for name, train_path in datasets.items():
            
            print(f"Starting training for dataset {name}.")
            train_dataset = TimeSeriesDataset(train_path)
            
            print("Sampling data...")
            indices = np.arange(len(train_dataset))
            labels = [train_dataset[i]["label"].item() for i in indices]
            train_idx, val_idx = train_test_split(
                indices,
                test_size=0.25,
                random_state=self.seed,
                stratify=labels,
            )
            
            train_sampler = SubsetRandomSampler(train_idx)
            val_sampler = SubsetRandomSampler(val_idx)
            print("Done.")
            
            print("Creating DataLoaders...")
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.batch_size,
                sampler=train_sampler,
            )

            val_loader = DataLoader(
                train_dataset,
                batch_size=self.batch_size,
                sampler=val_sampler,
            )
            print("Done.")
            
            input_size = train_dataset[0]["data"].shape[-1]
            num_classes = len(set(labels))
            
            criterion = torch.nn.CrossEntropyLoss()
            
            print("Training batches...")
            for hidden_size in self.hidden_sizes:
                for num_layer in self.num_layers:
                        
                    summary = (
                        f"Dataset {name} | "
                        f"Hidden layers: {hidden_size} | "
                        f"Number of layers: {num_layer} | "
                    )
                    
                    model_id = f"dataset{name}_hidden{str(hidden_size)}_layer{str(num_layer)}"
                    
                    rnn = RNNClassifier(
                        input_size=input_size,
                        hidden_size=hidden_size,
                        num_layers=num_layer,
                        num_classes=num_classes,
                    ).to(self.device)
                    rnn_optimizer = torch.optim.Adam(rnn.parameters(), lr=1e-3)
                    
                    lstm = LSTMClassifier(
                        input_size=input_size,
                        hidden_size=hidden_size,
                        num_layers=num_layer,
                        num_classes=num_classes,
                    ).to(self.device)
                    lstm_optimizer = torch.optim.Adam(lstm.parameters(), lr=1e-3)
                    gru = GRUClassifier(
                        input_size=input_size,
                        hidden_size=hidden_size,
                        num_layers=num_layer,
                        num_classes=num_classes,
                    ).to(self.device)
                    gru_optimizer = torch.optim.Adam(gru.parameters(), lr=1e-3)
                    
                    print("Tuning RNN" + "\n" + summary)
                    rnn_history, rnn_stats = time_series_train_loop(
                        epochs=self.epochs,
                        model=rnn,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        criterion=criterion,
                        optimizer=rnn_optimizer,
                        device=self.device,
                        save_path=f"models/{model_id}_RNN.pt",
                    )
                    
                    print("Tuning LSTM" + "\n" + summary)
                    lstm_history, lstm_stats = time_series_train_loop(
                        epochs=self.epochs,
                        model=lstm,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        criterion=criterion,
                        optimizer=lstm_optimizer,
                        device=self.device,
                        save_path=f"models/{model_id}_LSTM.pt",
                    )
                    
                    print("Tuning GRU" + "\n" + summary)
                    gru_history, gru_stats = time_series_train_loop(
                        epochs=self.epochs,
                        model=gru,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        criterion=criterion,
                        optimizer=gru_optimizer,
                        device=self.device,
                        save_path=f"models/{model_id}_GRU.pt",
                    )
                    
                    rnn_history.to_csv(f"logs/training/{model_id}_history_RNN.csv", index=False)
                    lstm_history.to_csv(f"logs/training/{model_id}_history_LSTM.csv", index=False)
                    gru_history.to_csv(f"logs/training/{model_id}_history_GRU.csv", index=False)
                    
                    rnn_stats.to_csv(f"logs/training/{model_id}_stats_RNN.csv", index=False)
                    lstm_stats.to_csv(f"logs/training/{model_id}_stats_LSTM.csv", index=False)
                    gru_stats.to_csv(f"logs/training/{model_id}_stats_GRU.csv", index=False)


class TestingProcedure:
    
    MODEL_CLASSES = {
        "RNN": RNNClassifier,
        "LSTM": LSTMClassifier,
        "GRU": GRUClassifier,
    }
    
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_sizes = [16, 32, 64]
        self.num_layers = [1, 2]
        self.batch_size = 128
        self.seed = 42
    
    def run(self):
        
        print(f"Device used: {str(self.device)}")
        
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
        
        os.makedirs("logs/testing", exist_ok=True)
        
        datasets = {
            "A": "data/SerieA_test.csv",
            "B": "data/SerieB_test.csv",
            "C": "data/SerieC_test.csv",
        }
        
        results = []
        per_class_f1_results = []
        
        for name, test_path in datasets.items():
            
            print(f"Starting testing for dataset {name}.")
            
            test_dataset = TimeSeriesDataset(test_path)
            test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)
            
            input_size = test_dataset[0]["data"].shape[-1]
            num_classes = len(set(s["label"].item() for s in test_dataset))
            
            print("Testing batches...")
            for hidden_size in self.hidden_sizes:
                for num_layer in self.num_layers:
                    
                    model_id = f"dataset{name}_hidden{str(hidden_size)}_layer{str(num_layer)}"
                    
                    summary = (
                        f"Dataset {name} | "
                        f"Hidden layers: {hidden_size} | "
                        f"Number of layers: {num_layer}"
                    )
                    
                    for model_type, model_class in self.MODEL_CLASSES.items():
                        
                        print(f"Evaluating {model_type}" + "\n" + summary)
                        
                        model = model_class(
                            input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layer,
                            num_classes=num_classes,
                        ).to(self.device)
                        
                        model_path = f"models/{model_id}_{model_type}.pt"
                        model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
                        model.eval()
                        
                        all_preds = []
                        all_labels = []
                        total_inference_time = 0.0
                        
                        with torch.no_grad():
                            for batch in test_loader:
                                x = batch["data"].to(self.device)
                                y = batch["label"].to(self.device)

                                if self.device.type == "cuda":
                                    torch.cuda.synchronize()
                                start_time = time.perf_counter()
                                logits = model(x)
                                if self.device.type == "cuda":
                                    torch.cuda.synchronize()
                                total_inference_time += time.perf_counter() - start_time

                                preds = logits.argmax(dim=1)
                                all_preds.extend(preds.cpu().numpy())
                                all_labels.extend(y.cpu().numpy())
                        
                        all_preds = np.array(all_preds)
                        all_labels = np.array(all_labels)
                        latency_ms = (total_inference_time / len(test_dataset)) * 1_000
                        
                        acc = balanced_accuracy_score(all_labels, all_preds)
                        kappa = cohen_kappa_score(all_labels, all_preds)
                        precision, recall, f1, _ = precision_recall_fscore_support(
                            all_labels, all_preds, average="weighted", zero_division=0
                        )
                        class_labels = np.arange(num_classes)
                        _, _, per_class_f1, support = precision_recall_fscore_support(
                            all_labels,
                            all_preds,
                            labels=class_labels,
                            average=None,
                            zero_division=0,
                        )
                        cm = confusion_matrix(all_labels, all_preds)
                        
                        print(
                            f"Accuracy: {acc:.4f} | Kappa: {kappa:.4f} | Precision: {precision:.4f} | "
                            f"Recall: {recall:.4f} | F1: {f1:.4f} | "
                            f"Latency: {latency_ms:.4f} ms/sample"
                        )
                        
                        results.append({
                            "dataset": name,
                            "model_type": model_type,
                            "hidden_size": hidden_size,
                            "num_layers": num_layer,
                            "accuracy": round(acc, 4),
                            "kappa": round(kappa, 4),
                            "precision": round(precision, 4),
                            "recall": round(recall, 4),
                            "f1": round(f1, 4),
                            "latency_ms": round(latency_ms, 4),
                            "confusion_matrix": cm.tolist(),
                        })

                        per_class_f1_results.extend(
                            {
                                "dataset": name,
                                "model_type": model_type,
                                "hidden_size": hidden_size,
                                "num_layers": num_layer,
                                # Dataset labels are converted from one-based to zero-based
                                # indices in TimeSeriesDataset, so convert them back here.
                                "class_label": int(class_label + 1),
                                "f1_score": round(float(class_f1), 4),
                                "support": int(class_support),
                            }
                            for class_label, class_f1, class_support in zip(
                                class_labels, per_class_f1, support
                            )
                        )
        
        results_df = pd.DataFrame(results)
        results_df.to_csv("logs/testing/results.csv", index=False)
        print("Results saved to logs/testing/results.csv")

        per_class_f1_df = pd.DataFrame(per_class_f1_results)
        per_class_f1_df.to_csv("logs/testing/per_class_f1_scores.csv", index=False)
        print("Per-class F1 scores saved to logs/testing/per_class_f1_scores.csv")


class PlottingProcedure:
    
    def __init__(self) -> None:
        os.makedirs("viz", exist_ok=True)
    
    def group_by_label(self, dataset):
        labels = sorted({sample["label"] for sample in dataset})
        grouped = {label: [] for label in labels}

        for label in labels:
            for s in dataset:
                if s["label"] == label:
                    grouped[label].append(s["data"])

        for label in labels:
            grouped[label] = np.stack(grouped[label], axis=0)
            grouped[label] = np.mean(grouped[label], axis=0)
        
        return grouped
    
    def make_table_validation(self, combined_stats, save_path):
        table = combined_stats.pivot(
            index="model_type",
            columns=["num_layers", "hidden_size"],
            values="best_val_acc",
        )

        table = table.sort_index(axis=1, level=[0, 1])

        table.columns = pd.MultiIndex.from_tuples(
            [
                (f"{layer} camada{'s' if layer > 1 else ''}", hidden)
                for layer, hidden in table.columns
            ],
            names=["Camadas", "Espaço Oculto"],
        )

        table.index.name = "Modelo"

        table.to_latex(
            save_path,
            multicolumn=True,
            multicolumn_format="c",
            float_format="%.3f",
            escape=False,
        )

    def make_table_test(self, df, save_path):
        table = df.pivot(
            index="model_type",
            columns=["num_layers", "hidden_size"],
            values="accuracy"
        )

        table = table.sort_index(axis=1, level=[0, 1])

        table.columns = pd.MultiIndex.from_tuples(
            [
                (f"{layer} camada{'s' if layer > 1 else ''}", hidden)
                for layer, hidden in table.columns
            ],
            names=["Camadas", "Espaço Oculto"]
        )
        table.index.name = "Modelo"
        table.to_latex(
            save_path,
            multicolumn=True,
            multicolumn_format="c",
            float_format="%.3f",
            escape=False
        )
    
    def run(self):
        
        # EDA
        dataset_a = read_dataset("data/SerieA_train.csv")
        dataset_b = read_dataset("data/SerieB_train.csv")
        dataset_c = read_dataset("data/SerieC_train.csv")
        
        grouped_a = self.group_by_label(dataset_a)
        grouped_b = self.group_by_label(dataset_b)
        grouped_c = self.group_by_label(dataset_c)
        
        all_grouped = {
            "Dataset A": grouped_a,
            "Dataset B": grouped_b,
            "Dataset C": grouped_c,
        }
        
        max_classes = max(len(grouped) for grouped in all_grouped.values())
        
        fig, axes = plt.subplots(
            nrows=len(all_grouped),
            ncols=max_classes,
            figsize=(4 * max_classes, 3 * len(all_grouped)),
            sharex=True,
            sharey=True
        )

        axes = np.atleast_2d(axes)

        for row, (dataset_name, grouped_data) in enumerate(all_grouped.items()):
            for col in range(max_classes):
                
                ax = axes[row, col]

                if col not in grouped_data:
                    ax.set_visible(False)
                    continue
                
                series = grouped_data[col]  # shape: (timesteps, 2)

                for feature in range(series.shape[1]):
                    ax.plot(series[:, feature])

                ax.set_title(f"Classe {str(int(col) + 1)}", fontsize=20)
                ax.grid(alpha=0.3)

                if col == 0:
                    ax.set_ylabel(dataset_name, fontsize=20)
                ax.tick_params(labelsize=20)
        
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        handles = [
            Line2D([0], [0], color=colors[0], linewidth=2, label="Atributo 1"),
            Line2D([0], [0], color=colors[1], linewidth=2, label="Atributo 2"),
        ]
        fig.subplots_adjust(bottom=0.15)
        fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.02), bbox_transform=fig.transFigure, fontsize=20)
        fig.savefig("viz/median_time_series.png", dpi=300)
        
        # TRAINING
        history_filename = re.compile(
            r"dataset(?P<dataset>[A-Za-z0-9]+)_hidden(?P<hidden_size>\d+)_"
            r"layer(?P<num_layers>\d+)_history_(?P<model_type>RNN|LSTM|GRU)\.csv"
        )

        ## History
        histories = []
        for history_path in sorted(Path("logs/training").glob("*_history_*.csv")):
            match = history_filename.fullmatch(history_path.name)
            if match is None:
                continue
            
            history = pd.read_csv(history_path)
            metadata = match.groupdict()
            history.insert(0, "dataset", metadata["dataset"])
            history.insert(1, "model_type", metadata["model_type"])
            history.insert(2, "hidden_size", int(metadata["hidden_size"]))
            history.insert(3, "num_layers", int(metadata["num_layers"]))
            histories.append(history)
        combined_history = pd.concat(histories, ignore_index=True)
        
        ## Stats
        stats_filename = re.compile(
            r"dataset(?P<dataset>[A-Za-z0-9]+)_hidden(?P<hidden_size>\d+)_"
            r"layer(?P<num_layers>\d+)_stats_(?P<model_type>RNN|LSTM|GRU)\.csv"
        )
        stats = []

        for stats_path in sorted(Path("logs/training").glob("*_stats_*.csv")):
            match = stats_filename.fullmatch(stats_path.name)
            if match is None:
                continue
            
            stat = pd.read_csv(stats_path)
            metadata = match.groupdict()
            stat.insert(0, "dataset", metadata["dataset"])
            stat.insert(1, "model_type", metadata["model_type"])
            stat.insert(2, "hidden_size", int(metadata["hidden_size"]))
            stat.insert(3, "num_layers", int(metadata["num_layers"]))
            stats.append(stat)
        combined_stats = pd.concat(stats, ignore_index=True)
        
        self.make_table_validation(combined_stats.loc[combined_stats["dataset"] == "A"], "viz/valTableA.tex")
        self.make_table_validation(combined_stats.loc[combined_stats["dataset"] == "B"], "viz/valTableB.tex")
        self.make_table_validation(combined_stats.loc[combined_stats["dataset"] == "C"], "viz/valTableC.tex")
        
        best_stats = (
            combined_stats.loc[
                combined_stats.groupby(
                    ["dataset", "model_type"]
                )["best_val_acc"].idxmax()
            ]
            .reset_index(drop=True)
        )
        
        config_columns = ["dataset", "model_type", "hidden_size", "num_layers"]

        best_history = combined_history.merge(
            best_stats[config_columns].drop_duplicates(),
            on=config_columns,
            how="inner",
        )

        datasets = sorted(best_history["dataset"].unique())
        models = ["RNN", "LSTM", "GRU"]

        fig, axes = plt.subplots(
            len(datasets),
            len(models),
            figsize=(5 * len(models), 4 * len(datasets)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )

        for row, dataset in enumerate(datasets):
            for col, model in enumerate(models):
                ax = axes[row, col]

                history = best_history[
                    (best_history["dataset"] == dataset)
                    & (best_history["model_type"] == model)
                ].sort_values("epoch")

                if history.empty:
                    ax.set_visible(False)
                    continue
                
                config = best_stats[
                    (best_stats["dataset"] == dataset)
                    & (best_stats["model_type"] == model)
                ].iloc[0]

                ax.plot(history["epoch"], history["train_loss"], label="Treino")
                ax.plot(history["epoch"], history["val_loss"], "--", label="Validação")
                ax.set_title(
                    f"{dataset} | {model}\n"
                    f"Acurácia: {config['best_val_acc']:.4f}",
                    fontsize=20
                )
                ax.grid(alpha=0.3)
                ax.legend(fontsize=20)
                ax.tick_params(labelsize=18)

        for ax in axes[:, 0]:
            ax.set_ylabel("Perda", fontsize=20)

        for ax in axes[-1, :]:
            ax.set_xlabel("Época", fontsize=20)
        fig.tight_layout()
        fig.savefig("viz/best_loss_curves.png", dpi=300)
        
        # TESTING
        results = pd.read_csv("logs/testing/results.csv")
        resultsA = results.loc[results["dataset"] == "A"][["model_type", "hidden_size", "num_layers", "accuracy", "latency_ms"]]
        resultsB = results.loc[results["dataset"] == "B"][["model_type", "hidden_size", "num_layers", "accuracy", "latency_ms"]]
        resultsC = results.loc[results["dataset"] == "C"][["model_type", "hidden_size", "num_layers", "accuracy", "latency_ms"]]
        
        self.make_table_test(resultsA, "viz/testTableA.tex")
        self.make_table_test(resultsB, "viz/testTableB.tex")
        self.make_table_test(resultsC, "viz/testTableC.tex")
        
        merged = results.merge(
            combined_stats[
                [
                    "dataset",
                    "model_type",
                    "hidden_size",
                    "num_layers",
                    "total_time_s",
                    "best_epoch",
                ]
            ],
            on=["dataset", "model_type", "hidden_size", "num_layers"],
            how="left",
        )

        best_results = (
            merged.loc[
                merged.groupby(["dataset", "model_type"])["accuracy"].idxmax()
            ]
            .sort_values(["dataset", "model_type"])
            .reset_index(drop=True)
        )

        best_results = (
            best_results[
                [
                    "dataset",
                    "model_type",
                    "hidden_size",
                    "num_layers",
                    "accuracy",
                    "kappa",
                    "latency_ms",
                    "total_time_s",
                    "best_epoch",
                ]
            ]
            .rename(columns={
                "dataset": "Dataset",
                "model_type": "Modelo",
                "hidden_size": "Espaço oculto",
                "num_layers": "Camadas",
                "accuracy": "Acurácia",
                "kappa": "Kappa",
                "latency_ms": "Latência (ms)",
                "total_time_s": "Tempo total (s)",
                "best_epoch": "Melhor época",
            })
        )

        best_results.to_latex(
            "viz/best_results.tex",
            multicolumn=True,
            float_format="%.3f",
            escape=False,
            index=False
        )
        
        # --- Per-class F1 (best config per dataset × model_type) ---
        per_class_f1 = pd.read_csv("logs/testing/per_class_f1_scores.csv")

        # best_results was already computed above (lines 608–614)
        # Re-map column names back to match per_class_f1 columns
        best_configs = best_results.rename(columns={
            "Dataset": "dataset",
            "Modelo": "model_type",
            "Espaço oculto": "hidden_size",
            "Camadas": "num_layers",
        })[["dataset", "model_type", "hidden_size", "num_layers"]]

        best_per_class = per_class_f1.merge(best_configs, on=["dataset", "model_type", "hidden_size", "num_layers"])

        datasets = sorted(best_per_class["dataset"].unique())
        model_types = ["RNN", "LSTM", "GRU"]

        fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), sharey=True)
        axes = np.atleast_1d(axes)

        for ax, dataset in zip(axes, datasets):
            df = best_per_class[best_per_class["dataset"] == dataset]
            classes = sorted(df["class_label"].unique())
            x = np.arange(len(classes))
            width = 0.8 / len(model_types)

            for i, model in enumerate(model_types):
                scores = [
                    df[(df["model_type"] == model) & (df["class_label"] == c)]["f1_score"].values[0]
                    for c in classes
                ]
                ax.bar(x + i * width, scores, width, label=model)

            ax.set_xticks(x + width * (len(model_types) - 1) / 2)
            ax.set_xticklabels(classes, fontsize=15)
            ax.set_xlabel("Classe", fontsize=20)
            ax.set_title(f"Dataset {dataset}", fontsize=20)
            ax.grid(alpha=0.3, axis="y")
            
        axes[-1].legend(loc="lower right", fontsize=15)
        axes[0].set_ylabel("F1 Score", fontsize=20)
        for ax in axes:
            ax.tick_params(axis='both', labelsize=15)
        fig.savefig("viz/per_class_f1.png", dpi=300, bbox_inches='tight')


if __name__ == "__main__":
    print("\n\n -- START OF TRAINING -- ")
    models_path = Path("models")
    if not models_path.exists() or len(os.listdir(models_path)) < 1 or parse_bool(args.retrain):
        training = TrainingProcedure()
        training.run()
    print("\n\n -- START OF TESTING -- ")
    if not parse_bool(args.skip_test):
        testing = TestingProcedure()
        testing.run()
    print("\n\n -- START OF PLOTTING -- ")
    plotting = PlottingProcedure()
    plotting.run()
    print("\n\n -- END OF PROCESS -- ")
