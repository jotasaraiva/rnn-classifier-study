import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
from src import TimeSeriesDataset, GRUClassifier, LSTMClassifier, RNNClassifier, time_series_train_loop
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import pandas as pd
import os
from pathlib import Path
import random
import argparse
import time

parser = argparse.ArgumentParser()
parser.add_argument("--retrain", default="false", help="Retrain model")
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
                        
                        acc = accuracy_score(all_labels, all_preds)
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
                            f"Accuracy: {acc:.4f} | Precision: {precision:.4f} | "
                            f"Recall: {recall:.4f} | F1: {f1:.4f} | "
                            f"Latency: {latency_ms:.4f} ms/sample"
                        )
                        
                        results.append({
                            "dataset": name,
                            "model_type": model_type,
                            "hidden_size": hidden_size,
                            "num_layers": num_layer,
                            "accuracy": round(acc, 4),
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


if __name__ == "__main__":
    print("\n\nSTART OF TRAINING")
    models_path = Path("models")
    if not models_path.exists() or len(os.listdir(models_path)) < 1 or parse_bool(args.retrain):
        training = TrainingProcedure()
        training.run()
    print("\n\nSTART OF TESTING")
    testing = TestingProcedure()
    testing.run()
    print("END OF PROCESS")
