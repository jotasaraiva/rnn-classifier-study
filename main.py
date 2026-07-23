import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
from src import TimeSeriesDataset, GRUClassifier, LSTMClassifier, RNNClassifier, time_series_train_loop
from sklearn.model_selection import train_test_split
import os
import random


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
            "A": {
                "train": "data/SerieA_train.csv",
                "test": "data/SerieA_test.csv"
            },
            "B": {
                "train": "data/SerieB_train.csv",
                "test": "data/SerieB_test.csv"
            },
            "C": {
                "train": "data/SerieC_train.csv",
                "test": "data/SerieC_test.csv"
            }
        }
        
        for name, dataset in datasets.items():
            
            print(f"Starting training for dataset {name}.")
            
            train_path = dataset["train"]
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
                        

if __name__ == "__main__":
    training = TrainingProcedure()
    print("START OF PROCESS")
    training.run()
    print("END OF PROCESS")