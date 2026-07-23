import time
import pandas as pd
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from pathlib import Path

def time_series_train_loop(
    epochs: int,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    save_path: str | Path = "best_model.pt",
) -> tuple[pd.DataFrame, pd.DataFrame]:

    best_val_acc = 0.0
    best_epoch = 0
    history = []

    start_time = time.time()

    for epoch in range(epochs):

        # Training
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in train_loader:

            x = batch["data"].to(device)
            y = batch["label"].to(device)

            # Forward pass
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
            predictions = logits.argmax(dim=1)
            train_correct += (predictions == y).sum().item()
            train_total += y.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # Validation
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader:
                x = batch["data"].to(device)
                y = batch["label"].to(device)

                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)
                predictions = logits.argmax(dim=1)
                val_correct += (predictions == y).sum().item()
                val_total += y.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), save_path)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })
        
    total_time = time.time() - start_time

    stats = pd.DataFrame([{
        "total_time_s": round(total_time, 2),
        "best_val_acc": round(best_val_acc, 4),
        "best_epoch": best_epoch,
        "final_train_acc": round(history[-1]["train_acc"], 4),
        "final_val_acc": round(history[-1]["val_acc"], 4),
        "final_train_loss": round(history[-1]["train_loss"], 4),
        "final_val_loss": round(history[-1]["val_loss"], 4),
        "epochs_trained": len(history),
    }])

    return pd.DataFrame(history), stats