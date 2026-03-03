import enum
import torch
import time
import torch.optim as optim
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(model, criterion, optim, train_dataloader):
    model.to(device)
    model.train()

    loss_append, acc_append = [], []

    train_loss, correct, total = 0, 0, 0
    for _, batch in enumerate(train_dataloader):
        inputs, labels = batch
        inputs = inputs.to(device)
        labels = labels.to(device)

        optim.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optim.step()

        train_loss += loss.item() * labels.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_train_loss = train_loss / total
    epoch_train_acc = 100 * correct / total

    loss_append.append(epoch_train_loss)
    acc_append.append(epoch_train_acc)

    return epoch_train_loss, epoch_train_acc


def eval(model, criterion, eval_dataloader):
    model.to(device)
    model.eval()

    all_preds, true_labels = [], []
    total_loss, total = 0, 0
    with torch.no_grad():
        for _, batch in enumerate(eval_dataloader):
            inputs, labels = batch
            inputs, labels = inputs.to(device), labels.to(device)

            logits = model(inputs)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            total += labels.size(0)

            all_preds.extend(preds)
            true_labels.extend(labels.cpu().numpy())

    return total_loss / total, all_preds, true_labels
