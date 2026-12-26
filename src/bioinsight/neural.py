"""A small PyTorch network behind the scikit-learn interface.

PyTorch is optional. Only this module imports it, so the API and dashboard images stay small.
"""

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from torch import nn


class TorchMLP(ClassifierMixin, BaseEstimator):
    """One hidden layer, dropout, weight decay and early stopping.

    The network is deliberately small. With about 1,000 samples and 2,000 genes, a larger
    one memorises the training set.
    """

    def __init__(self, hidden=64, dropout=0.5, lr=1e-3, weight_decay=1e-2, batch_size=64,
                 max_epochs=200, patience=15, random_state=0):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        # Early stopping needs its own validation split, carved out of the training data.
        X_train, X_val, y_train, y_val = train_test_split(
            X, encoded, test_size=0.15, stratify=encoded, random_state=self.random_state
        )
        X_train, X_val = torch.from_numpy(X_train), torch.from_numpy(X_val)
        y_train, y_val = torch.from_numpy(y_train), torch.from_numpy(y_val)

        generator = torch.Generator().manual_seed(self.random_state)
        with torch.random.fork_rng():
            torch.manual_seed(self.random_state)
            self.network_ = nn.Sequential(
                nn.Linear(X.shape[1], self.hidden),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, len(self.classes_)),
            )
            optimiser = torch.optim.AdamW(
                self.network_.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            loss_function = nn.CrossEntropyLoss()
            best_loss, best_state, stale = np.inf, None, 0
            for _ in range(self.max_epochs):
                self.network_.train()
                order = torch.randperm(len(X_train), generator=generator)
                for batch in order.split(self.batch_size):
                    optimiser.zero_grad()
                    loss_function(self.network_(X_train[batch]), y_train[batch]).backward()
                    optimiser.step()
                self.network_.eval()
                with torch.no_grad():
                    val_loss = loss_function(self.network_(X_val), y_val).item()
                if val_loss < best_loss:
                    best_loss, stale = val_loss, 0
                    best_state = copy.deepcopy(self.network_.state_dict())
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
        self.network_.load_state_dict(best_state)
        self.network_.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            logits = self.network_(torch.from_numpy(np.asarray(X, dtype=np.float32)))
            return torch.softmax(logits, dim=1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
