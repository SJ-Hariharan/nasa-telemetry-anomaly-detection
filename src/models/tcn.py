"""Lightweight Causal Dilated 1D-CNN (TCN) one-step-ahead forecaster.

Inspired by TSB-AD (NeurIPS 2024) findings that lightweight convolutional architectures match or
outperform heavy Transformers on univariate/telemetry anomaly detection at a fraction of the cost.

Strict causality: every Conv1d layer uses LEFT-only padding ``(kernel_size - 1) * dilation``, so the
output at index ``t`` depends exclusively on inputs ``<= t``.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.data.loader import VALUE_COL
from src.features.windows import forecast_windows
from src.models.lstm import InsufficientDataError, resolve_device, smooth_errors


class _CausalResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Left-only padding guarantees strict causality along the time axis (dim=-1)
        h = F.pad(x, (self.pad, 0))
        h = self.drop(self.act(self.conv(h)))
        return self.act(h + self.proj(x))


class TCNForecaster(nn.Module):
    """Stacked causal dilated residual 1D convolutions -> linear head predicting ``x_t``."""

    def __init__(
        self,
        n_features: int,
        channels: int = 32,
        kernel_size: int = 5,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.2,
    ):
        super().__init__()
        blocks = []
        in_ch = int(n_features)
        for d in dilations:
            blocks.append(_CausalResidualBlock(in_ch, int(channels), int(kernel_size), int(d), float(dropout)))
            in_ch = int(channels)
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(int(channels), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, window, n_features) -> transpose to (batch, n_features, window)
        h = self.net(x.transpose(1, 2))
        last = h[:, :, -1]  # final causal timestep summarizes past window x[t-W..t-1]
        return self.head(last).squeeze(-1)


class TCNDetector:
    name = "tcn"

    def __init__(
        self,
        window: int = 100,
        channels: int = 32,
        kernel_size: int = 5,
        dilations: list[int] | tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.2,
        batch_size: int = 128,
        epochs: int = 35,
        learning_rate: float = 1e-3,
        patience: int = 6,
        min_delta: float = 1e-6,
        max_train_windows: int = 4000,
        use_commands: bool = True,
        smoothing_span: int = 30,
        warmup_fill: int = 0,
        restore_best: bool = True,
        device: str = "cpu",
        seed: int = 42,
        **_ignored,
    ):
        self.window = int(window)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(int(d) for d in dilations)
        self.dropout = float(dropout)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.max_train_windows = int(max_train_windows)
        self.use_commands = bool(use_commands)
        self.smoothing_span = int(smoothing_span)
        self.warmup_fill = int(warmup_fill)
        self.restore_best = bool(restore_best)
        self.seed = int(seed)
        self.device_requested = device
        self.train_device: str | None = None
        self.device = resolve_device(device)
        self.model: TCNForecaster | None = None
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        self.best_epoch: int | None = None

    def _inputs(self, array: np.ndarray) -> np.ndarray:
        return array if self.use_commands else array[:, [VALUE_COL]]

    def _predict_windows(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None, "fit() or load first"
        self.model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                xb = torch.from_numpy(np.ascontiguousarray(X[i : i + 1024])).float().to(self.device)
                preds.append(self.model(xb).cpu().numpy())
        return np.concatenate(preds) if preds else np.empty(0, dtype=np.float32)

    def _loss(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((self._predict_windows(X) - y) ** 2))

    def fit(self, train_scaled: np.ndarray, split_idx: int) -> "TCNDetector":
        arr = self._inputs(train_scaled)
        if len(arr) <= self.window:
            raise InsufficientDataError(f"Series ({len(arr)}) shorter than TCN window={self.window}")
        X, y, t_idx = forecast_windows(arr, self.window)
        tr, va = t_idx < split_idx, t_idx >= split_idx
        Xtr, ytr, Xva, yva = X[tr], y[tr].astype(np.float32), X[va], y[va].astype(np.float32)
        if len(Xtr) == 0 or len(Xva) == 0:
            raise InsufficientDataError(f"Not enough data for TCN train/val windows (window={self.window}, split={split_idx})")
        if 0 < self.max_train_windows < len(Xtr):
            keep = np.linspace(0, len(Xtr) - 1, self.max_train_windows).round().astype(int)
            Xtr, ytr = Xtr[keep], ytr[keep]

        torch.manual_seed(self.seed)
        self.model = TCNForecaster(
            arr.shape[1],
            channels=self.channels,
            kernel_size=self.kernel_size,
            dilations=self.dilations,
            dropout=self.dropout,
        ).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)

        best_val, best_state, bad_epochs = np.inf, None, 0
        for epoch in range(self.epochs):
            self.model.train()
            order = torch.randperm(len(Xtr), generator=gen).numpy()
            total = 0.0
            for i in range(0, len(order), self.batch_size):
                b = order[i : i + self.batch_size]
                xb = torch.from_numpy(np.ascontiguousarray(Xtr[b])).float().to(self.device)
                yb = torch.from_numpy(ytr[b]).float().to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total += float(loss.item()) * len(b)
            val_loss = self._loss(Xva, yva)
            if not np.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite TCN validation loss at epoch {epoch}")
            self.history["train_loss"].append(total / len(order))
            self.history["val_loss"].append(val_loss)
            if val_loss < best_val - self.min_delta:
                best_val = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                bad_epochs = 0
                self.best_epoch = epoch
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        if best_state is None:
            raise RuntimeError("TCN training produced no epoch to keep")
        if self.restore_best:
            self.model.load_state_dict(best_state)
        else:
            self.best_epoch = len(self.history["val_loss"]) - 1
        self.train_device = str(next(self.model.parameters()).device)
        if self.train_device.startswith("cuda"):
            self.train_device += f" ({torch.cuda.get_device_name(next(self.model.parameters()).device)})"
        self.model.to("cpu")
        if self.train_device and self.train_device.startswith("mps") and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        self.device = "cpu"
        return self

    def predict(self, array_scaled: np.ndarray) -> np.ndarray:
        n = len(array_scaled)
        pred = np.full(n, np.nan, dtype=np.float64)
        if n <= self.window:
            return pred
        X, _, t_idx = forecast_windows(self._inputs(array_scaled), self.window)
        pred[t_idx] = self._predict_windows(X)
        return pred

    def score(self, array_scaled: np.ndarray) -> np.ndarray:
        err = np.abs(array_scaled[:, VALUE_COL].astype(np.float64) - self.predict(array_scaled))
        if self.smoothing_span <= 1 and self.warmup_fill <= 0:
            return err
        return smooth_errors(err, self.smoothing_span, self.warmup_fill)

    @property
    def warmup(self) -> int:
        return self.window

    def get_params(self) -> dict:
        return {
            "window": self.window,
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "dilations": list(self.dilations),
            "dropout": self.dropout,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "max_train_windows": self.max_train_windows,
            "use_commands": self.use_commands,
            "smoothing_span": self.smoothing_span,
            "warmup_fill": self.warmup_fill,
            "restore_best": self.restore_best,
            "seed": self.seed,
        }
