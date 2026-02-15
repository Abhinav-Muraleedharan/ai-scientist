"""
Figure generator — creates publication-quality plots from experiment results.
No LLM dependency. Uses matplotlib with Agg backend for headless rendering.
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

logger = logging.getLogger(__name__)

# ─── Style defaults ───────────────────────────────────────────────────────────
FONT_SIZE = 10
TITLE_SIZE = 12
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def _apply_style() -> None:
    plt.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE - 1,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    })


def generate_figures(stage_results: list[dict], output_dir: Path) -> list[dict]:
    """
    Generate figures from experiment stage results.

    Parameters
    ----------
    stage_results : list[dict]
        Each dict has keys: stage_name, results_json, success, ...
    output_dir : Path
        Directory to save figure PDFs (e.g. output_dir/figures/).

    Returns
    -------
    list[dict]
        Each dict: {filename, caption, label, description}
    """
    _apply_style()
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    figures: list[dict] = []

    # ── Per-stage figures ──────────────────────────────────────────────────
    for sr in stage_results:
        if not sr.get("success") or not sr.get("results_json"):
            continue
        rj = sr["results_json"]
        stage = sr["stage_name"]

        # Loss curves
        history = rj.get("training_history", rj.get("history", {}))
        if history:
            fig_info = _plot_loss_curves(history, stage, fig_dir)
            if fig_info:
                figures.append(fig_info)

            fig_info = _plot_accuracy_curves(history, stage, fig_dir)
            if fig_info:
                figures.append(fig_info)

    # ── Cross-stage figures ────────────────────────────────────────────────
    successful = [sr for sr in stage_results if sr.get("success") and sr.get("results_json")]
    if len(successful) >= 2:
        fig_info = _plot_cross_stage_comparison(successful, fig_dir)
        if fig_info:
            figures.append(fig_info)

        fig_info = _plot_scaling_analysis(successful, fig_dir)
        if fig_info:
            figures.append(fig_info)

    logger.info(f"Generated {len(figures)} figures in {fig_dir}")
    return figures


# ─── Per-stage plots ──────────────────────────────────────────────────────────

def _plot_loss_curves(history: dict, stage: str, fig_dir: Path) -> dict | None:
    """Plot train/test loss vs. epoch."""
    try:
        train_loss = history.get("train_loss", history.get("loss", []))
        test_loss = history.get("test_loss", history.get("val_loss", []))

        if not train_loss and not test_loss:
            return None

        fig, ax = plt.subplots(figsize=(5, 3.5))
        epochs = range(1, len(train_loss or test_loss) + 1)

        if train_loss:
            ax.plot(epochs[:len(train_loss)], train_loss, label="Train Loss", color=COLORS[0])
        if test_loss:
            ax.plot(epochs[:len(test_loss)], test_loss, label="Test Loss", color=COLORS[1], linestyle="--")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Loss Curves — {stage}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

        fname = f"loss_curves_{stage}.pdf"
        fig.savefig(fig_dir / fname)
        plt.close(fig)

        return {
            "filename": fname,
            "caption": f"Training and test loss over epochs for the {stage} stage.",
            "label": f"fig:loss_{stage}",
            "description": f"Loss curves for {stage} stage",
        }
    except Exception as e:
        logger.warning(f"Failed to plot loss curves for {stage}: {e}")
        return None


def _plot_accuracy_curves(history: dict, stage: str, fig_dir: Path) -> dict | None:
    """Plot train/test accuracy vs. epoch."""
    try:
        train_acc = history.get("train_accuracy", history.get("train_acc", []))
        test_acc = history.get("test_accuracy", history.get("val_accuracy",
                   history.get("val_acc", history.get("accuracy", []))))

        if not train_acc and not test_acc:
            return None

        fig, ax = plt.subplots(figsize=(5, 3.5))
        epochs = range(1, len(train_acc or test_acc) + 1)

        if train_acc:
            ax.plot(epochs[:len(train_acc)], train_acc, label="Train Accuracy", color=COLORS[0])
        if test_acc:
            ax.plot(epochs[:len(test_acc)], test_acc, label="Test Accuracy", color=COLORS[1], linestyle="--")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Accuracy Curves — {stage}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

        fname = f"accuracy_curves_{stage}.pdf"
        fig.savefig(fig_dir / fname)
        plt.close(fig)

        return {
            "filename": fname,
            "caption": f"Training and test accuracy over epochs for the {stage} stage.",
            "label": f"fig:acc_{stage}",
            "description": f"Accuracy curves for {stage} stage",
        }
    except Exception as e:
        logger.warning(f"Failed to plot accuracy curves for {stage}: {e}")
        return None


# ─── Cross-stage plots ────────────────────────────────────────────────────────

def _plot_cross_stage_comparison(stages: list[dict], fig_dir: Path) -> dict | None:
    """Grouped bar chart comparing final metrics across stages."""
    try:
        stage_names = []
        final_loss = []
        final_acc = []

        for sr in stages:
            rj = sr["results_json"]
            stage_names.append(sr["stage_name"])

            # Extract final metrics (try multiple common key patterns)
            loss = rj.get("final_test_loss", rj.get("test_loss", rj.get("final_loss")))
            acc = rj.get("final_test_accuracy", rj.get("test_accuracy", rj.get("final_accuracy")))

            # Fall back to last value in history
            if loss is None:
                history = rj.get("training_history", rj.get("history", {}))
                tl = history.get("test_loss", history.get("val_loss", []))
                loss = tl[-1] if tl else None
            if acc is None:
                history = rj.get("training_history", rj.get("history", {}))
                ta = history.get("test_accuracy", history.get("val_accuracy",
                     history.get("val_acc", [])))
                acc = ta[-1] if ta else None

            final_loss.append(loss)
            final_acc.append(acc)

        has_loss = any(v is not None for v in final_loss)
        has_acc = any(v is not None for v in final_acc)
        if not has_loss and not has_acc:
            return None

        ncols = int(has_loss) + int(has_acc)
        fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 3.5))
        if ncols == 1:
            axes = [axes]

        idx = 0
        if has_loss:
            vals = [v if v is not None else 0 for v in final_loss]
            axes[idx].bar(stage_names, vals, color=COLORS[:len(vals)])
            axes[idx].set_ylabel("Loss")
            axes[idx].set_title("Final Test Loss by Stage")
            axes[idx].grid(True, alpha=0.3, axis="y")
            idx += 1

        if has_acc:
            vals = [v if v is not None else 0 for v in final_acc]
            axes[idx].bar(stage_names, vals, color=COLORS[:len(vals)])
            axes[idx].set_ylabel("Accuracy")
            axes[idx].set_title("Final Test Accuracy by Stage")
            axes[idx].grid(True, alpha=0.3, axis="y")

        fig.tight_layout()
        fname = "cross_stage_comparison.pdf"
        fig.savefig(fig_dir / fname)
        plt.close(fig)

        return {
            "filename": fname,
            "caption": "Comparison of final metrics across scaling stages.",
            "label": "fig:cross_stage",
            "description": "Cross-stage comparison of final test metrics",
        }
    except Exception as e:
        logger.warning(f"Failed to plot cross-stage comparison: {e}")
        return None


def _plot_scaling_analysis(stages: list[dict], fig_dir: Path) -> dict | None:
    """Line plot of test accuracy/loss vs. stage progression."""
    try:
        stage_names = []
        test_losses = []
        test_accs = []

        for sr in stages:
            rj = sr["results_json"]
            stage_names.append(sr["stage_name"])

            loss = rj.get("final_test_loss", rj.get("test_loss", rj.get("final_loss")))
            acc = rj.get("final_test_accuracy", rj.get("test_accuracy", rj.get("final_accuracy")))

            if loss is None:
                history = rj.get("training_history", rj.get("history", {}))
                tl = history.get("test_loss", history.get("val_loss", []))
                loss = tl[-1] if tl else None
            if acc is None:
                history = rj.get("training_history", rj.get("history", {}))
                ta = history.get("test_accuracy", history.get("val_accuracy",
                     history.get("val_acc", [])))
                acc = ta[-1] if ta else None

            test_losses.append(loss)
            test_accs.append(acc)

        has_loss = any(v is not None for v in test_losses)
        has_acc = any(v is not None for v in test_accs)
        if not has_loss and not has_acc:
            return None

        ncols = int(has_loss) + int(has_acc)
        fig, axes = plt.subplots(1, ncols, figsize=(4.5 * ncols, 3.5))
        if ncols == 1:
            axes = [axes]

        x = range(len(stage_names))
        idx = 0
        if has_loss:
            vals = [v if v is not None else float("nan") for v in test_losses]
            axes[idx].plot(x, vals, "o-", color=COLORS[0], linewidth=2, markersize=8)
            axes[idx].set_xticks(list(x))
            axes[idx].set_xticklabels(stage_names)
            axes[idx].set_ylabel("Test Loss")
            axes[idx].set_title("Test Loss vs. Stage")
            axes[idx].grid(True, alpha=0.3)
            idx += 1

        if has_acc:
            vals = [v if v is not None else float("nan") for v in test_accs]
            axes[idx].plot(x, vals, "s-", color=COLORS[2], linewidth=2, markersize=8)
            axes[idx].set_xticks(list(x))
            axes[idx].set_xticklabels(stage_names)
            axes[idx].set_ylabel("Test Accuracy")
            axes[idx].set_title("Test Accuracy vs. Stage")
            axes[idx].grid(True, alpha=0.3)

        fig.tight_layout()
        fname = "scaling_analysis.pdf"
        fig.savefig(fig_dir / fname)
        plt.close(fig)

        return {
            "filename": fname,
            "caption": "Scaling analysis showing test metrics progression across stages.",
            "label": "fig:scaling",
            "description": "Test accuracy and loss vs. stage progression",
        }
    except Exception as e:
        logger.warning(f"Failed to plot scaling analysis: {e}")
        return None
