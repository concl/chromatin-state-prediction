"""Train Genentech 18-State Enformer with gReLU and PyTorch Lightning.

Faithfully reproduces Genentech's training procedure from 2_model.ipynb:
- Model: EnformerPretrainedModel (1 transformer block, 18-class ConvHead).
- Pretrained weights loaded from Genentech/enformer-model (human_state_dict.h5).
- Loss: CrossEntropyLoss with inverse-frequency class weights (1 / (class_prop * 10)).
- Activation: Softmax(dim=1).
- Optimizer: Adam (lr=1e-4).
- Framework: gReLU LightningModel + PyTorch Lightning Trainer.
- Model selection: PyTorch Lightning ModelCheckpoint monitoring validation loss.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

# Add experiment root to path
_SRC_DIR = Path(__file__).resolve().parent
_EXP_DIR = _SRC_DIR.parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from src.dataset import (
    STATE_NAMES,
    Genentech18StateDataset,
    compute_genentech_class_weights,
)
from src.model import build_genentech_lightning_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train_genentech")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Genentech Enformer 18-State Classifier")
    parser.add_argument("--config", type=str, default=str(_EXP_DIR / "config" / "config.json"),
                        help="Path to configuration JSON")
    parser.add_argument("--tag", type=str, default="IHECRE00000001",
                        help="Cell type tag (e.g. IHECRE00000001)")
    parser.add_argument("--train_data", type=str, default=None,
                        help="Directory containing training parquet shards")
    parser.add_argument("--val_data", type=str, default=None,
                        help="Directory containing validation parquet shards")
    parser.add_argument("--checkpoint_dir", type=str, default=str(_EXP_DIR / "checkpoints"),
                        help="Directory to save model checkpoints")
    parser.add_argument("--logs_dir", type=str, default=str(_EXP_DIR / "logs"),
                        help="Directory to save training logs")
    parser.add_argument("--metadata_dir", type=str, default=str(_EXP_DIR / "metadata"),
                        help="Directory to save training metadata")
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="Maximum training epochs (default from config: 10)")
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate (default from config: 1e-4)")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size per GPU (default: 1)")
    parser.add_argument("--accumulate_grad_batches", type=int, default=None,
                        help="Gradient accumulation batches (default: 10)")
    parser.add_argument("--devices", type=int, default=None,
                        help="Number of GPU devices (default: 1)")
    parser.add_argument("--precision", type=str, default=None,
                        help="Precision setting (default: 16-mixed)")
    parser.add_argument("--num_workers", type=int, default=None,
                        help="DataLoader worker processes (default: 4)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--fast_dev_run", action="store_true",
                        help="Run 1 train and 1 val batch for debugging")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load configuration
    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = json.load(f)

    # Set seed
    seed = args.seed or config["train_params"].get("seed", 42)
    pl.seed_everything(seed, workers=True)

    # Override parameters from CLI if supplied
    if args.tag:
        config["cell_type_tag"] = args.tag
    if args.max_epochs is not None:
        config["train_params"]["max_epochs"] = args.max_epochs
    if args.lr is not None:
        config["train_params"]["lr"] = args.lr
    if args.batch_size is not None:
        config["train_params"]["batch_size"] = args.batch_size
    if args.accumulate_grad_batches is not None:
        config["train_params"]["accumulate_grad_batches"] = args.accumulate_grad_batches
    if args.devices is not None:
        config["train_params"]["devices"] = args.devices
    if args.precision is not None:
        config["train_params"]["precision"] = args.precision
    if args.num_workers is not None:
        config["train_params"]["num_workers"] = args.num_workers

    tag = config["cell_type_tag"]
    train_params = config["train_params"]
    model_params = config["model_params"]
    data_params = config["data_params"]

    # Resolve shard directories
    train_dir = Path(args.train_data or data_params.get("train_shards_stratified") or data_params["train_shards"])
    # If tag differs from default, update path accordingly
    if tag not in str(train_dir):
        train_dir = Path(str(train_dir).replace("IHECRE00000001", tag))
    if not train_dir.exists() and "train_shards" in data_params:
        train_dir = Path(str(data_params["train_shards"]).replace("IHECRE00000001", tag))

    val_dir = Path(args.val_data or data_params["valid_shards"])
    if tag not in str(val_dir):
        val_dir = Path(str(val_dir).replace("IHECRE00000001", tag))

    logger.info("=" * 78)
    logger.info("Genentech Original Method 18-State Training")
    logger.info(f"Cell Tag           : {tag}")
    logger.info(f"Train Shards       : {train_dir}")
    logger.info(f"Validation Shards  : {val_dir}")
    logger.info(f"Max Epochs         : {train_params['max_epochs']}")
    logger.info(f"Learning Rate      : {train_params['lr']}")
    logger.info(f"Batch Size (per GPU): {train_params['batch_size']}")
    logger.info(f"Grad Accumulation  : {train_params['accumulate_grad_batches']}")
    logger.info(f"Precision          : {train_params['precision']}")
    logger.info("=" * 78)

    # Output directories
    ckpt_dir = Path(args.checkpoint_dir)
    logs_dir = Path(args.logs_dir)
    meta_dir = Path(args.metadata_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compute Genentech class weights: 1 / (class_prop * 10)
    crop_len = model_params.get("crop_len", 320)
    weight_method = train_params.get("class_weight_method", "genentech")
    class_weights = compute_genentech_class_weights(
        train_dir,
        num_classes=config["num_classes"],
        crop_len=crop_len,
        method=weight_method,
    )
    logger.info(f"Class weights ({weight_method}):\n{class_weights}")

    # 2. Build model with pretrained backbone and weight audit
    pl_model, audit_report = build_genentech_lightning_model(
        config=config,
        class_weights=class_weights,
        save_reports=True,
        output_dir=_EXP_DIR,
    )
    logger.info(f"Model instantiated with {audit_report['total_parameters']:,} parameters "
                f"({audit_report['pretrained_trunk_percent']}% pretrained from {audit_report['source_repo']}).")

    # 3. Create datasets
    train_dataset = Genentech18StateDataset(
        data_dir=train_dir,
        crop_len=crop_len,
        seq_len=data_params["seq_len"],
        num_classes=config["num_classes"],
        in_memory=False,
    )
    val_dataset = Genentech18StateDataset(
        data_dir=val_dir,
        crop_len=crop_len,
        seq_len=data_params["seq_len"],
        num_classes=config["num_classes"],
        in_memory=False,
    )
    logger.info(f"Train samples: {len(train_dataset):,}, Validation samples: {len(val_dataset):,}")

    # 4. Create DataLoaders
    num_workers = train_params.get("num_workers", 4)
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_params["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_params["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # 5. Set up PyTorch Lightning Callbacks and Logger
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        verbose=True,
    )

    csv_logger = CSVLogger(
        save_dir=str(logs_dir),
        name="training_csv",
    )

    # Hardware settings
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    devices = min(train_params["devices"], torch.cuda.device_count()) if accelerator == "gpu" else 1

    trainer = pl.Trainer(
        max_epochs=train_params["max_epochs"],
        accelerator=accelerator,
        devices=devices,
        precision=train_params["precision"] if accelerator == "gpu" else "32",
        accumulate_grad_batches=train_params["accumulate_grad_batches"],
        callbacks=[checkpoint_callback],
        logger=csv_logger,
        default_root_dir=str(_EXP_DIR),
        fast_dev_run=args.fast_dev_run,
        log_every_n_steps=50,
    )

    # 6. Record full training configuration metadata before training
    training_metadata = {
        "start_time": datetime.datetime.now().isoformat(),
        "cell_type_tag": tag,
        "config": config,
        "class_weights": class_weights.tolist(),
        "class_weight_method": weight_method,
        "audit_report": audit_report,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "hardware": {
            "accelerator": accelerator,
            "devices": devices,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        },
    }
    with open(meta_dir / "training_configuration.json", "w") as f:
        json.dump(training_metadata, f, indent=2)

    # 7. Execute training
    logger.info("Beginning Trainer.fit ...")
    start_time = datetime.datetime.now()
    trainer.fit(
        model=pl_model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )
    duration = datetime.datetime.now() - start_time
    logger.info(f"Training completed in {duration}. Best checkpoint: {checkpoint_callback.best_model_path}")

    # Ensure standardized symlinks/copies best.ckpt and last.ckpt exist
    if checkpoint_callback.best_model_path and Path(checkpoint_callback.best_model_path).exists():
        target_best = ckpt_dir / "best.ckpt"
        if Path(checkpoint_callback.best_model_path).resolve() != target_best.resolve():
            import shutil
            shutil.copy2(checkpoint_callback.best_model_path, target_best)
            logger.info(f"Copied best model to {target_best}")

    if checkpoint_callback.last_model_path and Path(checkpoint_callback.last_model_path).exists():
        target_last = ckpt_dir / "last.ckpt"
        if Path(checkpoint_callback.last_model_path).resolve() != target_last.resolve():
            import shutil
            shutil.copy2(checkpoint_callback.last_model_path, target_last)
            logger.info(f"Copied last model to {target_last}")

    # 8. Update configuration metadata with results
    training_metadata["completion_time"] = datetime.datetime.now().isoformat()
    training_metadata["duration_seconds"] = duration.total_seconds()
    training_metadata["best_model_path"] = checkpoint_callback.best_model_path
    training_metadata["best_model_score"] = float(checkpoint_callback.best_model_score) if checkpoint_callback.best_model_score else None
    training_metadata["last_model_path"] = checkpoint_callback.last_model_path

    with open(meta_dir / "training_configuration.json", "w") as f:
        json.dump(training_metadata, f, indent=2)

    logger.info(f"Saved complete training metadata to {meta_dir / 'training_configuration.json'}")


if __name__ == "__main__":
    main()
