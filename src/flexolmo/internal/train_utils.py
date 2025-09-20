import json
import logging
from fnmatch import fnmatch
from typing import Optional, cast

import torch
from olmo_core.distributed.utils import get_local_rank
from olmo_core.io import resource_path
from olmo_core.optim import AdamWConfig, CosWithWarmup
from olmo_core.train.callbacks import (
    CometCallback,
    ConfigSaverCallback,
    WandBCallback,
)
from olmo_core.utils import get_default_device, seed_all

from flexolmo.internal.common import ExperimentConfig, DifferentialPrivacyConfig
from flexolmo.internal.model_utils import *
from flexolmo.internal.expert_extractor import ExpertExtractor
from flexolmo.internal.router_trainer import RouterTrainer

log = logging.getLogger(__name__)

try:
    from opacus import PrivacyEngine
    from opacus.validators import ModuleValidator
    OPACUS_AVAILABLE = True
except ImportError:
    log.warning("Opacus not available. DP training will be disabled.")
    PrivacyEngine = None
    ModuleValidator = None
    OPACUS_AVAILABLE = False


def get_last_lr(checkpoint: str) -> float:
    train_state = torch.load(resource_path(f"{checkpoint}/train", "rank0.pt"), weights_only=False)
    last_pretrain_step: int = train_state["global_step"]
    max_pretrain_steps: int = train_state.get("max_steps", 774861)
    log.info(f"Last LR from step {last_pretrain_step:,d} of {max_pretrain_steps:,d}")

    with resource_path(checkpoint, "config.json").open() as f:
        config = json.load(f)

    try:
        base_lr = config["train_module"]["optim"]["lr"]
        scheduler_config = config["train_module"]["scheduler"]
    except KeyError:
        base_lr = config["optim"]["lr"]
        scheduler_config = config["trainer"]["callbacks"]["lr_scheduler"]["scheduler"]
    assert scheduler_config.pop("_CLASS_").split(".")[-1] == CosWithWarmup.__name__
    scheduler = CosWithWarmup(**scheduler_config)
    last_lr = float(scheduler.get_lr(base_lr, last_pretrain_step, max_pretrain_steps))
    return last_lr


def setup_differential_privacy(
    model, optimizer, data_loader, dp_config: DifferentialPrivacyConfig
):
    if not OPACUS_AVAILABLE:
        raise ImportError("Opacus is required for DP training but not available.")
    
    if not dp_config.enabled:
        return model, optimizer, data_loader, None
    
    log.info("Setting up differential privacy training...")
    log.info(f"DP parameters: ε={dp_config.epsilon}, δ={dp_config.delta}")
    
    ModuleValidator.validate(model, strict=False)
    model = ModuleValidator.fix(model)
    
    privacy_engine = PrivacyEngine()
    model, optimizer, data_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=data_loader,
        epochs=dp_config.epochs,
        target_epsilon=dp_config.epsilon,
        target_delta=dp_config.delta,
        max_grad_norm=dp_config.max_grad_norm,
    )
    
    log.info("Differential privacy setup completed.")
    return model, optimizer, data_loader, privacy_engine


def train_expert_with_dp(checkpoint: str, config: ExperimentConfig):
    log.info("Starting Expert DP Training Pipeline")
    
    if config.expert_extraction:
        log.info("Step 1: Extracting expert from MoE model")
        extractor = ExpertExtractor(
            moe_model_path=config.expert_extraction.moe_model_path,
            output_path=config.expert_extraction.dense_model_path,
            expert_id=config.expert_extraction.expert_id
        )
        dense_model_path = extractor.extract()
        checkpoint = dense_model_path
    
    log.info("Step 2: Training dense model with DP")
    
    seed_all(config.init_seed)
    device = get_default_device()
    
    model = config.model.build(init_device="meta")
    train_module = config.train_module.build(model, device=device)
    
    # 专家训练不需要从checkpoint加载，因为我们要训练新的专家
    # if checkpoint:
    #     train_module.load_checkpoint(checkpoint, load_trainer_state=False)
    
    dataset = config.dataset.build()
    data_loader = config.data_loader.build(dataset, dp_process_group=train_module.dp_process_group)
    
    if config.dp and config.dp.enabled:
        model, train_module.optimizer, data_loader, privacy_engine = setup_differential_privacy(
            model, train_module.optimizer, data_loader, config.dp
        )
    
    trainer = config.trainer.build(train_module, data_loader)
    
    trainer.fit()
    
    if config.router_training:
        log.info("Step 3: Training Router")
        router_trainer = RouterTrainer(
            moe_model_path=config.router_training.original_moe_path,
            dp_expert_path=trainer.save_folder,
            output_path=config.router_training.output_path
        )
        final_model_path = router_trainer.train()
        log.info(f"Final model saved to: {final_model_path}")
    
    log.info("Expert DP Training Pipeline Complete!")


def _train(
    config: ExperimentConfig, *, checkpoint: Optional[str] = None, use_last_lr: bool = False
):
    
    if hasattr(config, 'expert_extraction') and config.expert_extraction:
        train_expert_with_dp(checkpoint, config)
        return
    
    seed_all(config.init_seed)

    device = get_default_device()

    if use_last_lr:
        assert (
            checkpoint is not None
        ), "Checkpoint must be provided when estimating last learning rate."
        starting_lr = get_last_lr(checkpoint)
        log.info(f"Starting LR: {starting_lr}")
        assert isinstance(config.train_module.optim, AdamWConfig)
        config.train_module.optim.lr = starting_lr

    model = config.model.build(init_device="meta")
    train_module = config.train_module.build(model, device=device)

    if config.model.freeze_params:
        for name, param in model.named_parameters():
            for pattern in config.model.freeze_params:
                if fnmatch(name, pattern):
                    param.requires_grad = False
                    log.info(f"Param '{name}' will be frozen")
                    break
            else:
                log.info(f"Param '{name}' will be trainable")

    dataset = config.dataset.build()
    data_loader = config.data_loader.build(dataset, dp_process_group=train_module.dp_process_group)
    
    privacy_engine = None
    if hasattr(config, 'dp') and config.dp and config.dp.enabled:
        model, train_module.optimizer, data_loader, privacy_engine = setup_differential_privacy(
            model, train_module.optimizer, data_loader, config.dp
        )
    
    trainer = config.trainer.build(train_module, data_loader)

    config_dict = config.as_config_dict()
    cast(CometCallback, trainer.callbacks["comet"]).config = config_dict
    cast(WandBCallback, trainer.callbacks["wandb"]).config = config_dict
    cast(ConfigSaverCallback, trainer.callbacks["config_saver"]).config = config_dict

    if checkpoint is not None:
        if not trainer.maybe_load_checkpoint(trainer.save_folder):
            trainer.load_checkpoint(checkpoint, load_trainer_state=False)

        if get_local_rank() == 0:
            print("Updated config:")
            print(config)

    trainer.fit()
    
    if hasattr(config, 'dp') and config.dp and config.dp.enabled and privacy_engine:
        final_eps = privacy_engine.get_epsilon(config.dp.delta)
        log.info(f"Training completed! Final ε: {final_eps:.2f}")


def train(config: ExperimentConfig):
    _train(config)


def finetune(checkpoint: str, config: ExperimentConfig):
    _train(config, checkpoint=checkpoint, use_last_lr=False)


def anneal(checkpoint: str, config: ExperimentConfig):
    _train(config, checkpoint=checkpoint, use_last_lr=True)