
import logging
import sys
from pathlib import Path

# 确保Python能找到flexolmo模块
sys.path.insert(0, '/gscratch/zlab/swj0419/MinhengWang/FlexOlmo/src')

from olmo_core.nn.transformer import TransformerConfig
from olmo_core.optim import AdamWConfig, CosWithWarmup
from olmo_core.train import Duration, prepare_training_environment, teardown_training_environment
from rich import print

from flexolmo.internal.common import (
    CommonComponents,
    ExperimentConfig,
    DifferentialPrivacyConfig,
    ExpertExtractionConfig,
    RouterTrainingConfig,
    build_experiment_config,
    get_root_dir,
    is_dry_run,
    print_model_params,
)
from flexolmo.internal.train_utils import train

log = logging.getLogger(__name__)

SEQUENCE_LENGTH = 512

def build_model_config(common: CommonComponents):
    return TransformerConfig.olmo2_7B(
        vocab_size=common.tokenizer.padded_vocab_size()
    )

def build_train_module_config(common: CommonComponents):
    from olmo_core.train.train_module import TransformerTrainModuleConfig
    
    return TransformerTrainModuleConfig(
        rank_microbatch_size=16 * 512,  # 每个进程处理16个序列，每个512 tokens = 8192 tokens
        max_sequence_length=common.dataset.effective_sequence_length,
        optim=AdamWConfig(
            lr=9e-4,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            fused=False,
        ),
        compile_model=False,
        dp_config=None,
        z_loss_multiplier=1e-5,
        max_grad_norm=1.0,
        scheduler=CosWithWarmup(warmup_steps=2000),
    )

def build_dataset_config(common: CommonComponents):
    from flexolmo.data.mixes import CustomDataMix
    
    dataset_config = common.dataset
    dataset_config.mix = CustomDataMix.proxy_news
    # 使用本地数据源，调整路径匹配proxy_news配置
    dataset_config.mix_base_dir = "/gscratch/zlab/swj0419/MinhengWang/DP_FlexOLMo_Test/FlexOLMo/data"
    return dataset_config

def build_trainer_config(common: CommonComponents):
    trainer_config = common.trainer
    trainer_config.max_duration = Duration.tokens(50_000_000_000)
    return trainer_config

def main():
    print(sys.argv)
    
    if len(sys.argv) < 2:
        print(f"Usage: torchrun [OPTS..] {sys.argv[0]} [dry_run] run_name [OVERRIDES...]")
        sys.exit(1)
    
    dry_run = is_dry_run(sys.argv)
    
    if dry_run:
        _, run_name, *overrides = sys.argv[1:]
    else:
        run_name, *overrides = sys.argv[1:]
        prepare_training_environment()
    
    try:
        config = build_experiment_config(
            run_name,
            overrides,
            root_dir=get_root_dir(),
            sequence_length=SEQUENCE_LENGTH,
            global_batch_size=32 * SEQUENCE_LENGTH,  # 32*512=16384，能被2个进程和512整除
            include_default_evals=True,
            freeze_embeddings=False,
            model_config_builder=build_model_config,
            dataset_config_builder=build_dataset_config,
            trainer_config_builder=build_trainer_config,
            train_module_config_builder=build_train_module_config,
        )
        
        config.dp = DifferentialPrivacyConfig(
            enabled=True,
            epsilon=8.0,
            delta=1e-5,
            max_grad_norm=1.0
        )
        
        config.expert_extraction = ExpertExtractionConfig(
            moe_model_path="models/Flex-news-2x7B-1T",
            dense_model_path="models/news_expert_dense_auto",
            expert_id=1
        )
        
        config.router_training = RouterTrainingConfig(
            original_moe_path="models/Flex-news-2x7B-1T",
            output_path="models/FlexOLMo-DP-Final",
            num_epochs=5,
            learning_rate=1e-3
        )
        
        print(config)
        print_model_params(config)
        
        if dry_run:
            sys.exit(0)
        
        train(config)
        
    finally:
        teardown_training_environment()

if __name__ == "__main__":
    main()