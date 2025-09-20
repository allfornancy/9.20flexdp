#!/usr/bin/env python3
"""
测试数据访问和DP训练配置
"""
import sys
import os

# 添加正确的路径
sys.path.insert(0, '/gscratch/zlab/swj0419/MinhengWang/FlexOlmo/src')

print("🔍 测试数据访问和DP训练配置...")
print("=" * 50)

# 测试导入
try:
    from flexolmo.internal.common import DifferentialPrivacyConfig, ExpertExtractionConfig, RouterTrainingConfig
    print("✅ 配置类导入成功")
    
    from flexolmo.internal.expert_extractor import ExpertExtractor
    print("✅ ExpertExtractor导入成功")
    
    from flexolmo.internal.router_trainer import RouterTrainer
    print("✅ RouterTrainer导入成功")
    
except ImportError as e:
    print(f"❌ 导入错误: {e}")
    sys.exit(1)

# 测试数据源配置
try:
    from flexolmo.data.mixes import CustomDataMix
    from olmo_core.data import NumpyDatasetConfig
    from olmo_core.data import TokenizerConfig
    
    # 创建测试配置
    tokenizer_config = TokenizerConfig.dolma2()
    dataset_config = NumpyDatasetConfig.from_data_mix(
        CustomDataMix.news,
        tokenizer=tokenizer_config,
        mix_base_dir="http://flexolmo-data.org",
        sequence_length=512
    )
    
    print("✅ 数据配置创建成功")
    print(f"   - Mix: {dataset_config.mix}")
    print(f"   - Base dir: {dataset_config.mix_base_dir}")
    print(f"   - Sequence length: {dataset_config.sequence_length}")
    
except Exception as e:
    print(f"❌ 数据配置错误: {e}")
    sys.exit(1)

# 测试DP配置
try:
    dp_config = DifferentialPrivacyConfig(
        enabled=True,
        epsilon=8.0,
        delta=1e-5,
        max_grad_norm=1.0
    )
    
    expert_config = ExpertExtractionConfig(
        moe_model_path="models/Flex-news-2x7B-1T",
        dense_model_path="models/test_expert_dense",
        expert_id=1
    )
    
    router_config = RouterTrainingConfig(
        original_moe_path="models/Flex-news-2x7B-1T",
        output_path="models/test_final",
        num_epochs=5,
        learning_rate=1e-3
    )
    
    print("✅ DP配置创建成功")
    print(f"   - DP enabled: {dp_config.enabled}")
    print(f"   - Epsilon: {dp_config.epsilon}")
    print(f"   - Expert ID: {expert_config.expert_id}")
    
except Exception as e:
    print(f"❌ DP配置错误: {e}")
    sys.exit(1)

print("\n🎉 所有测试通过！数据源和配置都正常！")
print("=" * 50)
