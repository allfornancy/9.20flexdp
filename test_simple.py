#!/usr/bin/env python3
"""
简化的测试脚本，避免资源限制问题
"""
import os
import sys

# 设置环境变量，限制线程数
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'

# 添加路径
sys.path.insert(0, '/gscratch/zlab/swj0419/MinhengWang/FlexOlmo/src')

print("🔍 简化测试...")
print("=" * 30)

try:
    print("测试基本导入...")
    from flexolmo.internal.common import DifferentialPrivacyConfig
    print("✅ DifferentialPrivacyConfig 导入成功")
    
    from flexolmo.internal.expert_extractor import ExpertExtractor
    print("✅ ExpertExtractor 导入成功")
    
    from flexolmo.internal.router_trainer import RouterTrainer
    print("✅ RouterTrainer 导入成功")
    
    print("\n🎉 所有基本导入成功！")
    
except Exception as e:
    print(f"❌ 错误: {e}")
    sys.exit(1)
