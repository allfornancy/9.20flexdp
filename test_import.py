#!/usr/bin/env python3

import sys
import os

# 添加正确的路径
sys.path.insert(0, '/gscratch/zlab/swj0419/MinhengWang/FlexOlmo/src')

print("Python path:")
for p in sys.path:
    print(f"  {p}")

print("\nTesting imports...")

try:
    from flexolmo.internal.common import DifferentialPrivacyConfig, ExpertExtractionConfig, RouterTrainingConfig
    print("✅ Successfully imported config classes")
    
    from flexolmo.internal.expert_extractor import ExpertExtractor
    print("✅ Successfully imported ExpertExtractor")
    
    from flexolmo.internal.router_trainer import RouterTrainer
    print("✅ Successfully imported RouterTrainer")
    
    print("\n🎉 All imports successful!")
    
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)
