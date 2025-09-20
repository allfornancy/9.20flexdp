
import unittest
import torch
import tempfile
import os
from pathlib import Path

from flexolmo.internal.expert_extractor import ExpertExtractor
from flexolmo.internal.router_trainer import RouterTrainer
from flexolmo.internal.common import DifferentialPrivacyConfig

class TestDPIntegration(unittest.TestCase):
    
    def test_expert_extraction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            moe_path = Path(tmpdir) / "moe_model"
            dense_path = Path(tmpdir) / "dense_model"
            
            os.makedirs(moe_path)
            
            extractor = ExpertExtractor(
                moe_model_path=str(moe_path),
                output_path=str(dense_path),
                expert_id=1
            )
            
            result_path = extractor.extract()
            self.assertTrue(os.path.exists(result_path))
    
    def test_router_training(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            moe_path = Path(tmpdir) / "moe"
            dp_path = Path(tmpdir) / "dp_expert"
            output_path = Path(tmpdir) / "output"
            
            trainer = RouterTrainer(
                moe_model_path=str(moe_path),
                dp_expert_path=str(dp_path),
                output_path=str(output_path),
                device='cpu'
            )
            
            result = trainer.train()
            self.assertTrue(os.path.exists(result))
    
    def test_dp_config(self):
        config = DifferentialPrivacyConfig(
            enabled=True,
            epsilon=8.0,
            delta=1e-5,
            max_grad_norm=1.0
        )
        
        self.assertTrue(config.enabled)
        self.assertEqual(config.epsilon, 8.0)
        self.assertEqual(config.delta, 1e-5)

if __name__ == '__main__':
    unittest.main()

