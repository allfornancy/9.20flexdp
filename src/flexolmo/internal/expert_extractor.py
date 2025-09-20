
import json
import torch
from safetensors import safe_open
from safetensors.torch import save_file
import os
from pathlib import Path
import logging
from typing import Dict, Optional, Tuple

log = logging.getLogger(__name__)

class ExpertExtractor:
    
    def __init__(self, moe_model_path: str, output_path: str, expert_id: int = 1):
        self.moe_model_path = moe_model_path
        self.output_path = output_path
        self.expert_id = expert_id
        
    def load_moe_model_safetensors(self) -> Dict[str, torch.Tensor]:
        index_file = os.path.join(self.moe_model_path, "model.safetensors.index.json")
        
        with open(index_file, 'r') as f:
            index_data = json.load(f)
        
        state_dict = {}
        loaded_files = set()
        
        for key, shard_file in index_data['weight_map'].items():
            if shard_file not in loaded_files:
                shard_path = os.path.join(self.moe_model_path, shard_file)
                log.info(f"Loading shard: {shard_file}")
                with safe_open(shard_path, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k not in state_dict:
                            state_dict[k] = f.get_tensor(k)
                loaded_files.add(shard_file)
        
        return state_dict
    
    def extract_expert_to_dense(self, moe_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        dense_state_dict = {}
        
        log.info(f"Extracting expert {self.expert_id} parameters...")
        expert_params_count = 0
        shared_params_count = 0
        skipped_params_count = 0
        
        for key, value in moe_state_dict.items():
            if f"experts.{self.expert_id}." in key:
                new_key = key.replace(f".experts.{self.expert_id}", "")
                dense_state_dict[new_key] = value
                expert_params_count += 1
                
            elif "experts" in key:
                skipped_params_count += 1
                continue
                
            elif "mlp.gate.weight" in key:
                skipped_params_count += 1
                continue
                
            else:
                dense_state_dict[key] = value
                shared_params_count += 1
        
        log.info(f"Extraction summary:")
        log.info(f"  Expert-specific params: {expert_params_count}")
        log.info(f"  Shared params: {shared_params_count}")
        log.info(f"  Skipped params: {skipped_params_count}")
        log.info(f"  Total dense model params: {len(dense_state_dict)}")
        
        return dense_state_dict
    
    def create_dense_config(self, moe_config_path: str) -> dict:
        with open(moe_config_path, 'r') as f:
            config = json.load(f)
        
        config['architectures'] = ['LlamaForCausalLM']
        config['model_type'] = 'llama'
        
        moe_keys = ['num_experts', 'num_experts_per_tok', 'router_aux_loss_coef', 
                    'output_router_logits', 'norm_topk_prob']
        for key in moe_keys:
            config.pop(key, None)
        
        return config
    
    def extract(self) -> str:
        log.info("="*60)
        log.info(f"Extracting Expert {self.expert_id} from MoE Model")
        log.info("="*60)
        
        log.info(f"Loading MoE model from {self.moe_model_path}")
        moe_state = self.load_moe_model_safetensors()
        
        log.info(f"Extracting expert {self.expert_id}")
        dense_state = self.extract_expert_to_dense(moe_state)
        
        os.makedirs(self.output_path, exist_ok=True)
        output_file = os.path.join(self.output_path, "model.safetensors")
        log.info(f"Saving dense model to {output_file}")
        save_file(dense_state, output_file)
        
        config_path = os.path.join(self.moe_model_path, "config.json")
        config = self.create_dense_config(config_path)
        output_config_path = os.path.join(self.output_path, "config.json")
        with open(output_config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        log.info("Extraction complete!")
        return self.output_path
