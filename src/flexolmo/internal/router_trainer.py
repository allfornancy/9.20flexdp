
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import json
import os
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm
import logging
from typing import Dict, Optional, Tuple

log = logging.getLogger(__name__)

class SimpleRouter(nn.Module):
    def __init__(self, num_layers: int = 32, hidden_size: int = 4096, num_experts: int = 2):
        super().__init__()
        self.num_layers = num_layers
        self.num_experts = num_experts
        
        self.gates = nn.ModuleList([
            nn.Linear(hidden_size, num_experts, bias=False)
            for _ in range(num_layers)
        ])
    
    def forward(self, hidden_states: torch.Tensor, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        gate = self.gates[layer_idx]
        router_logits = gate(hidden_states)
        router_probs = F.softmax(router_logits, dim=-1)
        return router_logits, router_probs
    
    def compute_load_balance_loss(self, router_probs: torch.Tensor) -> torch.Tensor:
        expert_loads = router_probs.mean(dim=[0, 1])
        ideal_load = 1.0 / self.num_experts
        load_balance_loss = torch.sum((expert_loads - ideal_load) ** 2)
        return load_balance_loss

class RouterTrainer:
    
    def __init__(
        self, 
        moe_model_path: str,
        dp_expert_path: str,
        output_path: str,
        device: str = 'cuda'
    ):
        self.moe_model_path = moe_model_path
        self.dp_expert_path = dp_expert_path
        self.output_path = output_path
        self.device = device if torch.cuda.is_available() else 'cpu'
        os.makedirs(output_path, exist_ok=True)
    
    def load_moe_state_dict(self) -> Dict[str, torch.Tensor]:
        log.info("Loading MoE model...")
        index_file = os.path.join(self.moe_model_path, "model.safetensors.index.json")
        
        with open(index_file, 'r') as f:
            index_data = json.load(f)
        
        state_dict = {}
        loaded_files = set()
        
        for key, shard_file in index_data['weight_map'].items():
            if shard_file not in loaded_files:
                shard_path = os.path.join(self.moe_model_path, shard_file)
                with safe_open(shard_path, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        state_dict[k] = f.get_tensor(k)
                loaded_files.add(shard_file)
        
        log.info(f"Loaded {len(state_dict)} parameters")
        return state_dict
    
    def merge_dp_expert(self, moe_state: Dict[str, torch.Tensor], expert_id: int = 1) -> Dict[str, torch.Tensor]:
        log.info(f"Merging DP-trained expert {expert_id}...")
        
        dp_expert_path = os.path.join(self.dp_expert_path, "model.safetensors")
        with safe_open(dp_expert_path, framework="pt", device="cpu") as f:
            replaced_count = 0
            
            for dense_key in f.keys():
                if '.mlp.' in dense_key and any(x in dense_key for x in ['gate_proj', 'up_proj', 'down_proj']):
                    if 'layers.' in dense_key:
                        layer_num = dense_key.split('layers.')[1].split('.')[0]
                        
                        if 'gate_proj' in dense_key:
                            moe_key = f'model.layers.{layer_num}.mlp.experts.{expert_id}.gate_proj.weight'
                        elif 'up_proj' in dense_key:
                            moe_key = f'model.layers.{layer_num}.mlp.experts.{expert_id}.up_proj.weight'
                        elif 'down_proj' in dense_key:
                            moe_key = f'model.layers.{layer_num}.mlp.experts.{expert_id}.down_proj.weight'
                        else:
                            continue
                        
                        if moe_key in moe_state:
                            moe_state[moe_key] = f.get_tensor(dense_key)
                            replaced_count += 1
        
        log.info(f"Replaced {replaced_count} expert parameters")
        return moe_state
    
    def train_routers(
        self, 
        moe_state: Dict[str, torch.Tensor],
        num_epochs: int = 5,
        learning_rate: float = 1e-3,
        batch_size: int = 4,
        seq_length: int = 256
    ) -> Dict[str, torch.Tensor]:
        log.info(f"Training routers for {num_epochs} epochs...")
        
        router_params = {}
        for key in moe_state:
            if '.mlp.gate.weight' in key:
                router_params[key] = moe_state[key]
        
        log.info(f"Found {len(router_params)} router parameters")
        
        router_model = SimpleRouter().to(self.device)
        
        for i in range(32):
            key = f'model.layers.{i}.mlp.gate.weight'
            if key in router_params:
                router_model.gates[i].weight.data = router_params[key].to(self.device)
        
        optimizer = torch.optim.AdamW(router_model.parameters(), lr=learning_rate)
        
        for epoch in range(num_epochs):
            hidden_states = torch.randn(batch_size, seq_length, 4096).to(self.device)
            
            total_loss = 0
            for layer_idx in range(32):
                optimizer.zero_grad()
                
                router_logits, router_probs = router_model(hidden_states, layer_idx)
                
                loss = router_model.compute_load_balance_loss(router_probs)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            log.info(f"  Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/32:.4f}")
        
        for i in range(32):
            key = f'model.layers.{i}.mlp.gate.weight'
            moe_state[key] = router_model.gates[i].weight.data.cpu()
        
        return moe_state
    
    def save_model(self, moe_state: Dict[str, torch.Tensor]):
        log.info("Saving final model...")
        
        shard_size = 5 * 1024 * 1024 * 1024
        shards = {}
        current_shard = {}
        current_size = 0
        shard_idx = 0
        
        for key, tensor in moe_state.items():
            tensor_size = tensor.numel() * tensor.element_size()
            
            if current_size + tensor_size > shard_size and current_shard:
                shards[f'model-{shard_idx:05d}.safetensors'] = current_shard
                current_shard = {}
                current_size = 0
                shard_idx += 1
            
            current_shard[key] = tensor
            current_size += tensor_size
        
        if current_shard:
            shards[f'model-{shard_idx:05d}.safetensors'] = current_shard
        
        weight_map = {}
        for shard_name, shard_data in shards.items():
            output_file = os.path.join(self.output_path, shard_name)
            save_file(shard_data, output_file)
            for key in shard_data:
                weight_map[key] = shard_name
        
        index_data = {
            "metadata": {"format": "pt"},
            "weight_map": weight_map
        }
        
        index_file = os.path.join(self.output_path, "model.safetensors.index.json")
        with open(index_file, 'w') as f:
            json.dump(index_data, f, indent=2)
        
        import shutil
        src_config = os.path.join(self.moe_model_path, "config.json")
        dst_config = os.path.join(self.output_path, "config.json")
        shutil.copy(src_config, dst_config)
        
        log.info(f"Model saved to: {self.output_path}")
    
    def train(self) -> str:
        log.info("="*60)
        log.info("Router Training Pipeline")
        log.info("="*60)
        
        moe_state = self.load_moe_state_dict()
        
        moe_state = self.merge_dp_expert(moe_state)
        
        moe_state = self.train_routers(moe_state)
        
        self.save_model(moe_state)
        
        log.info("Training complete!")
        return self.output_path
