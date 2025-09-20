#!/usr/bin/env python3
"""
使用真实新闻数据训练Router
完整的Pipeline实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import json
import os
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer

class NewsTokenDataset(Dataset):
    """新闻token数据集"""
    def __init__(self, data_path, seq_length=512, max_samples=1000):
        self.seq_length = seq_length
        
        print(f"加载数据...")
        with open(data_path, 'rb') as f:
            f.seek(0, 2)
            file_size = f.tell()
            f.seek(0)
            num_ints = file_size // 4
            self.tokens = np.fromfile(f, dtype=np.int32, count=min(num_ints, max_samples * seq_length))
        
        self.num_samples = min(len(self.tokens) // seq_length, max_samples)
        print(f"数据集包含 {self.num_samples} 个样本")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        start = idx * self.seq_length
        input_ids = torch.tensor(self.tokens[start:start+self.seq_length], dtype=torch.long)
        return {'input_ids': input_ids}

class SimpleMoEModel(nn.Module):
    """简化的MoE模型，用于Router训练"""
    def __init__(self, config_path="models/Flex-news-2x7B-1T/config.json"):
        super().__init__()
        
        # 加载配置
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.num_layers = config['num_hidden_layers']  # 32
        self.hidden_size = config['hidden_size']  # 4096
        self.num_experts = config['num_experts']  # 2
        self.vocab_size = config['vocab_size']
        
        print(f"模型配置: {self.num_layers}层, {self.num_experts}专家")
        
        # 创建嵌入层（简化版）
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        
        # 创建所有层的Router
        self.routers = nn.ModuleList([
            nn.Linear(self.hidden_size, self.num_experts, bias=False)
            for _ in range(self.num_layers)
        ])
        
    def forward(self, input_ids):
        # 获取嵌入
        hidden_states = self.embed_tokens(input_ids)
        
        # 收集所有层的router输出
        all_router_logits = []
        all_router_probs = []
        
        for layer_idx in range(self.num_layers):
            router_logits = self.routers[layer_idx](hidden_states)
            router_probs = F.softmax(router_logits, dim=-1)
            
            all_router_logits.append(router_logits)
            all_router_probs.append(router_probs)
        
        return all_router_logits, all_router_probs
    
    def compute_router_loss(self, router_probs_list):
        """计算Router的负载均衡损失"""
        total_loss = 0
        
        for router_probs in router_probs_list:
            # 计算每个专家的平均负载
            expert_loads = router_probs.mean(dim=[0, 1])  # [num_experts]
            
            # 理想负载
            ideal_load = 1.0 / self.num_experts
            
            # 均衡损失
            balance_loss = torch.sum((expert_loads - ideal_load) ** 2)
            
            # 熵损失（鼓励确定性）
            entropy = -torch.sum(router_probs * torch.log(router_probs + 1e-10), dim=-1)
            entropy_loss = entropy.mean()
            
            # 组合损失
            layer_loss = balance_loss + 0.01 * entropy_loss
            total_loss += layer_loss
        
        return total_loss / len(router_probs_list)

def train_router_on_real_data(
    moe_model_path="models/Flex-news-2x7B-1T",
    dp_expert_path="models/news_expert_dense_7B_v2",
    data_path="/gscratch/zlab/swj0419/MinhengWang/DP_FlexOLMo_Test/FlexOLMo/data/news_proxy/part-000-00000.npy",
    output_path="models/FlexOLMo-DP-RouterTrained-RealData",
    num_epochs=3,
    batch_size=8,
    lr=5e-4
):
    """主训练函数"""
    print("="*60)
    print("Router训练 - 使用真实数据")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 1. 创建数据集
    print("\n1. 准备数据集")
    dataset = NewsTokenDataset(data_path, seq_length=256, max_samples=500)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 2. 创建模型
    print("\n2. 初始化模型")
    model = SimpleMoEModel(config_path=f"{moe_model_path}/config.json").to(device)
    
    # 3. 加载现有的router权重
    print("\n3. 加载现有router权重")
    index_file = f"{moe_model_path}/model.safetensors.index.json"
    with open(index_file, 'r') as f:
        index_data = json.load(f)
    
    # 加载router参数
    loaded_routers = 0
    for key, shard_file in index_data['weight_map'].items():
        if '.mlp.gate.weight' in key:
            layer_idx = int(key.split('.layers.')[1].split('.')[0])
            shard_path = f"{moe_model_path}/{shard_file}"
            
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                if key in f.keys():
                    weight = f.get_tensor(key)
                    model.routers[layer_idx].weight.data = weight.to(device)
                    loaded_routers += 1
    
    print(f"加载了 {loaded_routers} 个router权重")
    
    # 4. 设置优化器
    optimizer = torch.optim.AdamW(model.routers.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # 5. 训练循环
    print(f"\n4. 开始训练 ({num_epochs} epochs)")
    model.train()
    
    for epoch in range(num_epochs):
        total_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch_idx, batch in enumerate(progress_bar):
            input_ids = batch['input_ids'].to(device)
            
            # 前向传播
            router_logits, router_probs = model(input_ids)
            
            # 计算损失
            loss = model.compute_router_loss(router_probs)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.routers.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}: 平均损失 = {avg_loss:.4f}, LR = {scheduler.get_last_lr()[0]:.6f}")
        scheduler.step()
    
    # 6. 保存训练后的router
    print("\n5. 保存模型")
    os.makedirs(output_path, exist_ok=True)
    
    # 保存router权重
    router_state = {}
    for i in range(model.num_layers):
        key = f'model.layers.{i}.mlp.gate.weight'
        router_state[key] = model.routers[i].weight.data.cpu()
    
    # 保存
    output_file = f"{output_path}/trained_routers.safetensors"
    save_file(router_state, output_file)
    print(f"Router权重保存到: {output_file}")
    
    print("\n" + "="*60)
    print("训练完成！")
    print("="*60)
    
    return router_state

if __name__ == "__main__":
    # 运行训练
    trained_routers = train_router_on_real_data(
        num_epochs=3,
        batch_size=8,
        lr=5e-4
    )
    
    print(f"\n训练了 {len(trained_routers)} 个router")
