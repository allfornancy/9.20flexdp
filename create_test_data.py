#!/usr/bin/env python3
"""
创建测试数据用于DP训练
"""
import numpy as np
import os
from pathlib import Path

def create_test_data():
    """创建简单的测试数据"""
    data_dir = Path("/gscratch/zlab/swj0419/MinhengWang/FlexOlmo/src/data")
    data_dir.mkdir(exist_ok=True)
    
    # 创建news数据目录
    news_dir = data_dir / "news"
    news_dir.mkdir(exist_ok=True)
    
    # 创建简单的tokenized数据
    # 假设vocab_size=100278, sequence_length=512
    vocab_size = 100278
    sequence_length = 512
    num_samples = 1000
    
    print(f"创建测试数据: {num_samples} 个样本, 序列长度 {sequence_length}")
    
    # 生成随机token数据
    tokens = np.random.randint(0, vocab_size, size=(num_samples, sequence_length), dtype=np.uint16)
    
    # 保存数据
    output_file = news_dir / "part-00000.npy"
    np.save(output_file, tokens)
    
    print(f"测试数据已保存到: {output_file}")
    print(f"数据形状: {tokens.shape}")
    print(f"数据类型: {tokens.dtype}")
    
    # 创建数据索引文件
    index_file = news_dir / "index.json"
    index_data = {
        "files": ["part-00000.npy"],
        "num_tokens": num_samples * sequence_length,
        "num_sequences": num_samples
    }
    
    import json
    with open(index_file, 'w') as f:
        json.dump(index_data, f, indent=2)
    
    print(f"索引文件已保存到: {index_file}")

if __name__ == "__main__":
    create_test_data()
