
set -e

echo "=========================================="
echo "FlexOLMo DP Training Pipeline"
echo "=========================================="

export PATH="${PWD}/src:$PATH"
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 限制OpenBLAS线程数，避免资源限制
# 可以根据系统资源调整，建议4-8个线程
export OPENBLAS_NUM_THREADS=6
export MKL_NUM_THREADS=6
export OMP_NUM_THREADS=6

# 确保在正确的目录中运行
cd /gscratch/zlab/swj0419/MinhengWang/FlexOlmo

RUN_NAME="flexolmo-dp-integrated-$(date +%Y%m%d-%H%M%S)"
BATCH_SIZE=32  # 32个序列，每个512 tokens
SEQ_LENGTH=512

echo "Configuration:"
echo "  Run name: $RUN_NAME"
echo "  Batch size: $BATCH_SIZE"
echo "  Sequence length: $SEQ_LENGTH"
echo "  Working directory: $(pwd)"
echo "  Python path: $PYTHONPATH"
echo ""

# 测试导入
echo "Testing imports..."
python test_import.py
if [ $? -ne 0 ]; then
    echo "❌ Import test failed!"
    exit 1
fi
echo "✅ Import test passed!"

# 测试数据源访问
echo "Testing data source access..."
curl -I http://flexolmo-data.org/preprocessed/dclm/baseline_type_classified/news_article/allenai/dolma2-tokenizer/0000/part-000-00000.npy > /dev/null 2>&1
if [ $? -eq 0 ]; then
    echo "✅ Data source accessible!"
else
    echo "❌ Data source not accessible!"
    exit 1
fi
echo ""

torchrun \
    --standalone \
    --nproc-per-node=2 \
    /gscratch/zlab/swj0419/MinhengWang/FlexOlmo/src/scripts/train/OLMo2-7B-DP-integrated.py \
    $RUN_NAME \
    --data_loader.global_batch_size=$BATCH_SIZE \
    --dataset.sequence_length=$SEQ_LENGTH \
    --dp.enabled=true \
    --dp.epsilon=8.0 \
    --dp.delta=1e-5 \
    --dp.max_grad_norm=1.0 \
    --expert_extraction.moe_model_path=models/Flex-news-2x7B-1T \
    --expert_extraction.dense_model_path=models/expert_dense_${RUN_NAME} \
    --expert_extraction.expert_id=1 \
    --router_training.original_moe_path=models/Flex-news-2x7B-1T \
    --router_training.output_path=models/final_${RUN_NAME} \
    --router_training.num_epochs=5 \
    2>&1 | tee logs/dp_pipeline_${RUN_NAME}.log

echo ""
echo "=========================================="
echo "Pipeline completed!"
echo "Final model saved to: models/final_${RUN_NAME}"
echo "Log file: logs/dp_pipeline_${RUN_NAME}.log"
echo "=========================================="