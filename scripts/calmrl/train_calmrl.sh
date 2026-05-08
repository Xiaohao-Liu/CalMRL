CUDA_SET="${CUDA_VISIBLE_DEVICES:-3,4,5,6}"
NPROC="${NPROC_PER_NODE:-4}"
# continual training from PMRL base checkpoint
BASE_PMCL_CKPT="model/weights/PMRL/base.pt"

CUDA_VISIBLE_DEVICES="${CUDA_SET}" torchrun \
--nnodes 1 \
--node_rank 0 \
--nproc_per_node "${NPROC}" \
--master_port 9834 \
./run.py \
--learning_rate 1e-5 \
--checkpointing true \
--first_eval true \
--save_best true \
--config ./config/pmrl/finetune_cfg/retrieval-audiocaps_msrvtt.json \
--pretrain_dir ./pretrain_vast \
--output_dir outputs/calmrl \
--checkpoint "${BASE_PMCL_CKPT}" \
--model_type calmrl \
--tau1 0.05 \
--tau2 0.1 \
--lambda_itm 0.1 \
--log_name calmrl \
--feature_inference false