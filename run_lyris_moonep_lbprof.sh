#!/bin/bash

#SBATCH -A coreai_dlalgo_llm
#SBATCH -p gb300
#SBATCH -N 16
#SBATCH --segment=4
#SBATCH -t 00:30:00
#SBATCH --mem=0
#SBATCH --ntasks-per-node=4
#SBATCH --overcommit
#SBATCH --exclusive
#SBATCH --comment=metrics
#SBATCH --dependency=singleton
#SBATCH --job-name=coreai_dlalgo_llm-nemotron4:xren_github_fullcg_layers82_experts128_mxfp8_gbs64_mbs1_tp1_ep16_bf16rs_gtp16.4_adam_scmoe_wres_tanh_latentnorm_fp32logit_fp32dprs_quantile_vocab256k_mtp

# NCCL
export NCCL_DEBUG=WARN
export NCCL_IB_SL=1
export NCCL_IB_TIMEOUT=19
export NCCL_P2P_NET_CHUNKSIZE=2097152
export NCCL_SHM_DISABLE=1
#export NCCL_SYM_GIN_KERNELS_ENABLE=0

# PyTorch
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,graph_capture_record_stream_reuse:True"
export TORCHINDUCTOR_WORKER_START=fork
# Use the legacy ProcessGroupNCCL backend: nccl2 does not wrap coalesced collectives in an
# NCCL group, so each GTP weight all-gather launches its own kernel.
export TORCH_DIST_USE_NCCL2=0

# Transformer Engine
export NVTE_CPU_OFFLOAD_V1=1
export NVTE_CUTEDSL_FUSED_GROUPED_MLP=1
#export NVTE_FUSED_ATTN=0  # Disable cuDNN fused attention.
export NVTE_NORM_BWD_USE_CUDNN=1
export NVTE_NORM_FWD_USE_CUDNN=1
export NVTE_USE_CUTLASS_GROUPED_GEMM=0
export NVTE_USE_FAST_MATH=1
export UB_TIMEOUT=720

# Megatron
export CUDA_GRAPHS_USE_NODE_PRIORITY=1

# HybridEP
export NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=16
export NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128
export USE_MNNVL=1

# Memory allocator
export MIMALLOC_PURGE_DELAY=0

MEGATRON_LM_DIR="/lustre/fsw/coreai_dlalgo_llm/xren/my_work/nemo_megatron/megatron/xren/mlm-github/moonep_lb_prof"
PERF_OPT_DIR="/lustre/fsw/coreai_dlalgo_llm/xren/my_work/nemo_megatron/perf_optimization"
OUTPUT_ROOT="/lustre/fsw/coreai_dlalgo_llm/xren/results/nemo_megatron/megatron/nemotron4/hybrid/130b_active/gb300"
IMAGE="gitlab-master.nvidia.com/xren/nemo_megatron_perf_optimization:pytorch26.10-texrena8cdc0eb-cudnnfedev7de9d76a-hep95acda3a-arm"
#IMAGE="${PERF_OPT_DIR}/utils/container_launch/nvidia+pytorch+26.07-py3+deps+v16.sqsh"
########################################################
#### CHANGES SHOULD NOT BE NEEDED BEYOND THIS POINT ####
########################################################

DATETIME=`date +'date_%y-%m-%d_time_%H-%M-%S'`
IFS=':' read -r -a array <<< "${SLURM_JOB_NAME}"
NAME="${array[1]}"

if [ -n "${SLURM_JOB_ID:-}" ] ; then
    SCRIPT_PATH=$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}')
    ENV_LOG_FILENAME=${NAME}_${SLURM_JOB_ID}_${DATETIME}.env.log
else
    SCRIPT_PATH=$(realpath "$0")
    ENV_LOG_FILENAME=${NAME}_${DATETIME}.env.log
fi

RUN_DIR="${OUTPUT_ROOT}/${NAME}"
export MOONEP_LB_PROFILE_PATH="${RUN_DIR}/moonep_lb_profile.json"
LOGS_DIR="${RUN_DIR}/logs"
CHECKPOINT_DIR="${RUN_DIR}/checkpoints"
DATACACHE_DIR="${RUN_DIR}/../data-cache"
TENSORBOARD_DIR="${RUN_DIR}/tensorboard"
MEMTRACE_DIR="${RUN_DIR}/memtrace"

NTRACE_BASE="${PERF_OPT_DIR}/3rdparty/ntrace"
export NTRACE_OUTPUT_DIR="${RUN_DIR}/ntrace/${NAME}"
export NTRACE_INSTALL_SOURCE="${NTRACE_BASE}"
export NTRACE_INSTALL_EDITABLE=0
export NTRACE_BUILD_CUPTI_CPP=ON
export NTRACE_CUPTI_BACKEND=cpp
export NTRACE_MEGATRON_ENTRYPOINT="${MEGATRON_LM_DIR}/pretrain_hybrid.py"
export NTRACE_RANKS=0
export NTRACE_CAPTURE_ITER=225
export NTRACE_NUM_ITERS=3
export NTRACE_INCLUDE_STACK_TRACES=1
export NTRACE_INCLUDE_NVTX_RANGES=0
export NTRACE_INCLUDE_MEMOPS=1
export NTRACE_SAVE_CPU_NVTX=1
export NTRACE_ENABLE_MEGATRON_NVTX=1
export NTRACE_GRAPH_CAPTURE=early

# Mamba triton cache.
#export TRITON_CACHE_DIR="${OUTPUT_ROOT}/triton-cache"
export TRITON_CACHE_DIR="/tmp/triton_cache_${SLURM_NODEID}"
#TRITON_CACHE_MANAGER="megatron.core.ssm.triton_cache_manager:ParallelFileCacheManager"
# Per-job build dir for runtime C++ extensions, so a cache from another image is never reused.
export TORCH_EXTENSIONS_DIR="/tmp/torch_ext_${SLURM_JOB_ID}"

mkdir -p ${LOGS_DIR}
mkdir -p ${CHECKPOINT_DIR}
mkdir -p ${DATACACHE_DIR}
mkdir -p ${TENSORBOARD_DIR}
mkdir -p ${MEMTRACE_DIR}

################################################################
### Log environment
################################################################
echo "<< START PATHS >>" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "IMAGE=${IMAGE}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "OUTPUT_ROOT=${OUTPUT_ROOT}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "MEGATRON_LM_DIR=${MEGATRON_LM_DIR}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "RUN_DIR=${RUN_DIR}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "LOGS_DIR=${LOGS_DIR}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "CHECKPOINT_DIR=${CHECKPOINT_DIR}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "DATACACHE_DIR=${DATACACHE_DIR}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "TENSORBOARD_DIR=${TENSORBOARD_DIR}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "NTRACE_BASE=${NTRACE_BASE}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "NTRACE_OUTPUT_DIR=${NTRACE_OUTPUT_DIR}" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "<< END PATHS >>" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo -e "\n\n" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}

echo "<< START GIT >>" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "GIT LOG" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
git -C ${MEGATRON_LM_DIR} log --oneline -1 |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo -e "\n\n" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "GIT STATUS" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
git -C ${MEGATRON_LM_DIR} status --porcelain --branch |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo -e "\n\n" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "GIT DIFF" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
git -C ${MEGATRON_LM_DIR} diff |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "<< END GIT >>" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo -e "\n\n" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}

echo "<< START ENV >>" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
env |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}
echo "<< END ENV >>" |& tee -a ${LOGS_DIR}/${ENV_LOG_FILENAME}


TOKENIZER_MODEL_PATH="/lustre/fsw/coreai_dlalgo_llm/xren/my_work/nemo_megatron/perf_optimization/megatron/nemotron/nemotron4/tokenizers/multiMixV8.gpt4o_nc_sd.500000.128k.vocab.json"

# Switch from phase 1 to 2 at 60% (iteration 28K)
BLEND_PATH="/lustre/fsw/portfolios/llmservice/users/rwaleffe/blend_files/N5.5-phase1-FINAL-1-66th.json"
#BLEND_PATH="/lustre/fsw/portfolios/llmservice/users/rwaleffe/blend_files/N5.5-phase2-FINAL-1-66th.json"

# Copy scripts.
mkdir -p ${RUN_DIR}/scripts/data
cp ${SCRIPT_PATH} ${RUN_DIR}/scripts
#cp ${BLEND_PATH} ${RUN_DIR}/scripts/data

GBS=64
SEQ_LEN=8192
TRAIN_SAMPLES=40000
LR_WARMUP_SAMPLES=2000
LR_WSD_DECAY_SAMPLES=40000
if [ "$GBS" -gt 128 ]; then
    TRAIN_SAMPLES=$((TRAIN_SAMPLES * GBS / 128))
    LR_WARMUP_SAMPLES=$((LR_WARMUP_SAMPLES * GBS / 128))
    LR_WSD_DECAY_SAMPLES=$((LR_WSD_DECAY_SAMPLES * GBS / 128))
fi
LR_DECAY_SAMPLES=$((TRAIN_SAMPLES-LR_WARMUP_SAMPLES))

options=" \
        --moe-router-score-function sigmoid \
        --moe-grouped-gemm \
        --num-experts 128 \
        --moe-router-topk 10 \
        --moe-aux-loss-coeff 0 \
        --moe-router-topk-scaling-factor 2.5 \
        --moe-router-dtype fp32 \
        --moe-router-load-balancing-type quantile_balancing \
        --moe-router-quantile-balancing-estimation-scope global_batch \
        --moe-router-qb-num-bins 1000 \
        --moe-shared-expert-intermediate-size 10240 \
        --moe-use-norm-before-up-proj \
        --moe-latent-size 3072 \
        --moe-permute-fusion \
        --moe-token-dispatcher-type flex \
        --moe-flex-dispatcher-backend hybridep \
        --moe-flex-dispatcher-num-sms 32 \
        --moe-router-fusion \
        \
        --num-workers 1 \
        --disable-gloo-process-groups \
        --ckpt-format torch_dist \
        --ckpt-fully-parallel-save \
        --ckpt-fully-parallel-load \
        --ckpt-assume-constant-structure \
        \
        --squared-relu \
        --activation-func-tanh-clamp-scale 16 \
        --no-mmap-bin-files \
        --distributed-timeout-minutes 30 \
        --exit-duration-in-mins 1430 \
        --no-create-attention-mask-in-dataloader \
        \
        --overlap-grad-reduce \
        --overlap-param-gather \
        --tensor-model-parallel-size 1 \
        --expert-model-parallel-size 16 \
        --expert-tensor-parallel-size 1 \
        --pipeline-model-parallel-size 1 \
        --use-distributed-optimizer \
        --high-priority-stream-groups ep \
        --ddp-num-buckets 18 \
        --grad-reduce-in-bf16 \
        --ddp-reduce-scatter-with-fp32-accumulation \
        --ddp-param-name-patterns-for-fp32-local-accumulation *output_layer* *router* \
        \
        --mock-data \
        --is-hybrid-model \
        --untie-embeddings-and-output-weights \
        --init-method-std 0.0099 \
        --position-embedding-type none \
        --hidden-size 10240 \
        --num-attention-heads 96 \
        --group-query-attention \
        --num-query-groups 1 \
        --hybrid-override-pattern M-M-M*EM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*E/*E/*E \
        --spec megatron.core.models.hybrid.hybrid_layer_specs wide_residual_gated_delta_product_stack_spec \
        --mamba-num-groups 80 \
        --mamba-num-heads 80 \
        --ffn-hidden-size 40960 \
        --moe-ffn-hidden-size 10240 \
        --kv-channels 256 \
        --seq-length ${SEQ_LEN} \
        --max-position-embeddings ${SEQ_LEN} \
        --train-samples ${TRAIN_SAMPLES} \
        --lr-decay-style WSD \
        --lr-warmup-samples ${LR_WARMUP_SAMPLES} \
        --lr-decay-samples ${LR_DECAY_SAMPLES} \
        --lr-wsd-decay-style minus_sqrt \
        --lr-wsd-decay-samples ${LR_WSD_DECAY_SAMPLES} \
        --data-cache-path ${DATACACHE_DIR} \
        --tiktoken-pattern v2 \
        --tokenizer-type NullTokenizer \
        --vocab-size 262272 \
        --padded-vocab-size 262272 \
        --null-tokenizer-eod-id 2 \
        --null-tokenizer-pad-id 3 \
        --distributed-backend nccl \
        --micro-batch-size 1 \
        --global-batch-size ${GBS} \
        --lr 8.0e-4 \
        --min-lr 8.0e-6 \
        --weight-decay 0.1 \
        --clip-grad 1.0 \
        --attention-dropout 0.0 \
        --hidden-dropout 0.0 \
        --disable-bias-linear \
        --normalization RMSNorm \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --log-interval 20 \
        --log-params-norm \
        --log-num-zeros-in-grad \
        --log-throughput \
        --log-device-memory-used \
        --eval-interval 250 \
        --eval-iters 14 \
        --bf16 \
        --output-logit-dtype fp32 \
        --use-mcore-models \
        --enable-experimental \
        --manual-gc \
        --manual-gc-interval 100 \
        --use-fused-weighted-squared-relu \
        --cross-entropy-loss-fusion \
        --cross-entropy-fusion-impl native \
        --use-transformer-engine-op-fuser \
        --recompute-granularity selective \
        --recompute-modules gdp_in_proj gdp_qkv moe_act residual_stream \
        --moe-shortcut-connection \
        --moe-shortcut-parallel \
        --wide-residual 3 \
        --wide-residual-learned-retention \
        --residual-stream-recompute-num-layers 4 \
        --exit-interval 250"
        #--per-split-data-args-path ${BLEND_PATH} \
        #--save ${CHECKPOINT_DIR} \
        #--load ${CHECKPOINT_DIR} \
        #--save-interval 2000 \
        #--tensorboard-dir ${TENSORBOARD_DIR}"
        #--moe-shared-expert-overlap \
        #--moe-shared-expert-compute-before-router \
        #--moe-hybridep-permute-fusion \
        #--offload-optimizer-states \
        #--optimizer dist_muon \
        #--muon-momentum 0.9 \
        #--muon-extra-scale-factor 0.2 \
        #--release-cpu-memory-after-optimizer-init \

bf16opt_options=" \
    --use-precision-aware-optimizer \
    --main-params-dtype fp32 \
    --main-grads-dtype bf16 \
    --exp-avg-dtype bf16 \
    --exp-avg-sq-dtype bf16"

mxfp8_options=" \
    --moe-router-padding-for-quantization \
    --te-precision-config-file ${PERF_OPT_DIR}/megatron/nemotron/nemotron4/job_launch/hybrid/te_quant_mxfp8.cfg \
    --fp8-format e4m3 \
    --fp8-recipe mxfp8 \
    --fp8-param-gather"

nvfp4_options=" \
    --moe-router-padding-for-quantization \
    --fp4-param-gather \
    --reuse-grad-buf-for-mxfp8-param-ag \
    --te-precision-config-file ${PERF_OPT_DIR}/megatron/nemotron/nemotron4/job_launch/hybrid/te_quant_nvfp4.cfg \
    --fp4-recipe nvfp4 \
    --fp4-format e2m1"
    #--first-last-layers-bf16 \
    #--num-layers-at-start-in-bf16 0 \
    #--num-layers-at-end-in-bf16 12 \

mtp_options=" \
    --mtp-loss-early-backward \
    --mtp-use-repeated-layer \
    --mtp-loss-scaling-factor 0.1 \
    --calculate-per-token-loss \
    --mtp-normalize-loss-by-main-tokens \
    --mtp-hsm"

fsdp_options=" \
    --use-megatron-fsdp \
    --num-distributed-optimizer-instances $((${SLURM_JOB_NUM_NODES} / 16)) \
    --outer-dp-sharding-strategy optim \
    --data-parallel-sharding-strategy optim_grads_params \
    --no-gradient-accumulation-fusion \
    --ckpt-format fsdp_dtensor \
    --megatron-fsdp-grad-comm-dtype bf16 \
    --megatron-fsdp-main-params-dtype fp32 \
    --megatron-fsdp-main-grads-dtype bf16"
    #--use-nccl-ub \
    #--fsdp-double-buffer \
    #--megatron-fsdp-max-pool-double-buffer \
    #--use-sharp \

gtp_options=" \
    --gtp-remat-nccl-ub \
    --gtp-remat-opt-in-modules moe_latent_proj \
    --gtp-remat-reduce-scatter-with-fp32-accumulation \
    --tensor-parallel-num-weight-shards 16 \
    --expert-tensor-parallel-num-weight-shards 4"

paged_options=" \
    --moe-router-force-load-balancing \
    --moe-paged-stash \
    --no-moe-paged-stash-stash-first \
    --moe-paged-stash-max-inflight-stashes 1 \
    --moe-expert-rank-capacity-factor 1.3 \
    --moe-paged-stash-buffer-size-factor-cuda 0.1 \
    --moe-paged-stash-offload-factor 1 \
    --cuda-graph-impl full_iteration \
    --optimizer-cuda-graph"

moonep_options=" \
    --moe-virtual-expert-load-balance \
    --fine-grained-activation-offloading \
    --offload-modules fused_group_mlp \
    --fine-grained-offloading-buffer-size-gib 128 \
    --fine-grained-offloading-max-inflight-offloads 1 \
    --cuda-graph-impl full_iteration \
    --optimizer-cuda-graph"

moonep_eager_options=" \
    --moe-virtual-expert-load-balance \
    --fine-grained-activation-offloading \
    --offload-modules fused_group_mlp \
    --fine-grained-offloading-buffer-size-gib 128 \
    --fine-grained-offloading-max-inflight-offloads 1"

eager_options=" \
    --moe-router-force-load-balancing \
    --fine-grained-activation-offloading \
    --offload-modules fused_group_mlp \
    --fine-grained-offloading-buffer-size-gib 128"

profile_options=" \
    --profile \
    --profile-ranks 0 \
    --profile-step-start 225 \
    --profile-step-end 227 \
    --memory-snapshot-path ${RUN_DIR}/${NAME}_node\${SLURM_NODEID}_rank\${SLURM_PROCID}.pickle"
    #--profile-ranks $(seq -s ' ' 0 $((SLURM_JOB_NUM_NODES * SLURM_NTASKS_PER_NODE - 1))) \

nsys_cmd="nsys profile -s none -t nvtx,cuda-sw -o ${RUN_DIR}/${NAME}_node\${SLURM_NODEID}_rank\${SLURM_PROCID} --force-overwrite true --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop"
nsys_cmd_with_metrics="nsys profile -s none -t nvtx,cuda-sw --gpu-metrics-devices=\$SLURM_LOCALID -o ${RUN_DIR}/${NAME}_node\${SLURM_NODEID}_rank\${SLURM_PROCID} --force-overwrite true --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop"
# Precision recipe: PRECISION=mxfp8|nvfp4 at submit time (see ../submit.sh); default is this script's own.
PRECISION="${PRECISION:-mxfp8}"
case "${PRECISION}" in
    mxfp8) precision_options="${mxfp8_options}" ;;
    nvfp4) precision_options="${nvfp4_options}" ;;
    *) echo "unknown PRECISION=${PRECISION} (expected mxfp8 or nvfp4)" >&2; exit 1 ;;
esac
MOE_MODE="${MOE_MODE:-paged}"
case "${MOE_MODE}" in
    paged) moe_mode_options="${paged_options}" ;;
    moonep) moe_mode_options="${moonep_options}" ;;
    moonep_eager) moe_mode_options="${moonep_eager_options}" ;;
    eager) moe_mode_options="${eager_options}" ;;
    *) echo "unknown MOE_MODE=${MOE_MODE} (expected paged, moonep, moonep_eager, or eager)" >&2; exit 1 ;;
esac
run_cmd="python -u ${MEGATRON_LM_DIR}/pretrain_hybrid.py ${options} ${moe_mode_options} ${mtp_options} ${precision_options} ${gtp_options}"
if [ "${NTRACE:-0}" = "1" ] ; then
    run_cmd="bash ${NTRACE_BASE}/scripts/ntrace_megatron_lm_overlay.sh ${options} ${moe_mode_options} ${mtp_options} ${precision_options} ${gtp_options}"
fi
#run_cmd="bash ${PERF_OPT_DIR}/megatron/nemotron/nemotron4/job_launch/hybrid/memtrace.sh ${MEMTRACE_DIR} & ${nsys_cmd} python -u ${MEGATRON_LM_DIR}/pretrain_hybrid.py ${options} ${moe_mode_options} ${mtp_options} ${precision_options} ${gtp_options} ${profile_options}"
# Emulate a multi-rack job: one NVLink clique per 4-node segment (16 GPUs), so NCCL uses the
# network across segments even if they share a rack. Must be evaluated per task (escaped \$).
run_cmd="export NCCL_MNNVL_CLIQUE_ID=\$((SLURM_NODEID / 4)); ${run_cmd}"

if [ -n "${CLK:-}" ] ; then
    srun -l \
        --output="${LOGS_DIR}/%x_%j_${DATETIME}_clk.log" \
        sh -c "sudo nvidia-smi -lgc ${CLK}"
fi

srun -l --mpi=pmix \
    --container-image "${IMAGE}" \
    --container-mounts "/lustre:/lustre" \
    --no-container-mount-home \
    --output="${LOGS_DIR}/%x_%j_${DATETIME}.log" \
    ${PERF_OPT_DIR}/megatron/nemotron/nemotron4/job_launch/bindpcie \
    sh -c "${run_cmd}"

    #numactl --cpunodebind=$((SLURM_LOCALID/2)) --membind=$((SLURM_LOCALID/2)) \
