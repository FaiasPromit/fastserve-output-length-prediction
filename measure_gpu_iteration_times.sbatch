#!/bin/bash
#SBATCH -J fastserve_measure_gpu_iteration_times
#SBATCH -A loni_bpas2
#SBATCH -p gpu2
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH -t 03:00:00
#SBATCH -o logs/measure_gpu_iteration_times_%j.out
#SBATCH -e logs/measure_gpu_iteration_times_%j.err

# Submit from the repository folder: sbatch measure_gpu_iteration_times.sbatch
PROJECT_DIR=$SLURM_SUBMIT_DIR
cd $PROJECT_DIR

module purge
module load gcc
module load cuda/12.2.1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate $PROJECT_DIR/env

# keep every cache inside the project folder, and stay offline on the compute node
export HF_HOME=$PROJECT_DIR/hf_cache
export XDG_CACHE_HOME=$PROJECT_DIR/cache
export TORCH_HOME=$PROJECT_DIR/cache/torch
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

nvidia-smi

python measure_gpu_iteration_times.py --project_dir $PROJECT_DIR
python fit_iteration_time_model.py --results_dir $PROJECT_DIR/results/gpu_iteration_times
