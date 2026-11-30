#!/bin/bash
#SBATCH -J fastserve_simulation_experiments
#SBATCH -A loni_bpas2
#SBATCH -p single
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH -t 04:00:00
#SBATCH -o logs/simulation_experiments_%j.out
#SBATCH -e logs/simulation_experiments_%j.err

# Submit from the repository folder: sbatch run_simulation_experiments.sbatch
# CPU only: the simulator prices each iteration with the iteration-time formula fitted
# to the GPU measurements, so no GPU is needed here.
PROJECT_DIR=$SLURM_SUBMIT_DIR
cd $PROJECT_DIR

module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate $PROJECT_DIR/env
export XDG_CACHE_HOME=$PROJECT_DIR/cache
export OMP_NUM_THREADS=1

python train_length_predictor.py --project_dir $PROJECT_DIR
python check_simulator.py
python run_simulation_experiments.py \
    --project_dir $PROJECT_DIR \
    --iteration_time_model $PROJECT_DIR/results/gpu_iteration_times/iteration_time_model.json \
    --workers $SLURM_CPUS_PER_TASK
python plot_simulation_results.py --results_dir $PROJECT_DIR/results/simulation
