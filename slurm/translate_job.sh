#!/usr/bin/env bash
#SBATCH --job-name=swahilimt
#SBATCH --output=slurm_logs/swahilimt-%j.out
#SBATCH --error=slurm_logs/swahilimt-%j.err
#SBATCH --mail-user=sgakuya@middlebury.edu
#SBATCH --mail-type=ALL
#SBATCH --mem=8g
#SBATCH --partition=standard
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "Starting: $(date +"%D %T")"

cd ~/Swahili-NLP_ResearchProject
module load python39

# Check if the virtual environment exists and is executable; if not, create it
if [ ! -x venv/bin/python ]; then
    rm -rf venv
    python3 -m venv venv
fi

source venv/bin/activate
# python -m pip install --upgrade pip
# python -m pip install -r requirements.txt
# python -c "from datasets import Dataset; print('datasets works')"
python scripts/utils.py

echo "Ending: $(date +"%D %T")"