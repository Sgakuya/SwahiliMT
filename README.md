# Swahili Machine Translation Research Pipeline

A Python-based pipeline for investigating gender representation and translation behavior in machine translation systems, with a focus on translating from Swahili into grammatically gendered languages, particularly English and German.

## Overview

This project investigates how machine translation systems handle gender information when translating from languages with different grammatical gender systems.

Swahili does not distinguish between masculine and feminine in its third-person singular pronoun (*yeye*). English and German, however, encode gender differently through pronouns, grammatical agreement, and other linguistic structures. This creates an opportunity to investigate how translation systems resolve gender ambiguity and whether their outputs reflect systematic gender biases.

The pipeline supports translation using multiple machine translation systems, and subsequent analysis of translation outputs.

### Research Objectives

- Evaluate how machine translation systems resolve gender ambiguity when translating from Swahili.
- Compare gender representation across different translation systems and language pairs.
- Investigate potential masculine or feminine biases in translation outputs.
- Explore how linguistic and grammatical differences between source and target languages influence translation behavior.
- Support reproducible experiments through saved translations and checkpoint tracking.

## Pipeline Overview

The pipeline is organized into the following stages:

1. **Data Preparation:** Process and organize source datasets and prepare sentences for translation.
1. **Model Preparation:** Download and configure the machine translation models used in experiments.
1. **Translation:** Generate translations using locally hosted models and external translation APIs.
1. **Evaluation and Analysis:** Examine generated translations and assess gender representation and translation behavior.

## Supported Translation Systems

The repository includes infrastructure for experimenting with the following translation systems:

| System | Implementation |
|---|---|
| NLLB-200 | Local Hugging Face model |
| mBART-50 | Local Hugging Face model |
| OPUS-MT | Local model / translation infrastructure |
| Google Translate | Translation API |
| GPT | API-based translation |

Model availability, supported language pairs, and configurations may vary between experiments.

## Repository Structure

```text
.
├── data/
│   ├── raw/                 # Original source data
│   ├── processed/            # Preprocessed and translated datasets
│   ├── chunks/               # Data chunks for processing
│   └── TWC_Dataset.csv       # Translate With Care dataset
│
├── models/
│   ├── mbart/                # mBART model files
│   └── nllb/                 # NLLB model files
│
├── scripts/
│   ├── download_models.py    # Model download and setup
│   ├── preprocess.py         # Data preprocessing
│   ├── translate.py          # Shared translation workflow; API and HPC code kept separate due to differing Python versions
│   ├── translate_api.py      # API-based translation
│   ├── translate_hpc.py      # HPC translation execution
│   └── utils.py              # Shared utility functions
│
├── slurm/
│   └── translate_job.sh      # SLURM job submission script
│
├── outputs/                  # Raw model translation outputs
├── results/
│   ├── metrics/              # Evaluation metrics
│   └── translations/         # Organized translation results
│
├── checkpoint_sw_de.csv      # Swahili-to-German translation checkpoint
├── requirements.txt          # Python dependencies
└── README.md
```

**Note:** Large datasets, model weights, generated outputs, and research documents are excluded from version control. The directory structure above describes the broader project organization.

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd <repository-name>
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Additional dependencies or configuration may be required for specific translation systems and API-based experiments.

## Configuration

Some experiments require external API credentials. Configure these using environment variables or the appropriate local configuration files.

Do not commit API keys, credentials, or service account files to version control.

For local model inference, download the required model weights using the model setup scripts or obtain them from the corresponding model repositories.

## Running the Pipeline

The pipeline includes separate scripts for preprocessing, model inference, API-based translation, and HPC execution.

The intended workflow is:

```text
Source Dataset
      |
      v
  Preprocessing
      |
      v
Prepared Translation Data
      |
      v
 Translation
      |
      +------------------+
      |                  |
      v                  v
 Local Models        Translation APIs
      |                  |
      +--------+---------+
               |
               v
       Saved Translations
               |
               v
          Evaluation
               |
               v
       Analysis & Results
```

Detailed execution commands and configuration options will be documented alongside the individual scripts.

## High-Performance Computing (HPC)

The repository includes support for running translation experiments on an HPC cluster using SLURM.

- `scripts/translate_hpc.py`: HPC-oriented translation execution.
- `slurm/translate_job.sh`: SLURM job configuration and submission script.

SLURM allows larger translation experiments to run as scheduled jobs rather than requiring an interactive session.

Job logs and translation checkpoints can be used to monitor execution and recover progress from interrupted experiments.

## Checkpointing

Translation experiments can involve substantial numbers of sentences and computational resources. Checkpointing helps preserve completed translations and resume processing without unnecessarily repeating previously completed work.

## Data and Research Materials

The project draws on multilingual datasets and source materials, including the Translate-With-Care dataset and Swahili-language documents.

The parallel dataset created and used for this project is available at the link below.

**Huggingface dataset:** [https://huggingface.co/datasets/sgakuya/SwahiliMT-gender-bias]


