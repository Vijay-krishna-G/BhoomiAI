# 🌍 Bhoomi AI — WasteWise

### Context-Aware Adaptive Intelligence for Sustainable Waste Management

Developed for the **Adaptive Intelligence Challenge 2026 — Adaption × HackCulture**.

## Overview

Bhoomi AI is a multilingual, context-aware AI assistant designed to help households, schools, offices, and communities make informed decisions about waste segregation, recycling, reuse, and safe disposal.

## Problem Statement

Incorrect waste segregation, contamination, unsafe disposal practices, and language barriers reduce the effectiveness of conventional waste management systems.

Bhoomi AI addresses these challenges through specialized, context-aware artificial intelligence.

## Key Features

- Intelligent waste classification
- Material composition identification
- Condition and contamination assessment
- Recyclability assessment
- Standardized risk classification: Low, Medium, and High
- Waste segregation recommendations
- Safe disposal guidance
- Reuse and repair suggestions
- Environmental impact assessment
- Clarification questions for ambiguous inputs
- English, Malayalam, and Hindi language support
- Automatic language detection and manual language selection

## Application Screenshots

### Bhoomi AI — WasteWise

![Bhoomi AI](screenshots/BhoomiAI_WasteWise.png)

### Live Application

![Homepage](screenshots/02_live_homepage.png)

### Multilingual Waste Classification

| English | Malayalam | Hindi |
|---|---|---|
| ![English](screenshots/03_english_classification.png) | ![Malayalam](screenshots/04_malayalam_classification.png) | ![Hindi](screenshots/05_hindi_classification.png) |

### Safety and Context-Aware Analysis

| Hazardous Waste | Ambiguity Handling |
|---|---|
| ![Hazardous Waste](screenshots/06_hazardous_waste.png) | ![Clarification](screenshots/07_ambiguity_clarification.png) |

### Reuse and Repair Recommendations

![Reuse and Repair](screenshots/08_reuse_and_repair.png)

### AutoScientist Model Training

![Model Training](screenshots/09_autoscientist_training.png)

### Dataset Quality Validation

![Dataset Validation](screenshots/10_dataset_validation.png)

The dataset audit identifies remaining safety and formatting limitations. These results represent dataset quality checks, not measured model accuracy.

## Project Links

| Resource | Link |
|---|---|
| Live Application | [Bhoomi AI](https://bhoomi-ai.adaptionlabs.app) |
| Hugging Face | [Fine-tuned Model](https://huggingface.co/unni200/adaption_wastewise_waste_sft) |
| Kaggle | [Bhoomi AI Model](https://www.kaggle.com/models/vijayunni/bhoomi-ai-wastewise) |

## Technology Stack

- Adaption AutoScientist
- Qwen/Qwen3.5-2B
- LoRA
- Supervised Fine-Tuning (SFT)
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## System Architecture

User Input → Language Detection → Fine-Tuned Model → Context Analysis → Waste Classification → Risk Assessment → Structured Recommendations

## Model Training

| Parameter | Configuration |
|---|---|
| Base model | Qwen/Qwen3.5-2B |
| Training platform | Adaption AutoScientist |
| Training method | SFT |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Epochs | 2 |
| Learning rate | 0.00001 |
| Original dataset size | 1,000 |

## Dataset

The original synthetic instruction-response dataset was generated using Adaption's dataset invention platform.

An independent 100-case evaluation dataset was also prepared.

Local dataset auditing identified:

- 1,000 training records
- Zero empty instructions or responses
- Zero exact duplicate instructions
- Zero detected training-evaluation overlaps
- 75.5% structured format compliance
- Three remaining automated critical safety flags after local cleaning

The locally cleaned dataset is not confirmed to have been used for cloud training.

## Repository Structure

- `app.py` — Local Streamlit application
- `scripts/` — Dataset validation, cleaning, evaluation, and comparison utilities
- `model/` — Training configuration
- `results/` — Dataset audit and evaluation resources
- `MODEL_CARD.md` — Model documentation
- `DATASET_CARD.md` — Dataset documentation
- `requirements.txt` — Python dependencies
- `.env.example` — Configuration placeholders

## Local Installation

Clone the repository and open the project directory.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure a verified model inference endpoint and your own API credentials locally.

Launch the application:

```bash
streamlit run app.py
```

The hosted Adaption interface and local Streamlit implementation are separate application interfaces.

## Security

API keys, access tokens, private configuration files, and virtual environments are excluded from the public repository.

Users must supply their own credentials. Never commit actual API keys.

## Evaluation

A 100-case independent evaluation framework has been prepared to measure:

- Classification accuracy
- Macro F1-score
- Recyclability accuracy
- Risk-level accuracy
- Clarification accuracy
- Structured output compliance
- Multilingual performance
- Response latency
- Safety-related indicators

Full baseline versus fine-tuned benchmark results are pending.

## Limitations

- AI-generated recommendations may contain inaccuracies.
- Waste disposal guidelines vary by municipality.
- Hazardous waste requires guidance from authorized disposal services.
- Multilingual performance may vary.
- Automated safety flags require manual review.
- Comprehensive model performance and safety