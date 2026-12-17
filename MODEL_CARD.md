# Model Card — Bhoomi AI (WasteWise)

## Model Overview

Bhoomi AI is a domain-specific, multilingual AI model designed for context-aware waste classification, environmental risk assessment, recycling, and safe disposal guidance.

## Model Information

| Parameter | Details |
|---|---|
| Project Name | Bhoomi AI — WasteWise |
| Base Model | Qwen 3.5 2B |
| Training Platform | Adaption AutoScientist |
| Training Method | Supervised Fine-Tuning (SFT) |
| Model Identifier | adaption_qwen3_5_2b_wastewise_waste_sft_13dac137 |
| Domain | Environmental Science and Waste Management |
| Original Dataset Size | 1,000 examples |
| Evaluation Dataset Size | 100 examples |
| Target Languages | English, Malayalam, Hindi |
| Developer | Vijay Krishna G |

## Intended Use

The model is designed to assist users with:

- Household waste classification
- Waste segregation
- Material identification
- Contamination assessment
- Recyclability determination
- Environmental and health risk assessment
- Safe disposal recommendations
- Reuse and repair suggestions
- Clarification of ambiguous waste descriptions

## Supported Waste Categories

- Organic waste
- Recyclable waste
- Non-recyclable waste
- Electronic waste
- Hazardous waste
- Mixed waste
- Reusable materials
- Ambiguous waste

## Training Methodology

The model was fine-tuned using Adaption AutoScientist on a domain-specific synthetic instruction-response dataset.

The training dataset was designed to cover diverse waste management scenarios, material conditions, contamination levels, environmental risks, and multilingual user queries.

The training configuration is available in `model/training_config.json`.

## Evaluation Methodology

A separate 100-example evaluation dataset was prepared to assess:

- Waste classification accuracy
- Macro F1-score
- Recyclability accuracy
- Risk assessment accuracy
- Clarification accuracy
- Structured response compliance
- Multilingual response quality
- Response latency
- Safety-related indicators

Comprehensive baseline and fine-tuned model comparison results remain pending.

## Responsible AI and Safety

The model is intended as an informational assistant rather than a replacement for professional environmental or hazardous waste management services.

Users should follow local municipal regulations and consult authorized disposal services when handling hazardous materials.

## Limitations

- The training dataset is synthetically generated.
- AI-generated recommendations may contain inaccuracies.
- Local waste management regulations may differ.
- Multilingual performance may vary.
- Hazardous waste recommendations require careful verification.
- Comprehensive safety and performance validation remains pending.

## Deployment

The project provides a hosted Adaption application and a separate local Streamlit implementation.

Live application:
https://bhoomi-ai.adaptionlabs.app

Kaggle model:
https://www.kaggle.com/models/vijayunni/bhoomi-ai-wastewise

## Security and Privacy

API keys, access tokens, and private configuration files are excluded from the public repository.

Users must provide their own API credentials for local inference.

## Licensing

Model usage and redistribution are subject to the applicable base model and Adaption platform licensing terms.

## Acknowledgements

- Adaption
- HackCulture
- Qwen
- Hugging Face
- Kaggle

Developed for the Adaptive Intelligence Challenge 2026.