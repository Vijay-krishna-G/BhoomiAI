# Dataset Card — Bhoomi AI (WasteWise)

## Dataset Overview

The WasteWise dataset is a domain-specific synthetic instruction-response dataset designed to train a context-aware, multilingual AI assistant for sustainable waste management.

## Dataset Information

| Parameter | Details |
|---|---|
| Dataset Name | wastewise_waste_sft |
| Generation Platform | Adaption |
| Original Dataset Size | 1,000 examples |
| Independent Evaluation Size | 100 examples |
| Dataset Type | Synthetic instruction-response |
| Domain | Environmental Science and Waste Management |
| Training Format | JSONL |
| Evaluation Formats | CSV and JSONL |
| Target Languages | English, Malayalam, Hindi |
| Developer | Vijay Krishna G |

## Dataset Objectives

The dataset was designed to improve the model's ability to:

- Classify different types of waste.
- Identify material composition.
- Understand physical condition and contamination.
- Determine recyclability.
- Assess environmental and health risks.
- Recommend appropriate segregation and disposal methods.
- Suggest reuse and repair opportunities.
- Request clarification for ambiguous descriptions.
- Respond to multilingual user queries.

## Dataset Generation

The original training dataset was synthetically generated using Adaption's dataset generation platform.

Examples were designed around realistic waste management scenarios involving household materials, electronic devices, hazardous substances, organic waste, contaminated packaging, and mixed materials.

## Dataset Quality

The Adaption platform reported the following initial dataset quality indicators:

| Metric | Result |
|---|---|
| Original records | 1,000 |
| Quality score | 8.1 |
| Quality grade | B |
| Diversity score | 0.43 |

These platform-reported indicators do not independently establish factual accuracy or model performance.

Additional local validation and cleaning scripts were developed to identify formatting inconsistencies, duplicate records, missing information, and potential safety concerns.

## Independent Evaluation Dataset

A separate 100-example evaluation dataset was prepared to assess the model across different waste categories, languages, risk levels, and ambiguous scenarios.

### Category Distribution

| Waste Category | Examples |
|---|---:|
| Organic | 15 |
| Recyclable | 15 |
| Non-recyclable | 10 |
| Electronic | 15 |
| Hazardous | 15 |
| Mixed | 15 |
| Reusable | 5 |
| Ambiguous | 10 |
| **Total** | **100** |

### Language Distribution

| Language | Examples |
|---|---:|
| English | 70 |
| Malayalam | 15 |
| Hindi | 7 |
| Mixed language | 8 |
| **Total** | **100** |

### Risk Distribution

| Risk Level | Examples |
|---|---:|
| Low | 59 |
| Medium | 15 |
| High | 26 |
| **Total** | **100** |

## Dataset Validation

The independent evaluation dataset passed automated structural checks for:

- Missing values
- Duplicate identifiers
- Duplicate queries
- Near-duplicate queries at the configured similarity threshold
- CSV and JSONL consistency

Structural validation does not guarantee factual correctness or complete independence from the training dataset.

## Dataset Processing

The project includes utilities for:

- Dataset validation
- Dataset cleaning
- Quality reporting
- Model evaluation
- Baseline and fine-tuned model comparison

The locally cleaned dataset is not confirmed to have been used for the cloud fine-tuning process.

## Limitations

- Synthetic examples may not represent all real-world waste scenarios.
- Waste management recommendations may vary by geographical location.
- Language distribution is not balanced.
- Hazardous waste recommendations require expert verification.
- Automated quality checks cannot guarantee factual correctness.
- Further manual validation and real-world evaluation are required.

## Ethical Considerations

The dataset is intended to support environmental awareness, responsible waste segregation, recycling, and sustainable disposal practices.

It should not be used as the sole authority for handling hazardous, chemical, biomedical, or electronic waste.

## Licensing and Distribution

Dataset usage and redistribution are subject to applicable Adaption platform terms and licensing requirements.

Public redistribution permissions must be verified before publishing the generated training dataset.

## Acknowledgements

- Adaption
- HackCulture
- Google Gemini — assistance with independent evaluation dataset preparation

Developed for the Adaptive Intelligence Challenge 2026.