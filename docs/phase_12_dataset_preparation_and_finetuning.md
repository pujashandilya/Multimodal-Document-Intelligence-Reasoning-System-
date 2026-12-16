# Phase 12: Dataset Preparation, Model Selection and QLoRA Fine-Tuning

## 1. Objective

Prepare a financial document question-answering dataset, select an appropriate language model, and perform parameter-efficient fine-tuning using QLoRA.

The objective was to explore whether fine-tuning improves the financial question-answering capabilities of the existing multimodal RAG system.

## 2. Dataset Preparation

The dataset was generated from the extracted financial table chunks of the HDFC Bank Integrated Annual Report 2025–26.

**Source:** `data/processed/table_chunks.json`

| Dataset | Examples |
|---|---:|
| Training | 249 |
| Validation | 28 |
| Excluded evaluation records | 3 |
| Invalid records skipped | 0 |

### Dataset format

The datasets use the conversational JSONL format with three message roles:

- System: Defines financial question-answering instructions.
- User: Contains the financial record and question.
- Assistant: Contains the expected answer with source page reference.

### Data separation

The evaluation dataset was kept separate from the fine-tuning datasets.

The three financial facts used in the existing retrieval benchmark were excluded from SFT generation.

Validation examples were separated using financial year 2023–24.

### Dataset validation

Structural and quality checks were performed.

| Validation check | Result |
|---|---:|
| Duplicate training examples | 0 |
| Duplicate validation examples | 0 |
| Train-validation overlap | 0 |
| Missing page references | 0 |
| Missing financial context | 0 |
| Empty answers | 0 |

The dataset was converted into the Qwen chat template before training.

**Dataset scope:** Financial table question-answering. It does not represent a general multimodal reasoning dataset.

## 3. Model Selection

| Component | Selection |
|---|---|
| Base language model | Qwen/Qwen2.5-1.5B-Instruct |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Fine-tuning method | QLoRA |
| Quantization | 4-bit NF4 |
| Adapter framework | PEFT |
| Training framework | Transformers and TRL |
| Compute environment | Google Colab |
| GPU | NVIDIA Tesla T4 |
| GPU memory | Approximately 14.56 GB |

The existing local development environment had limited hardware resources. GPU-based fine-tuning was therefore performed in Google Colab.

## 4. QLoRA Configuration

The base model was loaded using 4-bit NF4 quantization with double quantization.

LoRA configuration:

| Parameter | Value |
|---|---:|
| Rank (r) | 16 |
| LoRA alpha | 32 |
| Dropout | 0.05 |
| Bias | None |
| Trainable parameters | 18,464,768 |
| Total parameters | 1,562,179,072 |
| Trainable percentage | 1.182% |

Target modules:

- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj

Gradient checkpointing was enabled to reduce memory consumption.

## 5. Training Configuration

| Parameter | Value |
|---|---:|
| Epochs | 5 |
| Training batch size | 2 |
| Evaluation batch size | 2 |
| Gradient accumulation | 4 |
| Learning rate | 0.0002 |
| Warmup steps | 15 |
| Weight decay | 0.01 |
| Scheduler | Cosine |
| Optimizer | paged_adamw_8bit |
| Precision | FP16 |
| Maximum sequence length | 512 |

## 6. Training Results

The model completed all five training epochs.

| Epoch | Training loss | Validation loss |
|---|---:|---:|
| 1 | 0.156474 | 0.132789 |
| 2 | 0.120452 | 0.124991 |
| 3 | 0.113042 | 0.127119 |
| 4 | 0.110692 | 0.125753 |
| 5 | 0.107241 | 0.127383 |

The lowest validation loss was observed at Epoch 2.

However, the Epoch 2 checkpoint was not retained because only the two latest checkpoints were saved. The Epoch 4 checkpoint was therefore preserved as the best available checkpoint.

Peak GPU memory allocated during training: approximately 1.96 GB.

## 7. Saved Model Artifacts

The following artifacts were saved in Google Drive:

- `models/qwen2.5-1.5b-financial-qlora/final_adapter/`
- `models/qwen2.5-1.5b-financial-qlora/best_available_adapter/`
- `models/finetuning_evaluation.json`

The base model was not modified. Fine-tuning produced LoRA adapter weights.

## 8. Initial Model Comparison

The original base model and fine-tuned model were compared using two financial questions.

| Test | Original model | Fine-tuned model |
|---|---|---|
| Net revenues, FY 2025–26 | Correct | Correct |
| Net interest income, FY 2025–26 | Correct | Correct |

Both models returned the correct financial values, units, financial years and source page references.

No measurable improvement was demonstrated in this initial two-question comparison.

This comparison is preliminary and is not sufficient to establish general performance improvement.

## 9. Limitations

1. The SFT dataset contains only 249 training and 28 validation examples.
2. The examples are generated from structured financial table records.
3. The training dataset does not cover general document reasoning, image understanding or multimodal question answering.
4. The initial model comparison contains only two questions.
5. The fine-tuned adapter has not yet demonstrated an improvement over the base model.
6. The existing RAG pipeline remains the primary document retrieval and evidence-grounding mechanism.

## 10. Conclusion

Phase 12 successfully completed dataset preparation, model selection, QLoRA configuration, GPU fine-tuning and initial model comparison.

The fine-tuned adapter has been saved separately without replacing the original model.

Further held-out benchmarking is required before integrating the adapter into the production RAG pipeline or claiming performance improvements.

**Phase status:** Fine-tuning completed; broader evaluation pending.