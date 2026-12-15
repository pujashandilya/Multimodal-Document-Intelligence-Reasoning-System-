
# Phase 7: RAG and LLM Integration

## 1. Objective

Integrate the semantic retrieval system with a Large Language Model (LLM) to generate natural-language answers grounded in retrieved document context.

This phase establishes the Retrieval-Augmented Generation (RAG) pipeline.

## 2. Technology Used

- Hugging Face Transformers
- SentenceTransformers
- FAISS
- PyTorch
- Qwen2.5 Instruct

## 3. LLM Selection

The project initially attempted to use:

`Qwen/Qwen2.5-1.5B-Instruct`

However, loading the model locally caused a memory-related error:

`ValueError: You are trying to offload the whole model to the disk.`

The development machine has limited resources:

- RAM: 8 GB
- GPU: NVIDIA GeForce MX230
- VRAM: 2 GB

To continue local development, the project switched to:

`Qwen/Qwen2.5-0.5B-Instruct`

The smaller model was selected to make local inference more practical.

## 4. Implementation

The RAG pipeline is implemented in:

- `src/llm/rag_pipeline.py`
- `src/llm/generator.py`

The pipeline connects retrieval with answer generation.

## 5. RAG Workflow

The implemented workflow follows these steps:

1. Accept a natural-language user query.
2. Retrieve relevant document chunks using the semantic retriever.
3. Prepare the retrieved context for the language model.
4. Construct the prompt using the query and retrieved context.
5. Generate an answer using Qwen2.5.
6. Return the generated response with supporting source information.

## 6. Hardware-Aware Development

The local model configuration was selected based on available hardware.

The project separates model configuration from the generation implementation through environment variables:

- `LLM_MODEL_NAME`
- `LLM_DEVICE`

This makes it possible to change the model and inference device without rewriting the generator.

## 7. Future GPU-Based Work

The project planned to use Google Colab GPU resources for larger-model inference and possible LoRA fine-tuning.

The 1.5B model and fine-tuning workflow are future work; they should not be considered completed in this phase.

## 8. Phase Outcome

The project successfully connects semantic retrieval with local LLM-based answer generation.

The resulting pipeline forms the foundation for subsequent evidence, citation, table, and multimodal retrieval capabilities.
