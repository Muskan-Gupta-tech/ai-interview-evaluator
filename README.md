---
title: AI Interview Evaluator QLoRA
emoji: 🎯
colorFrom: blue
colorTo: cyan
sdk: gradio
sdk_version: 4.19.0
app_file: app.py
pinned: false
hardware: t4-small
---

# 🎯 AI Interview Evaluator — QLoRA Fine-Tuned

A live interview practice tool powered by a **QLoRA fine-tuned TinyLlama 1.1B** model.

## How it works (same as the notebook)

1. **Model**: TinyLlama 1.1B loaded in **4-bit quantization** (QLoRA)
2. **Adapter**: Fine-tuned LoRA adapter (`r=8`, target: `q_proj`, `v_proj`)
3. **Dataset**: `Aiman1234/Interview-questions` from HuggingFace
4. **Scoring**:
   - N-gram similarity (BLEU-inspired, unigram + bigram)
   - LLM-based evaluation using the fine-tuned model itself
   - Score out of 10 + constructive feedback

## Key difference from the notebook

The notebook used `input()` which only works **once per cell run**.  
This app keeps the model loaded in memory — so you can answer as many questions as you want, anytime, without reloading.

## Tech Stack
- `transformers` + `peft` + `bitsandbytes` — QLoRA inference
- `datasets` — interview question pool
- `gradio` — web UI
- HuggingFace Spaces (T4 GPU) — free cloud hosting
