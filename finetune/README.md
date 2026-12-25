# Fine-Tuning MisTrack

Because this laptop runs on CPU (`AMD Ryzen 5 5500U`, integrated graphics, no CUDA GPU), **true weight fine-tuning (QLoRA)** should run on a free cloud GPU (like Google Colab T4), then be imported back into Ollama locally.

## Step 1 — Build / Refresh the MisTrack Dataset (local)

From `D:\Mistrack\mistrack`:

```powershell
d:\Mistrack\venv\Scripts\python.exe -m backend.build_finetune_dataset
```

Outputs:
- `data/finetune/mistrack_sft_chat.jsonl` — OpenAI / Unsloth / HuggingFace TRL chat format
- `data/finetune/mistrack_gemini_tune.jsonl` — Google AI Studio / Gemini tuning format

Contains:
- **28** CS1 misconception rules (`AST_TAXONOMY`, both strict JSON Socratic + hints-only format)
- **10** curriculum DAG learning objectives (`CURRICULUM_DAG`)
- **20** grounded RAG doc examples (`RAG_DOCUMENTS`, strict `[Source 1]` citations, zero full code)
- **3** negative / no-citation examples (prevents fake `[Source N]` hallucinations)

> **Tip:** To make a fine-tuned model genuinely strong on broad topics, expand this dataset to **300–1,000+ reviewed examples** (for example by adding custom docs via `backend.ingest_docs` and real reviewed student Q&A logs).

## Step 2 — Run QLoRA Fine-Tuning on Google Colab (Free T4 GPU)

1. Open [Google Colab](https://colab.research.google.com/) and select **Runtime → Change runtime type → T4 GPU**.
2. Upload:
   - `data/finetune/mistrack_sft_chat.jsonl`
   - `finetune/train_mistrack_lora.py`
3. Run:
   ```bash
   !pip install -q unsloth trl datasets accelerate bitsandbytes
   !python train_mistrack_lora.py
   ```
   *(Tip: `Llama-3.2-1B-Instruct-bnb-4bit` runs ~3× faster than 3B on your laptop CPU after export.)*
4. Download the exported `.gguf` file from `mistrack-tutor-gguf/`.

## Step 3 — Load Into Local Ollama

Put the `.gguf` file in `D:\Mistrack\mistrack\finetune\`, update the `FROM` line in `finetune/Modelfile` to point to it, and run:

```powershell
ollama create mistrack-tutor -f d:\Mistrack\mistrack\finetune\Modelfile
```

Then select **`mistrack-tutor`** in the MisTrack sidebar under **Local Ollama Model** and click **Apply Engine Settings**.

## Instant Zero-GPU Option (Specialization Only)

Without waiting for a GPU run, you can create a MisTrack-tuned Ollama persona from your installed `llama3.2:latest` right now (note: this applies system prompt + decoding parameters, not weight updates):

```powershell
ollama create mistrack-tutor -f d:\Mistrack\mistrack\finetune\Modelfile
```
