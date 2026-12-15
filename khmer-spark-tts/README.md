# Spark-TTS (0.5B) Khmer Fine-Tuning (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lyhour-Hok/Adv_Programming_for_FIE/blob/main/khmer-spark-tts/Spark_TTS_Khmer_Colab.ipynb)

Fine-tuning [Spark-TTS-0.5B](https://huggingface.co/unsloth/Spark-TTS-0.5B) on the Khmer TTS dataset (`djsamseng/openslr-khmer-tts-asr`) using **Unsloth** on Google Colab.

## Features
- **Google Drive Checkpointing & Auto-Resume**: Automatically mounts Google Drive (`/content/drive/MyDrive/SparkTTS_Khmer`), caches the BiCodec-tokenized dataset so you never re-tokenize after a disconnect, saves checkpoints every 50 steps (`save_total_limit=3`), and resumes automatically via `get_last_checkpoint(...)`.
- **Colab-Optimized Training**: Runs evaluation every 50 steps (`per_device_eval_batch_size=2`) with `load_best_model_at_end=True` to avoid Colab timeouts on Tesla T4 GPUs.
- **Standalone Inference**: Automatically loads `BiCodecTokenizer` if not already in memory and generates Khmer speech audio (`.wav`).
- **One-Click Hugging Face Hub Upload**: Automatically creates `<your-username>/spark-tts-0.5b-khmer` on Hugging Face and uploads the fine-tuned model + model card using Colab Secrets (`HF_TOKEN`) or interactive login.

## How to Run on Google Colab
1. Upload `Spark_TTS_Khmer_Colab.ipynb` to [Google Colab](https://colab.research.google.com/) (or open it directly from your GitHub repo).
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. *(Optional, for Hugging Face upload)* Add your Hugging Face **Write** token in Colab's **Secrets** panel (key icon on the left sidebar) as `HF_TOKEN`.
4. Run **Runtime -> Run all**.
5. If Colab disconnects mid-training, reconnect and run **Runtime -> Run all** again — it will skip tokenization and resume from your latest checkpoint on Google Drive.
