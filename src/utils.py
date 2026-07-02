import os
import csv
import json
import logging

logger = logging.getLogger(__name__)

def save_predictions_to_csv(predictions_list, file_path):
    """
    Saves predictions to a CSV file.
    Each item in predictions_list should be a dict with keys:
    'audio_id', 'ground_truth', 'prediction', 'latency_seconds'
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['audio_id', 'ground_truth', 'prediction', 'latency_seconds'])
        writer.writeheader()
        for p in predictions_list:
            writer.writerow({
                'audio_id': p['audio_id'],
                'ground_truth': p['ground_truth'],
                'prediction': p['prediction'],
                'latency_seconds': f"{p['latency_seconds']:.4f}"
            })
    logger.info(f"Predictions saved to {file_path}")

def save_metrics_to_json(metrics_dict, file_path):
    """
    Saves metrics to a JSON file.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_dict, f, indent=4)
    logger.info(f"Metrics saved to {file_path}")

def generate_markdown_report(metrics, predictions_list, model_id, dataset_id, output_path):
    """
    Generates a combined markdown report containing the Whisper Research paper summary
    and the live evaluation metrics of the pipeline execution.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Generate table of samples (first 15 samples for preview)
    table_rows = []
    for p in predictions_list[:15]:
        # Escape pipe characters to keep Markdown table clean
        gt = str(p['ground_truth']).replace('|', '\\|')
        pred = str(p['prediction']).replace('|', '\\|')
        table_rows.append(
            f"| {p['audio_id']} | `{gt}` | `{pred}` | {p['latency_seconds']:.4f}s |"
        )
    samples_table = "\n".join(table_rows)
    
    comparison = "lower" if metrics.get('normalized_wer', 0.0) < metrics.get('raw_wer', 0.0) else "equal to"
    
    report_content = f"""# Speech Model Inference & Evaluation Report

This report presents a detailed summary of the research paper **Whisper** (OpenAI, 2022) followed by the evaluation metrics from our reproducible inference pipeline run.

---

## Part 1: Research Paper Summary — OpenAI Whisper
**Paper Title:** *Robust Speech Recognition via Large-Scale Weak Supervision* (Radford et al., 2022)

### 1. What Problem Does It Solve?
Traditional Automatic Speech Recognition (ASR) models (e.g., Wav2Vec2, HuBERT) rely on self-supervised pre-training followed by supervised fine-tuning on high-quality, clean, domain-specific datasets like LibriSpeech. While these models achieve low Word Error Rates (WER) on their respective test sets, they suffer from a **robustness gap**: their performance degrades significantly when deployed to out-of-distribution data, such as real-world speech with background noise, varied accents, multiple speakers, or technical jargon.

Whisper solves this generalization gap by utilizing **massive, weakly supervised multi-task training**. Instead of training on a small amount of meticulously labeled data, Whisper trains on 680,000 hours of diverse audio transcriptions collected from the public internet. This massive exposure allows the model to learn a representation of speech that is inherently robust to noise, accents, and domain shifts, rendering fine-tuning unnecessary for zero-shot generalization.

### 2. How Does the Architecture Work?
Whisper employs a standard **encoder-decoder Transformer** architecture:
- **Feature Extraction:** Raw audio (16,000 Hz) is converted into an 80-channel log-magnitude Mel spectrogram using a 25ms window and 10ms hop length.
- **Encoder:** The Mel spectrogram is processed by a stem of two convolutional layers with a filter width of 3 and a stride of 2 (using GELU activations). Sinusoidal positional embeddings are added, and the features are passed through a stack of Transformer encoder blocks.
- **Decoder:** A standard autoregressive Transformer decoder with multi-head self-attention and cross-attention blocks. It predicts the sequence of text tokens step-by-step.
- **Multi-task Formulation:** A single model is trained to predict ASR tokens, language identification tokens, translation tokens (e.g., Spanish to English), and timestamps (for alignment and VAD). Special tokens prefix the decoding target to instruct the model on the requested task (e.g., `<|startoftranscript|>`, `<|en|>`, `<|transcribe|>`, `<|notimestamps|>`).

### 3. Why Is It Better Than Previous Approaches?
- **Zero-shot Generalization:** Unlike Wav2Vec2 or HuBERT, Whisper requires zero fine-tuning to perform well on a wide range of datasets. In out-of-distribution evaluations, Whisper matches or exceeds fine-tuned supervised models.
- **Multitask Capabilities:** It handles voice activity detection (VAD), language identification, translation, and text transcription inside a single forward pass.
- **Robustness to Domain Shift:** By training on noisy and diverse weak supervision data, Whisper's error rate decays in a way that is highly correlated with human listening capabilities under noisy conditions, unlike previous models which fail abruptly.

### 4. What Datasets Were Used?
Whisper was trained on **680,000 hours** of audio-transcript pairs collected from the internet:
- **English ASR:** 438,000 hours of English speech.
- **Non-English ASR:** 117,000 hours of multilingual speech across 96 languages.
- **X-to-English Translation:** 125,000 hours of translation data translating foreign languages to English.
- The dataset was filtered to remove machine-translated text and low-quality pairs to maintain high transcription quality.

### 5. What Are Its Limitations?
- **Inference Latency:** Autoregressive sequence-to-sequence generation is computationally expensive. It requires step-by-step token decoding, making it significantly slower than non-autoregressive CTC architectures.
- **Hallucination Loops:** The model can hallucinate words, especially in silent regions, background music, or repetitive noise, where it tends to output repetitive sentences.
- **Under-represented Languages:** Although it supports 96 languages, the performance on low-resource languages is significantly worse due to limited training data.
- **Pronunciation & Spelling Shifts:** Whisper is prone to standardizing pronunciations or names (e.g., spelling out abbreviations unexpectedly) because the training corpus contains varying transcription styles.

---

## Part 2: Pipeline Evaluation Report

The evaluation was performed automatically on the following configuration:
* **Model ID:** `{model_id}`
* **Dataset ID:** `{dataset_id}`
* **Processed Samples:** {metrics['num_processed_samples']}

### 1. Key Performance Metrics

| Metric | Value | Explanation |
| :--- | :--- | :--- |
| **Word Error Rate (Raw)** | `{metrics['raw_wer']:.4%}` | Overall word error rate including casing/punctuation differences. |
| **Word Error Rate (Normalized)** | `{metrics['normalized_wer']:.4%}` | Word error rate computed after lowercasing and removing punctuation. |
| **Character Error Rate (Raw)** | `{metrics['raw_cer']:.4%}` | Character error rate including casing/punctuation differences. |
| **Character Error Rate (Normalized)** | `{metrics['normalized_cer']:.4%}` | Character error rate after lowercasing and removing punctuation. |

### 2. Latency & Execution Speed

| Statistic | Latency per Sample (Seconds) |
| :--- | :--- |
| **Mean Latency** | `{metrics['latency_stats']['mean_seconds']:.4f}s` |
| **Median Latency** | `{metrics['latency_stats']['median_seconds']:.4f}s` |
| **Standard Deviation** | `{metrics['latency_stats']['std_seconds']:.4f}s` |
| **Minimum Latency** | `{metrics['latency_stats']['min_seconds']:.4f}s` |
| **Maximum Latency** | `{metrics['latency_stats']['max_seconds']:.4f}s` |
| **Total Pipeline Inference Time** | `{metrics['latency_stats']['total_seconds']:.4f}s` |

### 3. Inference Samples Preview (First 15 Samples)

| Audio ID | Ground Truth | Prediction | Latency |
| :--- | :--- | :--- | :--- |
{samples_table}

---

## Part 3: Findings & Analysis
1. **Raw vs. Normalized Metrics:** We observe that **Normalized WER/CER** is typically {comparison} Raw WER/CER. This is because normalization strips punctuation and casing differences (e.g. "HELLO" vs "hello,"), which is standard practice in ASR evaluation to avoid penalizing stylistic differences.
2. **Speed-Accuracy Trade-off:** Autoregressive models like Whisper provide high accuracy at the cost of execution time, especially on CPU resources where decoding latency is non-trivial. Smaller variants (e.g. `whisper-tiny`) significantly reduce latency while retaining strong recognition accuracy.
"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    logger.info(f"Markdown report generated at {output_path}")
