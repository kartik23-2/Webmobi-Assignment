# Speech Model Inference & Evaluation Pipeline

A fully reproducible evaluation and inference pipeline for Hugging Face speech recognition models. This project demonstrates how to download pre-trained speech models, run evaluation on public datasets, measure character/word error rates (WER/CER), profile model latency, and compile a structured report.

## Project Structure

```
.
├── README.md                 # Project instructions and usage guide
├── requirements.txt          # Python dependencies
├── run.py                    # Main pipeline entrypoint script
├── src/                      # Source code package
│   ├── __init__.py           # Package initializer
│   ├── data.py               # Dataset loading and manual audio decoding
│   ├── model.py              # Model loading wrapper for CTC & Seq2Seq
│   ├── evaluation.py         # WER, CER, and latency metric calculations
│   └── utils.py              # Exporting CSV, JSON, and report generation
└── results/                  # Generated evaluation outputs
    ├── predictions.csv       # Table of predictions, references, and latencies
    ├── metrics.json          # Overall summary statistics (WER, CER, Speed)
    └── report.md             # Research summary & pipeline evaluation report
```

---

## Getting Started

### 1. Install Dependencies

Install the required python packages using pip:

```bash
pip install -r requirements.txt
```

*Note: This pipeline includes manual audio decoding using `soundfile` and `librosa` to avoid binary OS-specific issues associated with `torchcodec`.*

### 2. Run the Evaluation Pipeline

You can run the entire pipeline end-to-end with the following command:

```bash
python run.py --model_id openai/whisper-tiny --num_samples 30
```

#### CLI Parameters:
* `--model_id`: The Hugging Face model identifier. Supported choices include `openai/whisper-tiny`, `openai/whisper-small`, `facebook/wav2vec2-base-960h`, etc. (Default: `openai/whisper-tiny`).
* `--dataset_id`: The speech dataset to load from Hugging Face Hub (Default: `hf-internal-testing/librispeech_asr_dummy`).
* `--split`: The dataset split to run inference on (Default: `validation`).
* `--num_samples`: The number of audio files to evaluate on (Default: `30`, range: `20` to `50`).
* `--output_dir`: Folder where output artifacts are written (Default: `results`).
* `--no_streaming`: Add this flag to download the entire dataset rather than streaming it.

---

## Output Artifacts

Upon running `python run.py`, the following outputs are generated inside the `results/` folder:

1. **`predictions.csv`**:
   Contains transcript pairs for every sample.
   * Columns: `audio_id`, `ground_truth`, `prediction`, `latency_seconds`
2. **`metrics.json`**:
   Summary statistics of both speed and accuracy.
   * Includes: Raw and Normalized Word Error Rate (WER) and Character Error Rate (CER), mean, median, min, max, and standard deviation of inference latency.
3. **`report.md`**:
   A comprehensive report including:
   * **Research Summary**: A detailed 1-2 page explanation of the OpenAI Whisper architecture, its training dataset, problem formulation, and limitations.
   * **Evaluation Summary**: A human-readable display of live performance metrics and inference samples.
