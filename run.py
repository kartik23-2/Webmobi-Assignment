import os
import argparse
import logging
from tqdm import tqdm

from src.data import load_speech_dataset
from src.model import SpeechRecognizer
from src.evaluation import compute_metrics
from src.utils import save_predictions_to_csv, save_metrics_to_json, generate_markdown_report

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler()
        ]
    )

def main():
    setup_logging()
    logger = logging.getLogger("run_pipeline")
    
    parser = argparse.ArgumentParser(description="Reproducible Speech Inference and Evaluation Pipeline")
    parser.add_argument("--model_id", type=str, default="openai/whisper-tiny",
                        help="Hugging Face model ID (e.g. openai/whisper-tiny, facebook/wav2vec2-base-960h, openai/whisper-small)")
    parser.add_argument("--dataset_id", type=str, default="hf-internal-testing/librispeech_asr_dummy",
                        help="Hugging Face dataset ID")
    parser.add_argument("--split", type=str, default="validation",
                        help="Dataset split to evaluate on")
    parser.add_argument("--num_samples", type=int, default=30,
                        help="Number of samples to evaluate on (e.g. 20-50)")
    parser.add_argument("--no_streaming", action="store_true",
                        help="Disable streaming mode for Hugging Face datasets (not recommended for large datasets)")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory to save evaluation outputs")
    
    args = parser.parse_args()
    
    logger.info("Starting Speech Recognition Evaluation Pipeline...")
    logger.info(f"Model: {args.model_id}")
    logger.info(f"Dataset: {args.dataset_id} (Split: {args.split})")
    logger.info(f"Number of samples to evaluate: {args.num_samples}")
    
    # 1. Load Dataset
    samples = load_speech_dataset(
        dataset_id=args.dataset_id,
        split=args.split,
        num_samples=args.num_samples,
        streaming=not args.no_streaming
    )
    
    if not samples:
        logger.error("No samples loaded. Exiting pipeline.")
        return
        
    # 2. Load Model
    recognizer = SpeechRecognizer(model_id=args.model_id)
    
    # 3. Inference loop
    predictions_list = []
    predictions_text = []
    references_text = []
    latencies = []
    
    logger.info("Starting inference on speech samples...")
    for idx, sample in enumerate(tqdm(samples, desc="Transcribing audio")):
        audio_array = sample["audio_array"]
        sampling_rate = sample["sampling_rate"]
        ground_truth = sample["ground_truth"]
        audio_id = sample["audio_id"]
        
        if audio_array is None or len(audio_array) == 0:
            logger.warning(f"Skipping sample {audio_id} due to empty audio waveform.")
            continue
            
        try:
            pred_text, latency = recognizer.transcribe(audio_array, sampling_rate=sampling_rate)
            
            predictions_list.append({
                "audio_id": audio_id,
                "ground_truth": ground_truth,
                "prediction": pred_text,
                "latency_seconds": latency
            })
            predictions_text.append(pred_text)
            references_text.append(ground_truth)
            latencies.append(latency)
        except Exception as e:
            logger.error(f"Error processing sample {audio_id}: {e}")
            
    logger.info("Inference complete. Computing evaluation metrics...")
    
    # 4. Evaluation
    metrics = compute_metrics(
        predictions=predictions_text,
        references=references_text,
        latencies=latencies
    )
    
    # 5. Save Results
    os.makedirs(args.output_dir, exist_ok=True)
    
    predictions_csv_path = os.path.join(args.output_dir, "predictions.csv")
    metrics_json_path = os.path.join(args.output_dir, "metrics.json")
    report_md_path = os.path.join(args.output_dir, "report.md")
    
    save_predictions_to_csv(predictions_list, predictions_csv_path)
    save_metrics_to_json(metrics, metrics_json_path)
    generate_markdown_report(
        metrics=metrics,
        predictions_list=predictions_list,
        model_id=args.model_id,
        dataset_id=args.dataset_id,
        output_path=report_md_path
    )
    
    logger.info("=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info(f"Results stored in folder: {args.output_dir}")
    logger.info(f"- Predictions CSV: {predictions_csv_path}")
    logger.info(f"- Metrics JSON: {metrics_json_path}")
    logger.info(f"- Report Markdown: {report_md_path}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
