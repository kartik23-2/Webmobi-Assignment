import logging
import numpy as np
import jiwer
import re
import string

logger = logging.getLogger(__name__)

def normalize_text(text: str) -> str:
    """
    Standard text normalization for speech recognition evaluation:
    - Lowercase all characters
    - Remove punctuation (e.g. commas, periods, question marks)
    - Replace multiple consecutive whitespaces with a single space
    - Strip leading/trailing whitespaces
    """
    if not text:
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def compute_metrics(predictions, references, latencies):
    """
    Computes ASR metrics (WER, CER) and latency statistics.
    
    Args:
        predictions: List of predicted transcription strings.
        references: List of ground-truth transcription strings.
        latencies: List of execution times (seconds) for each sample.
        
    Returns:
        A dictionary containing ASR and speed performance metrics.
    """
    num_samples = len(predictions)
    if num_samples == 0:
        logger.error("No predictions to evaluate.")
        return {}
        
    # Standardize empty or None predictions to empty strings
    clean_preds = [p if p is not None else "" for p in predictions]
    clean_refs = [r if r is not None else "" for r in references]
    
    # Compute normalized text for robust comparison
    norm_preds = [normalize_text(p) for p in clean_preds]
    norm_refs = [normalize_text(r) for r in clean_refs]
    
    # Calculate Word Error Rate (WER) and Character Error Rate (CER)
    try:
        # Avoid division by zero if all references are empty
        non_empty_refs = [r for r in clean_refs if r.strip() != ""]
        if not non_empty_refs:
            logger.warning("All reference sentences are empty. Metric calculations might be invalid.")
            raw_wer = 1.0
            raw_cer = 1.0
        else:
            raw_wer = jiwer.wer(clean_refs, clean_preds)
            raw_cer = jiwer.cer(clean_refs, clean_preds)
    except Exception as e:
        logger.error(f"Error computing raw metrics: {e}")
        raw_wer = 1.0
        raw_cer = 1.0

    try:
        non_empty_norm_refs = [r for r in norm_refs if r.strip() != ""]
        if not non_empty_norm_refs:
            norm_wer = 1.0
            norm_cer = 1.0
        else:
            norm_wer = jiwer.wer(norm_refs, norm_preds)
            norm_cer = jiwer.cer(norm_refs, norm_preds)
    except Exception as e:
        logger.error(f"Error computing normalized metrics: {e}")
        norm_wer = 1.0
        norm_cer = 1.0

    # Calculate latency statistics
    l_arr = np.array(latencies)
    mean_lat = float(np.mean(l_arr))
    std_lat = float(np.std(l_arr))
    med_lat = float(np.median(l_arr))
    min_lat = float(np.min(l_arr))
    max_lat = float(np.max(l_arr))
    total_time = float(np.sum(l_arr))
    
    metrics = {
        "num_processed_samples": num_samples,
        "raw_wer": raw_wer,
        "raw_cer": raw_cer,
        "normalized_wer": norm_wer,
        "normalized_cer": norm_cer,
        "latency_stats": {
            "mean_seconds": mean_lat,
            "std_seconds": std_lat,
            "median_seconds": med_lat,
            "min_seconds": min_lat,
            "max_seconds": max_lat,
            "total_seconds": total_time
        }
    }
    
    logger.info(f"WER (Raw): {raw_wer:.4f} | WER (Normalized): {norm_wer:.4f}")
    logger.info(f"Mean Latency: {mean_lat:.4f} seconds/sample")
    
    return metrics
