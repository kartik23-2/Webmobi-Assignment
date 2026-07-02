import io
import logging
import soundfile as sf
import librosa
from datasets import load_dataset, Audio

logger = logging.getLogger(__name__)

def decode_audio_sample(audio_dict):
    """
    Manually decodes an audio dictionary containing bytes or path.
    """
    audio_bytes = audio_dict.get("bytes")
    audio_path = audio_dict.get("path")
    
    if audio_bytes is not None:
        data, samplerate = sf.read(io.BytesIO(audio_bytes))
    elif audio_path is not None:
        data, samplerate = sf.read(audio_path)
    else:
        raise ValueError("Audio dictionary does not contain bytes or path.")
        
    # If stereo, convert to mono
    if len(data.shape) > 1:
        data = data.mean(axis=1)
        
    # Resample to 16000 Hz if needed
    if samplerate != 16000:
        data = librosa.resample(data, orig_sr=samplerate, target_sr=16000)
        samplerate = 16000
        
    return data, samplerate

def load_speech_dataset(dataset_id: str, split: str = "validation", num_samples: int = 30, streaming: bool = True):
    """
    Loads a speech dataset from Hugging Face.
    
    Args:
        dataset_id: HF dataset identifier.
        split: The dataset split (e.g. 'validation', 'test').
        num_samples: Number of samples to fetch.
        streaming: If True, streams the dataset instead of downloading it entirely.
        
    Returns:
        A list of dicts, each with keys:
            - 'audio_id': Unique identifier for the audio sample
            - 'audio_array': Numpy array of the audio signal resampled to 16kHz
            - 'sampling_rate': Sampling rate of the audio (16000)
            - 'ground_truth': The target transcription text
    """
    logger.info(f"Loading dataset: {dataset_id} (split: {split}, streaming: {streaming})")
    
    is_dummy = dataset_id == "hf-internal-testing/librispeech_asr_dummy"
    use_streaming = streaming and not is_dummy
    
    config_name = None
    if "librispeech" in dataset_id.lower():
        config_name = "clean"
    
    try:
        if use_streaming:
            dataset = load_dataset(dataset_id, config_name, split=split, streaming=True)
            # Disable automatic decoding
            dataset = dataset.cast_column("audio", Audio(decode=False))
            raw_samples = list(dataset.take(num_samples))
        else:
            dataset = load_dataset(dataset_id, config_name, split=split)
            # Disable automatic decoding
            dataset = dataset.cast_column("audio", Audio(decode=False))
            max_idx = min(num_samples, len(dataset))
            raw_samples = [dataset[i] for i in range(max_idx)]
            
    except Exception as e:
        logger.warning(f"Failed to load dataset {dataset_id} with config {config_name}: {e}")
        logger.info("Falling back to 'hf-internal-testing/librispeech_asr_dummy' validation split.")
        dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
        dataset = dataset.cast_column("audio", Audio(decode=False))
        max_idx = min(num_samples, len(dataset))
        raw_samples = [dataset[i] for i in range(max_idx)]
        
    processed_samples = []
    for idx, sample in enumerate(raw_samples):
        # Extract ID
        audio_id = sample.get("id", f"sample_{idx:04d}")
        
        # Extract ground truth text
        text_keys = ["text", "transcript", "sentence", "transcription"]
        ground_truth = ""
        for key in text_keys:
            if key in sample and sample[key]:
                ground_truth = sample[key]
                break
                
        # Extract and decode audio details
        audio_data = sample.get("audio", {})
        try:
            audio_array, sampling_rate = decode_audio_sample(audio_data)
        except Exception as e:
            logger.error(f"Failed to decode audio for sample {audio_id}: {e}")
            continue
        
        processed_samples.append({
            "audio_id": audio_id,
            "audio_array": audio_array,
            "sampling_rate": sampling_rate,
            "ground_truth": ground_truth
        })
        
    logger.info(f"Successfully processed {len(processed_samples)} audio samples.")
    return processed_samples
