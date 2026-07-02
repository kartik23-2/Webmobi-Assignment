import time
import torch
import logging
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, AutoModelForCTC, AutoConfig

logger = logging.getLogger(__name__)

class SpeechRecognizer:
    def __init__(self, model_id: str):
        """
        Loads the Hugging Face speech model and its corresponding processor/tokenizer.
        Works for both Seq2Seq (Whisper) and CTC (Wav2Vec2, HuBERT) architectures.
        """
        logger.info(f"Loading speech recognizer for: {model_id}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        # Load the configuration to detect model type
        logger.info("Fetching model config...")
        config = AutoConfig.from_pretrained(model_id)
        self.model_type = getattr(config, "model_type", "").lower()
        
        # Load the processor/tokenizer
        logger.info("Loading processor...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        
        # Determine and load the correct model class
        if self.model_type == "whisper":
            logger.info("Whisper model detected. Loading AutoModelForSpeechSeq2Seq...")
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id, 
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
        else:
            logger.info(f"CTC model detected ({self.model_type}). Loading AutoModelForCTC...")
            self.model = AutoModelForCTC.from_pretrained(
                model_id,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            
        self.model.to(self.device)
        self.model.eval()
        logger.info("Model loaded successfully.")
        
    def transcribe(self, audio_array, sampling_rate: int = 16000):
        """
        Transcribes the input audio array and records transcription time.
        
        Args:
            audio_array: A 1D numpy array of the audio waveform.
            sampling_rate: The sampling rate of the input audio (should be 16000).
            
        Returns:
            A tuple of (predicted_text, latency_seconds).
        """
        t0 = time.time()
        
        # Extract features/values using the processor
        inputs = self.processor(
            audio_array, 
            sampling_rate=sampling_rate, 
            return_tensors="pt"
        )
        
        # Move inputs to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            if "input_features" in inputs:
                # Whisper / Seq2Seq model decoding
                predicted_ids = self.model.generate(
                    inputs["input_features"], 
                    max_new_tokens=128
                )
                # Decode to string
                prediction = self.processor.batch_decode(
                    predicted_ids, 
                    skip_special_tokens=True
                )[0]
            elif "input_values" in inputs:
                # Wav2Vec2 / HuBERT CTC model decoding
                logits = self.model(inputs["input_values"]).logits
                predicted_ids = torch.argmax(logits, dim=-1)
                # Decode to string
                prediction = self.processor.batch_decode(predicted_ids)[0]
            else:
                raise ValueError("Model inputs are not formatted correctly. Expected 'input_features' or 'input_values'.")
                
        latency = time.time() - t0
        
        # Post-process prediction text (standardize spacing)
        prediction = " ".join(prediction.strip().split())
        
        return prediction, latency
