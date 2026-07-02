# Speech Model Inference & Evaluation Report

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
* **Model ID:** `openai/whisper-tiny`
* **Dataset ID:** `hf-internal-testing/librispeech_asr_dummy`
* **Processed Samples:** 30

### 1. Key Performance Metrics

| Metric | Value | Explanation |
| :--- | :--- | :--- |
| **Word Error Rate (Raw)** | `100.1821%` | Overall word error rate including casing/punctuation differences. |
| **Word Error Rate (Normalized)** | `11.4754%` | Word error rate computed after lowercasing and removing punctuation. |
| **Character Error Rate (Raw)** | `82.7844%` | Character error rate including casing/punctuation differences. |
| **Character Error Rate (Normalized)** | `5.2076%` | Character error rate after lowercasing and removing punctuation. |

### 2. Latency & Execution Speed

| Statistic | Latency per Sample (Seconds) |
| :--- | :--- |
| **Mean Latency** | `1.1694s` |
| **Median Latency** | `0.9996s` |
| **Standard Deviation** | `0.4699s` |
| **Minimum Latency** | `0.6381s` |
| **Maximum Latency** | `3.0290s` |
| **Total Pipeline Inference Time** | `35.0815s` |

### 3. Inference Samples Preview (First 15 Samples)

| Audio ID | Ground Truth | Prediction | Latency |
| :--- | :--- | :--- | :--- |
| 1272-128104-0000 | `MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL` | `Mr. Quilter is the apostle of the middle classes and we are glad to welcome his gospel.` | 1.3104s |
| 1272-128104-0001 | `NOR IS MISTER QUILTER'S MANNER LESS INTERESTING THAN HIS MATTER` | `Nor is Mr. Quilters' manner less interesting than his matter.` | 0.9723s |
| 1272-128104-0002 | `HE TELLS US THAT AT THIS FESTIVE SEASON OF THE YEAR WITH CHRISTMAS AND ROAST BEEF LOOMING BEFORE US SIMILES DRAWN FROM EATING AND ITS RESULTS OCCUR MOST READILY TO THE MIND` | `He tells us that at this festive season of the year with Christmas and roast beef looming before us, similarly drawn from eating and its results occur most readily to the mind.` | 1.5511s |
| 1272-128104-0003 | `HE HAS GRAVE DOUBTS WHETHER SIR FREDERICK LEIGHTON'S WORK IS REALLY GREEK AFTER ALL AND CAN DISCOVER IN IT BUT LITTLE OF ROCKY ITHACA` | `He has grave doubts whether Sir Frederick Layton's work is really Greek after all and can discover in it but little of Rocky Ithaca.` | 1.3724s |
| 1272-128104-0004 | `LINNELL'S PICTURES ARE A SORT OF UP GUARDS AND AT EM PAINTINGS AND MASON'S EXQUISITE IDYLLS ARE AS NATIONAL AS A JINGO POEM MISTER BIRKET FOSTER'S LANDSCAPES SMILE AT ONE MUCH IN THE SAME WAY THAT MISTER CARKER USED TO FLASH HIS TEETH AND MISTER JOHN COLLIER GIVES HIS SITTER A CHEERFUL SLAP ON THE BACK BEFORE HE SAYS LIKE A SHAMPOOER IN A TURKISH BATH NEXT MAN` | `Lennils, pictures are a sort of upguards and atom paintings, and Mason's exquisite Idols are as national as a jingo poem. Mr. Birkut Foster's landscapes smile at one much in the same way that Mr. Karker used to flash his teeth. And Mr. John Colier gives his sitter a cheerful slap on the back before he says, like a shampoo or a turkish bath, next man,` | 3.0290s |
| 1272-128104-0005 | `IT IS OBVIOUSLY UNNECESSARY FOR US TO POINT OUT HOW LUMINOUS THESE CRITICISMS ARE HOW DELICATE IN EXPRESSION` | `It is obviously unnecessary for us to point out how luminous these criticisms are, how delicate and expression.` | 1.0576s |
| 1272-128104-0006 | `ON THE GENERAL PRINCIPLES OF ART MISTER QUILTER WRITES WITH EQUAL LUCIDITY` | `On the general principles of art and Mr. Quilter writes with equal lucidity.` | 0.9978s |
| 1272-128104-0007 | `PAINTING HE TELLS US IS OF A DIFFERENT QUALITY TO MATHEMATICS AND FINISH IN ART IS ADDING MORE FACT` | `Painting he tells us is of a different quality to mathematics and finish in art is adding more effect.` | 1.1220s |
| 1272-128104-0008 | `AS FOR ETCHINGS THEY ARE OF TWO KINDS BRITISH AND FOREIGN` | `As for etchings, there are two kinds, British and foreign.` | 0.9465s |
| 1272-128104-0009 | `HE LAMENTS MOST BITTERLY THE DIVORCE THAT HAS BEEN MADE BETWEEN DECORATIVE ART AND WHAT WE USUALLY CALL PICTURES MAKES THE CUSTOMARY APPEAL TO THE LAST JUDGMENT AND REMINDS US THAT IN THE GREAT DAYS OF ART MICHAEL ANGELO WAS THE FURNISHING UPHOLSTERER` | `He laments most bitterly the divorce that has been made between decorative art and what we usually call pictures makes a customary appeal to the last judgment and reminds us that in the great days of art Michael Angelov was the furnishing apostorer.` | 1.9507s |
| 1272-128104-0010 | `NEAR THE FIRE AND THE ORNAMENTS FRED BROUGHT HOME FROM INDIA ON THE MANTEL BOARD` | `Near the fire, any ornaments Fred brought home from India on the mental board.` | 0.9875s |
| 1272-128104-0011 | `IN FACT HE IS QUITE SEVERE ON MISTER RUSKIN FOR NOT RECOGNISING THAT A PICTURE SHOULD DENOTE THE FRAILTY OF MAN AND REMARKS WITH PLEASING COURTESY AND FELICITOUS GRACE THAT MANY PHASES OF FEELING` | `In fact, he is quite severe on Mr. Ruskin, for not recognizing that a picture should denote the frailty of man. And remarks with pleasing courtesy and falseness graced that many phases of feeling` | 1.6594s |
| 1272-128104-0012 | `ONLY UNFORTUNATELY HIS OWN WORK NEVER DOES GET GOOD` | `Only, unfortunately, his own work never does get good.` | 0.8871s |
| 1272-128104-0013 | `MISTER QUILTER HAS MISSED HIS CHANCE FOR HE HAS FAILED EVEN TO MAKE HIMSELF THE TUPPER OF PAINTING` | `Mr. Kulter has missed his chance, for he has failed even to make himself the tougher of painting.` | 1.1180s |
| 1272-128104-0014 | `BY HARRY QUILTER M A` | `by Harry Quilter MA.` | 0.6706s |

---

## Part 3: Findings & Analysis
1. **Raw vs. Normalized Metrics:** We observe that **Normalized WER/CER** is typically lower Raw WER/CER. This is because normalization strips punctuation and casing differences (e.g. "HELLO" vs "hello,"), which is standard practice in ASR evaluation to avoid penalizing stylistic differences.
2. **Speed-Accuracy Trade-off:** Autoregressive models like Whisper provide high accuracy at the cost of execution time, especially on CPU resources where decoding latency is non-trivial. Smaller variants (e.g. `whisper-tiny`) significantly reduce latency while retaining strong recognition accuracy.
