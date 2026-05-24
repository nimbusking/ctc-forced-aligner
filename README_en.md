<p align="center">
  <a href="./README.md">中文</a> |
  <a href="./README_en.md">English</a>
</p>

<h1 align="center">Forced Alignment with Hugging Face CTC Models</h1>

<img src="https://github.blog/wp-content/uploads/2020/09/github-stars-logo_Color.png" alt="drawing" width="25"/> **Please, star the project on github (see top-right corner) if you appreciate my contribution to the community!**

This Python package provides an efficient way to perform forced alignment between text and audio using Hugging Face's pretrained models. It leverages the power of Wav2Vec2, HuBERT, and MMS models for accurate alignment, making it a powerful tool for creating speech corpuses.

### Description
Original repository: https://github.com/MahmoudAshraf97/ctc-forced-aligner
This repository contains my personal improvements specifically for generating subtitles by aligning audio with text transcripts in post-production and video editing workflows.

### Features
- **Atleast 5X less memory usage:** Improved implementation to use much less memory than TorchAudio forced alignment API.
- **Wide range of language support:** Works with multiple languages including English, Arabic, Russian, German, and 1126 more languages.
- **Flexibility in alignment granularity:** Choose between aligning on a sentence, word, or character level.
- **Customizable alignment parameters:** Control the frequency of `<star>` token insertion, merge threshold for segment merging, and more.
- **Integration with Hugging Face's models:** Leverage the power of pretrained Wav2Vec2, HuBERT, and MMS models for accurate alignment.
- **GPU acceleration:** Utilize your GPU for faster inference.
- **Output in JSON format:** Provides clear and structured alignment results for easy analysis and integration.


### Installation
`FFMPEG` is needed as prerequisite to use

#### Latest version from GitHub
```bash
pip install git+https://github.com/MahmoudAshraf97/ctc-forced-aligner.git
```
#### Installing locally from source
```bash
git clone https://github.com/MahmoudAshraf97/ctc-forced-aligner.git
cd ctc-forced-aligner
pip install -e .[dev]
```

### Usage

```bash
ctc-forced-aligner --audio_path "path/to/audio.wav" --text_path "path/to/text.txt" --language "eng" --romanize
```

<details>
<summary>Terminal Usage</summary>


### Arguments

| Argument | Description | Default |
|---|---|---|
| `--audio_path` | Path to the audio file | Required |
| `--text_path` | Path to the text file | Required |
| `--language` | Language in ISO 639-3 code | Required |
| `--romanize` | Enable romanization for non-latin scripts or for multilingual models regardless of the language, required when using the default model| False |
| `--split_size` | Alignment granularity: "sentence", "word", or "char" | "word" |
| `--star_frequency` | Frequency of `<star>` token: "segment" or "edges" | "edges" |
| `--merge_threshold` | Merge threshold for segment merging | 0.00 |
| `--alignment_model` | Name of the alignment model | [MahmoudAshraf/mms-300m-1130-forced-aligner](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner) |
| `--compute_dtype` | Compute dtype for inference | "float32" |
| `--batch_size` | Batch size for inference | 4 |
| `--window_size` | Window size in seconds for audio chunking | 30 |
| `--context_size` | Overlap between chunks in seconds | 2 |
| `--attn_implementation` | Attention implementation | "eager" |
| `--device` | Device to use for inference: "cuda" or "cpu" | "cuda" if available, else "cpu" |

### Examples

```bash
# Align an English audio file with the text file
ctc-forced-aligner --audio_path "english_audio.wav" --text_path "english_text.txt" --language "eng" --romanize

# Align a Russian audio file with romanized text
ctc-forced-aligner --audio_path "russian_audio.wav" --text_path "russian_text.txt" --language "rus" --romanize

# Align on a sentence level
ctc-forced-aligner --audio_path "audio.wav" --text_path "text.txt" --language "eng" --split_size "sentence" --romanize

# Align using a model with native vocabulary
ctc-forced-aligner --audio_path "audio.wav" --text_path "text.txt" --language "ara" --alignment_model "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
```

</details>


<details>
<summary>Python Usage</summary>
  
### Python Usage
```python
import torch
from ctc_forced_aligner import (
    load_audio,
    load_alignment_model,
    generate_emissions,
    preprocess_text,
    get_alignments,
    get_spans,
    postprocess_results,
)

audio_path = "your/audio/path"
text_path = "your/text/path"
language = "iso" # ISO-639-3 Language code
device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 16


alignment_model, alignment_tokenizer = load_alignment_model(
    device,
    dtype=torch.float16 if device == "cuda" else torch.float32,
)

audio_waveform = load_audio(audio_path, alignment_model.dtype, alignment_model.device)


with open(text_path, "r") as f:
    lines = f.readlines()
text = "".join(line for line in lines).replace("\n", " ").strip()

emissions, stride = generate_emissions(
    alignment_model, audio_waveform, batch_size=batch_size
)

tokens_starred, text_starred = preprocess_text(
    text,
    romanize=True,
    language=language,
)

segments, scores, blank_token = get_alignments(
    emissions,
    tokens_starred,
    alignment_tokenizer,
)

spans = get_spans(tokens_starred, segments, blank_token)

word_timestamps = postprocess_results(text_starred, spans, stride, scores)
```

</details>

### API Service (FastAPI)

This is a FastAPI-based forced alignment interface that supports fine-grained alignment of audio and text and generates SRT subtitles.

#### 1. Quick Deployment (Docker)

##### Prerequisites
- Docker and Docker Compose
- (Optional) NVIDIA GPU Driver and NVIDIA Container Toolkit (for GPU acceleration)

##### Deployment Steps
1. Copy the project to your server.
2. Execute the following in the project root:
   ```bash
   docker-compose up -d --build
   ```
3. The service will be available at `http://<Server_IP>:8000`.
4. Logs will be automatically saved in `logs/app.log` within the project directory.

#### 2. Interface Definition

##### Forced Alignment API
- **URL**: `/align`
- **Method**: `POST`
- **Content-Type**: `multipart/form-data`

###### Request Parameters (Form Data)
| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `audio` | File (bytes) | Yes | Audio file (supports mp3, wav, m4a, and other ffmpeg-supported formats) |
| `text` | File (bytes) | Yes | Text transcript file (UTF-8 encoded) |
| `language` | string | No | Language identifier, defaults to `cmn-script_hans` (Simplified Chinese) |

###### Response Example (JSON)
```json
{
  "status": "success",
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "srt": "1\n00:00:01,200 --> 00:00:04,500\nThis is the first subtitle line\n\n2\n00:00:04,800 --> 00:00:08,100\nThis is the second subtitle line\n"
}
```

#### 3. Python Client Example

You can use the following code to call the API remotely from your local machine:

```python
import requests

def remote_align(audio_path, text_path, api_url="http://<Server_IP>:8000/align"):
    files = {
        'audio': open(audio_path, 'rb'),
        'text': open(text_path, 'rb')
    }
    data = {
        'language': 'cmn-script_hans'
    }
    
    print(f"Sending request to {api_url}...")
    response = requests.post(api_url, files=files, data=data)
    
    if response.status_code == 200:
        result = response.json()
        print("Alignment successful!")
        return result['srt']
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None

if __name__ == "__main__":
    SRT_CONTENT = remote_align("test.wav", "test.txt")
    if SRT_CONTENT:
        with open("output.srt", "w", encoding="utf-8") as f:
            f.write(SRT_CONTENT)
        print("Subtitles saved as output.srt")
```

---

### Performance Optimization and Environment Configuration (NVIDIA GPU)

To fully leverage NVIDIA GPU (e.g., RTX 4080) performance for processing long audio, please refer to the following configuration and optimization notes.

#### 1. Installing PyTorch with CUDA Support

If the program shows `CUDA available: False` or falls back to CPU, it's usually because a CPU-only version of PyTorch is installed.

**Steps:**
1. Check your GPU driver and maximum supported CUDA version:
   ```bash
   nvidia-smi
   ```
2. Uninstall current PyTorch:
   ```bash
   pip uninstall torch torchvision torchaudio -y
   ```
3. Install the corresponding CUDA version of PyTorch (recommended CUDA 12.1 or 12.4):
   ```bash
   # Install version with CUDA 12.4 support (suitable for newer GPUs like RTX 40 series)
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```
4. Verify installation:
   ```python
   import torch
   print("CUDA available:", torch.cuda.is_available())
   print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
   ```

#### 2. Code Optimization for High-VRAM GPUs (e.g., RTX 4080 16GB)

When processing long audio (e.g., 1 hour), you must balance calculation speed and VRAM usage. If VRAM overflows into shared system memory, speed will drop drastically.

- **Fix dtype Loading Bug**: In `ctc_forced_aligner/alignment_utils.py`, ensure the model is loaded with `torch_dtype=dtype` to avoid loading in `float32`, which wastes memory.
- **Enable Flash Attention (SDPA)**: RTX 40 series supports hardware-level attention acceleration. Pass `attn_implementation="sdpa"` when calling `load_alignment_model`.
- **Balance Batch Size**: For 16GB VRAM, it's recommended to set `batch_size` to `12` or `24`.
- **Performance**: For a 1-hour wav audio with ~1300 subtitle lines, the processing time is under 1 minute with ~80% VRAM usage.
- **Immediate VRAM Cleanup**: In the inference loop, move results to CPU memory immediately after each batch calculation (`emissions_.cpu()`) to free up GPU space.

---

### Output

The alignment results will be saved to a file containing the following information in JSON format:

- **`text`**: The aligned text.
- **`segments`**: A list of segments, each containing the start and end time of the corresponding text segment.
<details>
<summary>JSON Example</summary>

```json
{
  "text": "This is a sample text to be aligned with the audio.",
  "segments": [
    {
      "start": 0.000,
      "end": 1.234,
      "text": "This"
    },
    {
      "start": 1.234,
      "end": 2.567,
      "text": "is"
    },
    {
      "start": 2.567,
      "end": 3.890,
      "text": "a"
    },
    {
      "start": 3.890,
      "end": 5.213,
      "text": "sample"
    },
    {
      "start": 5.213,
      "end": 6.536,
      "text": "text"
    },
    {
      "start": 6.536,
      "end": 7.859,
      "text": "to"
    },
    {
      "start": 7.859,
      "end": 9.182,
      "text": "be"
    },
    {
      "start": 9.182,
      "end": 10.405,
      "text": "aligned"
    },
    {
      "start": 10.405,
      "end": 11.728,
      "text": "with"
    },
    {
      "start": 11.728,
      "end": 13.051,
      "text": "the"
    },
    {
      "start": 13.051,
      "end": 14.374,
      "text": "audio."
    }
  ]
}
```
</details>



### Contributing

Contributions are welcome! Please feel free to open an issue or submit a pull request.

### License

This project is licensed under the BSD License, note that the default model has CC-BY-NC 4.0 License, so make sure to use a different model for commercial usage.

### Acknowledgements

This project is based on the work of FAIR MMS team.
