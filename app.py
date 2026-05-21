import os
import re
import torch
import datetime
import logging
import uuid
import tempfile
from logging.handlers import RotatingFileHandler
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from ctc_forced_aligner import (
    load_audio,
    load_alignment_model,
    generate_emissions,
    preprocess_text,
    get_alignments,
    get_spans,
    postprocess_results,
)

# --- Logging Setup ---
LOG_FILE = os.getenv("LOG_FILE", "app.log")
# Ensure the directory exists
log_dir = os.path.dirname(LOG_FILE)
if log_dir and not os.path.exists(log_dir):
    os.makedirs(log_dir)
logger = logging.getLogger("ctc_aligner_api")
logger.setLevel(logging.INFO)

# Create a rotating file handler (10MB per file, keep 5 backups)
handler = RotatingFileHandler(LOG_FILE, maxBytes=10*1024*1024, backupCount=5, encoding='utf-8')
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

# Also log to console
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

app = FastAPI(title="CTC Forced Aligner API")

# --- Global Model Variables ---
# Preload model to avoid loading it on every request
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Initializing model on {DEVICE}...")
try:
    alignment_model, alignment_tokenizer = load_alignment_model(
        DEVICE,
        dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    )
    logger.info("Model loaded successfully.")
except Exception as e:
    logger.error(f"Failed to load model: {str(e)}")
    raise e

def ms_to_srt_time(sec):
    """Convert seconds to SRT standard time format (HH:MM:SS,mmm)"""
    td = datetime.timedelta(seconds=sec)
    time_str = str(td)
    if '.' in time_str:
        time_str, micro = time_str.split('.')
        ms_str = micro[:3].ljust(3, '0')
    else:
        ms_str = "000"
    if len(time_str.split(':')[0]) == 1:
        time_str = "0" + time_str
    return f"{time_str},{ms_str}"

@app.post("/align")
async def align_endpoint(
    audio: UploadFile = File(...),
    text: UploadFile = File(...),
    language: str = Form("cmn-script_hans")
):
    request_id = str(uuid.uuid4())
    logger.info(f"[{request_id}] Received alignment request. Language: {language}")
    
    temp_audio_path = None
    
    try:
        # 1. Save audio to temp file (since load_audio expects a path for ffmpeg)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
            content = await audio.read()
            tmp_audio.write(content)
            temp_audio_path = tmp_audio.name
        
        # 2. Read text content
        text_content = (await text.read()).decode('utf-8')
        original_lines = [line.strip() for line in text_content.splitlines() if line.strip()]
        
        logger.info(f"[{request_id}] Audio saved to {temp_audio_path}. Processing text...")

        # 3. Load audio waveform
        logger.info(f"[{request_id}] Loading audio from {temp_audio_path}...")
        audio_waveform = load_audio(temp_audio_path, alignment_model.dtype, alignment_model.device)
        logger.info(f"[{request_id}] Audio loaded. Waveform shape: {audio_waveform.shape}")

        # 4. Generate emissions
        logger.info(f"[{request_id}] Generating emissions (batch_size=4)...")
        emissions, stride = generate_emissions(
            alignment_model, audio_waveform, batch_size=4
        )
        logger.info(f"[{request_id}] Emissions generated. Shape: {emissions.shape}")

        # 5. Preprocess text
        logger.info(f"[{request_id}] Preprocessing text...")
        tokens_starred, text_starred = preprocess_text(
            text_content,
            romanize=True,
            language=language,
            split_size="char" if "cmn" in language else "word",
        )
        logger.info(f"[{request_id}] Text preprocessed. Tokens count: {len(tokens_starred)}")

        # 6. Get alignments
        logger.info(f"[{request_id}] Running alignment algorithm...")
        segments, scores, blank_id = get_alignments(
            emissions,
            tokens_starred,
            alignment_tokenizer,
        )
        logger.info(f"[{request_id}] Alignment completed. Segments count: {len(segments)}")

        # 7. Get spans and timestamps
        logger.info(f"[{request_id}] Extracting spans and timestamps...")
        spans = get_spans(tokens_starred, segments, blank_id)
        word_timestamps = postprocess_results(text_starred, spans, stride, scores)
        logger.info(f"[{request_id}] Post-processing finished.")

        # 8. Generate SRT content
        srt_lines = []
        char_cursor = 0
        for i, line_text in enumerate(original_lines):
            start_pos = text_content.find(line_text, char_cursor)
            if start_pos == -1:
                start_pos = text_content.find(line_text)
                if start_pos == -1:
                    continue
            
            end_pos = start_pos + len(line_text)
            
            try:
                line_start_sec = word_timestamps[start_pos]["start"]
                line_end_sec = word_timestamps[end_pos - 1]["end"]
                
                srt_lines.append(f"{i + 1}")
                srt_lines.append(f"{ms_to_srt_time(line_start_sec)} --> {ms_to_srt_time(line_end_sec)}")
                srt_lines.append(f"{line_text}\n")
            except IndexError:
                logger.warning(f"[{request_id}] Alignment ended prematurely for line {i+1}")
                break
            
            char_cursor = end_pos

        logger.info(f"[{request_id}] Alignment completed successfully.")
        return JSONResponse(content={
            "status": "success",
            "request_id": request_id,
            "srt": "\n".join(srt_lines)
        })

    except Exception as e:
        logger.error(f"[{request_id}] Error during alignment: {str(e)}", exc_info=True)
        return JSONResponse(status_code=500, content={
            "status": "error",
            "request_id": request_id,
            "detail": str(e)
        })
    finally:
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "device": DEVICE}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
