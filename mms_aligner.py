import os
import re
import torch
import datetime
from ctc_forced_aligner import (
    load_audio,
    load_alignment_model,
    generate_emissions,
    preprocess_text,
    get_alignments,
    get_spans,
    postprocess_results,
)


def ms_to_srt_time(sec):
    """将秒数转换为 SRT 标准时间格式 (HH:MM:SS,mmm)"""
    td = datetime.timedelta(seconds=sec)
    time_str = str(td)

    # 处理毫秒部分
    if '.' in time_str:
        time_str, micro = time_str.split('.')
        ms_str = micro[:3]
    else:
        ms_str = "000"

    # 补齐两位数小时格式 (如 0:01:02 -> 00:01:02)
    if len(time_str.split(':')[0]) == 1:
        time_str = "0" + time_str

    return f"{time_str},{ms_str}"


def align_1_hour_audio(audio_path, script_path, output_srt, device="cpu"):
    # 自动检测或强制指定硬件
    if device == "cuda" and not torch.cuda.is_available():
        print("⚠️ 警告: 当前环境不支持 CUDA，将回退至 CPU 运行。")
        device = "cpu"
    
    print(f"1. 正在初始化 MMS 强制对齐引擎 (当前硬件: {device})...")

    # 加载模型，GPU 使用 float16 提高速度并减少显存占用，并启用 sdpa 加速注意力机制
    alignment_model, alignment_tokenizer = load_alignment_model(
        device,
        attn_implementation="sdpa" if device == "cuda" else "eager",
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )

    print("2. 正在加载长音频文件...")
    audio_waveform = load_audio(audio_path, alignment_model.dtype, alignment_model.device)

    print(f"3. 正在批量提取声学特征 (Device: {device})...")
    # RTX 4080 (16GB) 建议 batch_size 设为 24，以确保中间变量不挤爆显存
    emissions, stride = generate_emissions(
        alignment_model, audio_waveform, batch_size=24
    )

    print("4. 正在处理你的小说原稿...")
    # cmn-script_hans 是 MMS 模型的简体中文专用字典标识
    language = "cmn-script_hans"
    
    with open(script_path, 'r', encoding='utf-8') as f:
        script_text = f.read()
        
    tokens_starred, text_starred = preprocess_text(
        script_text,
        romanize=True,  # MMS 模型通常需要 uroman 罗马化后的 token
        language=language,
        split_size="char",  # 中文强制使用字符级对齐
    )

    print("5. 正在执行 Viterbi 核心对齐计算 (耗时较长，请耐心等待)...")
    segments, scores, blank_id = get_alignments(
        emissions,
        tokens_starred,
        alignment_tokenizer,
    )

    print("6. 正在提取精确时间戳并生成 SRT 字幕...")
    spans = get_spans(tokens_starred, segments, blank_id)
    word_timestamps = postprocess_results(text_starred, spans, stride, scores)

    # 读取原始文稿的换行结构
    with open(script_path, 'r', encoding='utf-8') as f:
        original_lines = [line.strip() for line in f if line.strip()]

    # 字幕生成的关键：在完整的 script_text 中精确定位每一行
    # word_timestamps 的索引与 script_text 的索引是一一对应的
    char_cursor = 0
    with open(output_srt, 'w', encoding='utf-8') as srt_file:
        for i, line_text in enumerate(original_lines):
            # 在原稿中寻找当前行的起始位置
            start_pos = script_text.find(line_text, char_cursor)
            
            if start_pos == -1:
                # 如果没找到（理论上不应该，因为 original_lines 来自 script_text），尝试从头找
                start_pos = script_text.find(line_text)
                if start_pos == -1:
                    continue

            # 当前行的结束位置
            end_pos = start_pos + len(line_text)

            try:
                # 提取当前行的起始时间和结束时间
                line_start_sec = word_timestamps[start_pos]["start"]
                line_end_sec = word_timestamps[end_pos - 1]["end"]
            except IndexError:
                print(f"⚠️ 警告：对齐提前结束，可能存在音频缩水或文稿字数不匹配的情况。")
                break

            # 写入标准的 SRT 结构
            srt_file.write(f"{i + 1}\n")
            srt_file.write(f"{ms_to_srt_time(line_start_sec)} --> {ms_to_srt_time(line_end_sec)}\n")
            srt_file.write(f"{line_text}\n\n")

            # 将游标移动到当前行之后，确保下一行匹配是向后的
            char_cursor = end_pos

    print(f"🎉 字幕对齐全部完成！文件已保存至：{os.path.abspath(output_srt)}")


if __name__ == "__main__":
    # ========================================
    # 在这里配置你的运行参数
    # ========================================
    AUDIO_FILE = "E:\\Profiles\\Documents\\Obsidian Vault\\Discipline\\影视创作\\沧海小说解读\\第六期视频稿\\沧海第六期整合音频.wav"  # 你的配音音频路径
    SCRIPT_FILE = "E:\\Profiles\\Documents\\Obsidian Vault\\Discipline\\影视创作\\沧海小说解读\\第六期视频稿\\第六期视频稿_字幕清洗稿.txt"  # 你的原稿路径
    OUTPUT_SRT = "E:\\Profiles\\Documents\\Obsidian Vault\\Discipline\\影视创作\\沧海小说解读\\第六期视频稿\\沧海第六期整合音频2.srt"  # 输出的字幕文件名
    
    # 选择运行设备: "cuda" (NVIDIA 显卡加速) 或 "cpu"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu" 

    align_1_hour_audio(AUDIO_FILE, SCRIPT_FILE, OUTPUT_SRT, device=DEVICE)