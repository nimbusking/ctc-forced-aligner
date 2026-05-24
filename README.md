<p align="center">
  <a href="./README.md">中文</a> |
  <a href="./README_en.md">English</a>
</p>

<h1 align="center">使用 Hugging Face CTC 模型进行强制对齐</h1>

<img src="https://github.blog/wp-content/uploads/2020/09/github-stars-logo_Color.png" alt="drawing" width="25"/> **如果您欣赏我对社区的贡献，请在 GitHub 上为该项目点亮星标（见右上角）！**

这个 Python 包提供了一种使用 Hugging Face 预训练模型在文本和音频之间进行强制对齐的高效方法。它利用 Wav2Vec2、HuBERT 和 MMS 模型的力量进行精确对齐，使其成为创建语音语料库的强大工具。

### 说明
原始仓库，直接参考：https://github.com/MahmoudAshraf97/ctc-forced-aligner
这个仓库是我个人针对影视后期剪辑过程中，需要使用的通过音频与文稿对齐后生成字幕功能而改进的功能。

### 特性
- **内存占用减少至少 5 倍：** 改进了实现，比 TorchAudio 强制对齐 API 占用更少的内存。
- **广泛的语言支持：** 支持包括英语、阿拉伯语、俄语、德语在内的 1126 多种语言。
- **灵活的对齐粒度：** 可选择在句子、单词或字符级别进行对齐。
- **可自定义的对齐参数：** 控制 `<star>` 令牌插入频率、分段合并阈值等。
- **与 Hugging Face 模型集成：** 利用预训练的 Wav2Vec2、HuBERT 和 MMS 模型进行精确对齐。
- **GPU 加速：** 利用 GPU 进行更快的推理。
- **JSON 格式输出：** 提供清晰且结构化的对齐结果，便于分析和集成。


### 安装
需要先安装 `FFMPEG` 才能使用。

#### 从 GitHub 安装最新版本
```bash
pip install git+https://github.com/MahmoudAshraf97/ctc-forced-aligner.git
```
#### 从源码本地安装
```bash
git clone https://github.com/MahmoudAshraf97/ctc-forced-aligner.git
cd ctc-forced-aligner
pip install -e .[dev]
```

### 使用方法

```bash
ctc-forced-aligner --audio_path "path/to/audio.wav" --text_path "path/to/text.txt" --language "eng" --romanize
```

<details>
<summary>命令行用法</summary>


### 参数

| 参数 | 描述 | 默认值 |
|---|---|---|
| `--audio_path` | 音频文件路径 | 必填 |
| `--text_path` | 文本文件路径 | 必填 |
| `--language` | ISO 639-3 语言代码 | 必填 |
| `--romanize` | 对非拉丁脚本或多语言模型启用罗马化（无论何种语言），使用默认模型时必填 | False |
| `--split_size` | 对齐粒度："sentence"、"word" 或 "char" | "word" |
| `--star_frequency` | `<star>` 令牌频率："segment" 或 "edges" | "edges" |
| `--merge_threshold` | 分段合并的合并阈值 | 0.00 |
| `--alignment_model` | 对齐模型的名称 | [MahmoudAshraf/mms-300m-1130-forced-aligner](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner) |
| `--compute_dtype` | 推理的计算数据类型 | "float32" |
| `--batch_size` | 推理的批次大小 | 4 |
| `--window_size` | 音频分块的窗口大小（秒） | 30 |
| `--context_size` | 分块之间的重叠大小（秒） | 2 |
| `--attn_implementation` | 注意力机制实现 | "eager" |
| `--device` | 推理使用的设备："cuda" 或 "cpu" | 如果可用则为 "cuda"，否则为 "cpu" |

### 示例

```bash
# 将英语音频文件与文本文件对齐
ctc-forced-aligner --audio_path "english_audio.wav" --text_path "english_text.txt" --language "eng" --romanize

# 将俄语音频文件与罗马化文本对齐
ctc-forced-aligner --audio_path "russian_audio.wav" --text_path "russian_text.txt" --language "rus" --romanize

# 在句子级别进行对齐
ctc-forced-aligner --audio_path "audio.wav" --text_path "text.txt" --language "eng" --split_size "sentence" --romanize

# 使用具有原生词汇表的模型进行对齐
ctc-forced-aligner --audio_path "audio.wav" --text_path "text.txt" --language "ara" --alignment_model "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
```

</details>


<details>
<summary>Python 用法</summary>
  
### Python 用法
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
language = "iso" # ISO-639-3 语言代码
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

### API 服务 (FastAPI)

这是一个基于 FastAPI 的强制对齐接口，支持将音频和文本进行精细对齐并生成 SRT 字幕。

#### 1. 快速部署 (Docker)

##### 环境要求
- Docker 和 Docker Compose
- (可选) NVIDIA 显卡驱动及 NVIDIA Container Toolkit (用于 GPU 加速)

##### 部署步骤
1. 将本项目拷贝到服务器。
2. 在项目根目录下执行：
   ```bash
   docker-compose up -d --build
   ```
3. 服务将启动在 `http://<服务器IP>:8000`。
4. 日志将自动保存在项目目录下的 `logs/app.log` 中。

#### 2. 接口定义

##### 强制对齐接口
- **URL**: `/align`
- **Method**: `POST`
- **Content-Type**: `multipart/form-data`

###### 请求参数 (Form Data)
| 参数名 | 类型 | 是否必选 | 说明 |
| :--- | :--- | :--- | :--- |
| `audio` | File (bytes) | 是 | 音频文件 (支持 mp3, wav, m4a 等 ffmpeg 支持的格式) |
| `text` | File (bytes) | 是 | 文本原稿文件 (UTF-8 编码) |
| `language` | string | 否 | 语言标识，默认为 `cmn-script_hans` (简体中文) |

###### 响应示例 (JSON)
```json
{
  "status": "success",
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "srt": "1\n00:00:01,200 --> 00:00:04,500\n这是第一句字幕内容\n\n2\n00:00:04,800 --> 00:00:08,100\n这是第二句字幕内容\n"
}
```

#### 3. Python 客户端调用示例

你可以使用以下代码从本地计算机远程调用该接口：

```python
import requests

def remote_align(audio_path, text_path, api_url="http://<服务器IP>:8000/align"):
    files = {
        'audio': open(audio_path, 'rb'),
        'text': open(text_path, 'rb')
    }
    data = {
        'language': 'cmn-script_hans'
    }
    
    print(f"正在发送请求到 {api_url}...")
    response = requests.post(api_url, files=files, data=data)
    
    if response.status_code == 200:
        result = response.json()
        print("对齐成功！")
        return result['srt']
    else:
        print(f"错误: {response.status_code}")
        print(response.text)
        return None

if __name__ == "__main__":
    SRT_CONTENT = remote_align("test.wav", "test.txt")
    if SRT_CONTENT:
        with open("output.srt", "w", encoding="utf-8") as f:
            f.write(SRT_CONTENT)
        print("字幕已保存为 output.srt")
```

---

### 性能优化与环境配置指南 (针对 NVIDIA GPU)

为了在本地或服务器上充分利用 NVIDIA GPU (如 RTX 4080) 的性能处理长音频，请参考以下配置与优化记录。

#### 1. 安装支持 CUDA 的 PyTorch

如果程序提示 `CUDA available: False` 或自动回退至 CPU 运行，通常是因为安装了纯 CPU 版本的 PyTorch。

**步骤：**
1. 检查显卡驱动及支持的最高 CUDA 版本：
   ```bash
   nvidia-smi
   ```
2. 卸载当前的 PyTorch：
   ```bash
   pip uninstall torch torchvision torchaudio -y
   ```
3. 根据驱动支持的版本安装对应的 CUDA 版 PyTorch (推荐 CUDA 12.1 或 12.4)：
   ```bash
   # 安装支持 CUDA 12.4 的版本 (适合较新的显卡如 RTX 40 系列)
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```
4. 验证安装：
   ```python
   import torch
   print("CUDA available:", torch.cuda.is_available())
   print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
   ```

#### 2. 针对大显存显卡 (如 RTX 4080 16GB) 的代码优化

在处理诸如 1 小时长的音频时，必须平衡计算速度与显存 (VRAM) 占用。如果显存溢出到共享系统内存，速度会断崖式下降。

- **修复数据类型 (dtype) 加载 Bug**: 在 `ctc_forced_aligner/alignment_utils.py` 中，确保以 `torch_dtype=dtype` 加载模型，避免以 `float32` 加载导致显存浪费。
- **启用 Flash Attention (SDPA)**: RTX 40 系列支持硬件级注意力机制加速。在 `load_alignment_model` 时传入 `attn_implementation="sdpa"`。
- **平衡 Batch Size**: 对于 16GB 显存，推荐将 `batch_size` 设为 `12` 或 `24`。
- **运行效果**: 一小时左右的 wav 音频，1300 行左右的字幕锚点，运行时间不超过 1 分钟，显存占用率在 80% 左右。
- **显存即时回收策略**: 在推理循环中，算完一个批次后立即将其移回 CPU 内存 (`emissions_.cpu()`)，释放 GPU 空间。

---

### 输出

对齐结果将保存为一个包含以下信息的 JSON 格式文件：

- **`text`**：对齐的文本。
- **`segments`**：分段列表，每个分段包含对应文本段的开始和结束时间。
<details>
<summary>JSON 示例</summary>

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



### 贡献

欢迎贡献！请随时开启 issue 或提交 pull request。

### 许可证

该项目根据 BSD 许可证授权。请注意，默认模型使用 CC-BY-NC 4.0 许可证，因此商业用途请确保使用不同的模型。

### 致谢

该项目基于 FAIR MMS 团队的工作。
