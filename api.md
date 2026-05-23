# CTC Forced Aligner API 文档

这是一个基于 FastAPI 的强制对齐接口，支持将音频和文本进行精细对齐并生成 SRT 字幕。

## 1. 快速部署 (Docker)

### 环境要求
- Docker 和 Docker Compose
- (可选) NVIDIA 显卡驱动及 NVIDIA Container Toolkit (用于 GPU 加速)

### 部署步骤
1. 将本项目拷贝到 Ubuntu 服务器。
2. 在项目根目录下执行：
   ```bash
   docker-compose up -d --build
   ```
3. 服务将启动在 `http://<服务器IP>:8000`。
4. 日志将自动保存在项目目录下的 `logs/app.log` 中。

---

## 2. 接口定义

### 强制对齐接口
- **URL**: `/align`
- **Method**: `POST`
- **Content-Type**: `multipart/form-data`

#### 请求参数 (Form Data)
| 参数名 | 类型 | 是否必选 | 说明 |
| :--- | :--- | :--- | :--- |
| `audio` | File (bytes) | 是 | 音频文件 (支持 mp3, wav, m4a 等 ffmpeg 支持的格式) |
| `text` | File (bytes) | 是 | 文本原稿文件 (UTF-8 编码) |
| `language` | string | 否 | 语言标识，默认为 `cmn-script_hans` (简体中文) |

#### 响应示例 (JSON)
```json
{
  "status": "success",
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "srt": "1\n00:00:01,200 --> 00:00:04,500\n这是第一句字幕内容\n\n2\n00:00:04,800 --> 00:00:08,100\n这是第二句字幕内容\n"
}
```

---

## 3. Python 客户端调用示例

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

## 5. 性能优化与环境配置指南 (针对 NVIDIA GPU)

为了在本地或服务器上充分利用 NVIDIA GPU (如 RTX 4080) 的性能处理长音频，请参考以下配置与优化记录。

### 5.1 安装支持 CUDA 的 PyTorch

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

### 5.2 针对大显存显卡 (如 RTX 4080 16GB) 的代码优化

在处理诸如 1 小时长的音频时，必须平衡计算速度与显存 (VRAM) 占用。如果显存溢出到共享系统内存，速度会断崖式下降。

#### 1. 修复数据类型 (dtype) 加载 Bug
**文件**: `ctc_forced_aligner/alignment_utils.py`
**问题**: 底层库使用 `transformers` 加载模型时，错误传递了 `dtype` 参数，导致 `float16` 声明失效，模型依然以 `float32` 加载，浪费一倍显存并拖慢速度。
**修复**: 将 `dtype=dtype` 更改为正确的 `torch_dtype=dtype`。

#### 2. 启用 Flash Attention (SDPA)
**文件**: `mms_aligner.py` (或 `app.py`)
**优化**: RTX 40 系列支持硬件级注意力机制加速。在 `load_alignment_model` 时传入 `attn_implementation="sdpa"`，显著提升 Transformer 推理速度。

#### 3. 平衡 Batch Size 避免显存溢出
**文件**: `mms_aligner.py` (或 `app.py`)
**优化**: 将 `generate_emissions` 中的 `batch_size` 调整为显卡能完全吃下的数值 (例如针对 16GB 显存，设为 `12` 或 `24`)。**切忌设置过高**(如 64)，否则中间激活值会撑爆显存，迫使显卡借用极慢的系统内存。
**运行效果**: 一小时左右的wav音频，1300行左右的字幕锚点，运行时间不超过1分钟，显存占用率大概在80%左右

#### 4. 显存即时回收策略
**文件**: `ctc_forced_aligner/alignment_utils.py` 中的 `generate_emissions` 函数
**问题**: 原代码将所有批次 (Batch) 的计算结果一直堆积在显存中，导致长音频后期显存爆炸。
**修复**: 在推理循环中，算完一个批次后立即将其移回 CPU 内存。
```python
    with torch.inference_mode():
        for i in range(0, input_tensor.size(0), batch_size):
            input_batch = input_tensor[i : i + batch_size]
            emissions_ = model(input_batch).logits
            # 关键：算完立刻搬回 CPU，释放 GPU 空间
            emissions_arr.append(emissions_.cpu())
```
