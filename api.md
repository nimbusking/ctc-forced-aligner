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

## 4. 日志与维护
- **日志归档**：日志文件 `app.log` 在达到 10MB 时会自动归档，最多保留 5 个备份。
- **健康检查**：访问 `GET /health` 可以查看服务状态及运行设备 (CPU/CUDA)。
