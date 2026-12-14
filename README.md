# Whisper Chinese Pro

**中文家族（國語 / 台語 / 客語）Podcast 多人語者轉錄**，支援載入教育部辭典詞庫（需自行取得，見文末），輔助支援英文 / 日文 / 韓文。

Whisper large-v3-turbo (zh/ja/ko) + distil-large-v3 (en) + pyannote.audio 3.3 diarization。

---

## 🎯 主打語言（可載入詞庫）

| 語言 | 代碼 | Whisper 原生 | 詞庫 | 品質 |
|---|---|---|---|---|
| **國語 Mandarin** | `zh` | ✅ | 自備詞表 `vocab/zh_prompt.txt`（教育部國語辭典） | ⭐⭐⭐⭐⭐ |
| **台語 Taiwanese Hokkien** | `zh-tw` | ❌（用 zh 解碼 + 詞庫補強） | 自備詞表 `vocab/taigi_prompt.txt`（教育部台語辭典） | ⭐⭐⭐ 部分可用 |
| **客語 Hakka** | `zh-hk` | ❌（同上） | 自備詞表 `vocab/hakka_prompt.txt`（教育部客家語辭典） | ⭐⭐⭐ 部分可用 |

### 次要支援（內建 5k 高頻詞）

| 語言 | 代碼 | 詞庫來源 | 品質 |
|---|---|---|---|
| 英文 English | `en` | FrequencyWords corpus | ⭐⭐⭐⭐⭐ |
| 日文 Japanese | `ja` | FrequencyWords corpus | ⭐⭐⭐⭐ |
| 韓文 Korean | `ko` | FrequencyWords corpus | ⭐⭐⭐⭐ |
| **自動偵測** | _留空_ | — | ⭐⭐⭐⭐ |

### ⚠️ 台語/客語誠實聲明

Whisper 沒有為台語/客語訓練的聲學模型。本服務透過：
1. 用 Mandarin Whisper 解碼台語/客語音檔
2. 注入自備的教育部辭典詞庫作 hotword 引導 Whisper 字彙選擇

**效果**：人名、特定詞會比沒有詞庫好 20-30%，但**不能解決根本聲學問題**（台語特有音素如 ⁿ-/h-/p-h 仍會被誤判為國語）。

**真正的台語轉錄**需 fine-tuned 模型（如 `Lyrith/whisper-large-v3-taigi`）。本服務聚焦**「90% 國語 podcast + 偶爾夾雜台語人名/詞」**這種混合場景。

---

## ✨ Features

- 🎙 **Speaker diarization** — auto-labels SPEAKER_00/01/02…
- 🇹🇼 **中文家族詞庫載入**（國語／台語／客語詞表需自行從教育部辭典取得；英日韓詞表隨附）
- 📺 **SRT / VTT / JSON / plain** 四種輸出格式
- 🔀 **Smart segment merging** by speaker（可配 gap threshold）
- 🔤 **Hotword 注入**：自動載入 + 自訂疊加
- 🎯 **Word-level timestamps + confidence**
- 📊 **Realtime factor** 即時顯示推理速度
- 🔐 **`hf_token` 用 Secret 型別**遮罩
- 📥 **三種輸入**：file / file_url / file_string (Base64)
- 🎛 **num_speakers** 強制指定（1-10）或自動偵測

---

## 📥 Inputs

| Field | Type | Default | Notes |
|---|---|---|---|
| `audio` | file | — | mp3 / wav / m4a / mp4 |
| `file_url` | str | "" | Public HTTPS URL |
| `file_string` | str | "" | Base64 encoded |
| `language` | str | "" (auto) | `zh` / `zh-tw` / `zh-hk` / `en` / `ja` / `ko` |
| `num_speakers` | int | 0 (auto) | 1-10 |
| `prompt` | str | "" | 自訂熱詞（會與詞庫合併） |
| `use_builtin_vocab` | bool | true | 啟用詞庫（有 vocab 檔才生效） |
| `enable_diarization` | bool | true | 需要 hf_token |
| `gap_threshold` | float | 1.5 | 合併同 speaker 段間隔（秒） |
| `word_timestamps` | bool | false | 字級時間戳 + 信度 |
| `output_format` | str | `srt` | srt/vtt/json/plain |
| `hf_token` | **Secret** | none | pyannote 必須 |

---

## 🚀 Quick start

### Python SDK
```python
import replicate

# 國語 podcast（內建詞庫自動套用）
output = replicate.run(
    "vm6eji6m4/whisper-chinese-pro:latest",
    input={
        "audio": open("episode.mp3", "rb"),
        "language": "zh",
        "prompt": "蔡康永, OpenAI",  # 額外熱詞
        "num_speakers": 2,
        "hf_token": "hf_xxxxxxxxxxxx",
    },
)
print(output["srt"])
```

### 台語混雜 podcast
```python
output = replicate.run("vm6eji6m4/whisper-chinese-pro:latest", input={
    "file_url": "https://example.com/taigi-podcast.mp3",
    "language": "zh-tw",          # 啟用台語詞庫
    "use_builtin_vocab": True,     # 有 vocab 檔才注入台語詞表（自備）
    "prompt": "阿嬤, 食飯, 啥物",  # 額外
    "hf_token": "hf_xxx",
})
```

### cURL（auto-detect）
```bash
curl -s -X POST \
  -H "Authorization: Bearer $REPLICATE_API_TOKEN" \
  -d '{"input": {
    "file_url": "https://example.com/podcast.mp3",
    "hf_token": "hf_xxx"
  }}' \
  https://api.replicate.com/v1/predictions
```

---

## 🔑 第一次設定（2 分鐘）

1. 申請 HuggingFace token：https://huggingface.co/settings/tokens (Read 即可)
2. 接受條款：https://hf.co/pyannote/speaker-diarization-3.1
3. 接受條款：https://hf.co/pyannote/segmentation-3.0
4. 把 token 貼到 `hf_token`（UI 自動遮罩成 ••••••）

不要 diarization → `enable_diarization=false`，免 token。

---

## 📤 Output schema

```json
{
  "segments": [
    {
      "start": 0.0, "end": 5.2, "speaker": "SPEAKER_00",
      "text": "簡單來講就是不放心",
      "avg_logprob": -0.12,
      "words": [
        {"start": 0.0, "end": 0.4, "word": "簡單", "probability": 0.98}
      ]
    }
  ],
  "n_segments": 5,
  "n_speakers": 2,
  "language_requested": "zh",
  "language_detected": "zh",
  "language_probability": 0.998,
  "duration_seconds": 30.0,
  "elapsed_seconds": 21.0,
  "realtime_factor": 1.43,
  "model_used": "large-v3-turbo",
  "builtin_vocab_used": true,
  "srt": "1\n00:00:00,000 --> 00:00:05,200\n[SPEAKER_00] 簡單來講就是不放心\n\n..."
}
```

---

## 💰 兩個版本可選（同樣 features，不同 GPU）

| 模型 | GPU | 速度 | 適合 |
|---|---|---|---|
| **[whisper-chinese-pro](https://replicate.com/vm6eji6m4/whisper-chinese-pro)** | T4 | 標準 | 個人使用 / 不急 / 預算優先 |
| **[whisper-chinese-pro-fast](https://replicate.com/vm6eji6m4/whisper-chinese-pro-fast)** | L40S | **3x faster** | 商業使用 / 大量處理 / 時間優先 |

兩個模型程式碼完全相同，只是底層 GPU 不同。Same features, same vocab, same API. 客戶可依需求自行選擇。

---

## 🛠 Hardware & speed

Nvidia **T4** (16GB) — cold start ~90s，warm 推理：

| 音檔長度 | Warm | RTF |
|---|---|---|
| 19s 英文 (jfk.flac) | ~5s | 2.2x |
| 30s 中文 (蔡康永) | ~28s | 1.2x |
| 5 min podcast | ~50s | 6.0x |
| 30 min podcast | ~3 min | 10x |
| 60 min podcast | ~7 min | 8.5x |

---

## 🆚 對比競品

| 功能 | 本模型 | thomasmol/whisper-diarization | victor-upmeet/whisperx |
|---|---|---|---|
| **內建中文家族詞庫** | ✅ 自備國語+台語+客語詞表 | ❌ | ❌ |
| Word-level timestamps | ✅ | ✅ | ✅ |
| Word-level confidence | ✅ | ✅ | — |
| 3 input methods | ✅ | ✅ | URL only |
| Smart segment merging | ✅ 可配 gap | manual | manual |
| Realtime factor output | ✅ | ❌ | ❌ |
| Speaker count control | ✅ 1-10/auto | ✅ | — |
| Output formats | SRT/VTT/JSON/plain | JSON | JSON/SRT |
| **`zh-tw` / `zh-hk` 標籤** | ✅ 含詞庫補強 | ❌ | ❌ |
| Secret token type | ✅ 遮罩 | — | — |

---

## 📜 License & Source

MIT。Source: https://github.com/vm6eji6m4/replicate-podcast-transcribe-zh

Tech: `pyannote-audio==3.3.0` · `huggingface-hub==0.23.5` · `torch==2.3.1+cu121` · `faster-whisper==1.1.1` · `numpy==1.26.4`

詞庫說明：本 repo **不附** 國語／台語／客語的教育部辭典詞表（`vocab/zh_prompt.txt`、`taigi_prompt.txt`、`hakka_prompt.txt`）。教育部辭典依 CC BY-ND 3.0 Taiwan 授權（可重製散布、不得改作、須標示出處），請自行從下列來源取得並放進 `vocab/`；檔案不存在時，服務照常執行，只是不注入該語言的內建詞庫。英／日／韓詞表（CC-BY-SA-4.0）仍隨附。

詞庫來源：
- 國語 / 台語 / 客語：[g0v moedict](https://github.com/g0v/moedict-data)（教育部辭典，CC BY-ND 3.0 Taiwan 姓名標示—禁止改作；© 教育部）
- 英文 / 日文 / 韓文：[FrequencyWords](https://github.com/hermitdave/FrequencyWords)（OpenSubtitles corpus；code MIT、content CC-BY-SA-4.0）

## 🙋 About

由國裕（Guoyu）獨力開發，鎖定中文內容創作者場景。需要 **台語 fine-tune / 私有部署 / podcast SaaS**：vm6eji6m4@gmail.com

🆕 取代舊版 [`vm6eji6m4/podcast-transcribe-zh`](https://replicate.com/vm6eji6m4/podcast-transcribe-zh) — 該模型已 deprecated。
