"""
Replicate Cog predictor — Whisper Chinese Pro
聚焦中文家族（國語/台語/客語）+ 輔助多語 Whisper 轉錄與多人語者辨識。

主要支援：
  zh  國語 (Mandarin) — Whisper 原生高品質 + 可載入國語詞庫
  zh-tw 台語 (Taiwanese Hokkien, 閩南語) — Whisper 不支援聲學模型；可載入詞庫作 hotword 補強
  zh-hk 客語 (Hakka) — 同上，可載入詞庫

次要支援（Whisper 原生）：
  en 英文 / ja 日文 / ko 韓文 — 提供 5k 詞庫各
"""
from __future__ import annotations

import base64
import gc
import os
import tempfile
import time
from pathlib import Path as PyPath
from typing import Optional

from cog import BasePredictor, Input, Path, Secret


# 內建詞庫路徑（建構期會 COPY 進 image）
VOCAB_DIR = PyPath("/src/vocab")


# Whisper 模型路由（whisper 原生語言 → 模型）
WHISPER_LANG_MAP = {
    "zh": "zh", "zh-tw": "zh", "zh-hk": "zh",  # 三種中文都用 zh 解碼
    "en": "en", "ja": "ja", "ko": "ko",
}
# 模型路由（zh 系列高品質模型，en 用快速蒸餾）
DEFAULT_MODEL_BY_LANG = {
    "zh": "large-v3-turbo",
    "zh-tw": "large-v3-turbo",
    "zh-hk": "large-v3-turbo",
    "ja": "large-v3-turbo",
    "ko": "large-v3-turbo",
    "en": "distil-large-v3",
    "auto": "large-v3-turbo",
}


def _load_builtin_prompt(language: str) -> str:
    """讀取內建詞庫對應 prompt 檔。"""
    fname = {
        "zh": "zh_prompt.txt",
        "zh-tw": "taigi_prompt.txt",
        "zh-hk": "hakka_prompt.txt",
        "en": "en_prompt.txt",
        "ja": "ja_prompt.txt",
        "ko": "ko_prompt.txt",
    }.get(language)
    if not fname:
        return ""
    p = VOCAB_DIR / fname
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    import sys
    print(f"[WARN] 未找到 vocab/{fname}，未使用詞表；取得方式見 README (vocab/{fname} not found, vocabulary prompt not used; see README)", file=sys.stderr, flush=True)
    return ""


def _ts_srt(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts_vtt(sec: float) -> str:
    return _ts_srt(sec).replace(",", ".")


def _to_srt(segments: list[dict]) -> str:
    out = []
    for i, seg in enumerate(segments, 1):
        out.append(str(i))
        out.append(f"{_ts_srt(seg['start'])} --> {_ts_srt(seg['end'])}")
        spk = seg.get("speaker", "")
        prefix = f"[{spk}] " if spk and spk != "SPEAKER_?" else ""
        out.append(prefix + seg["text"])
        out.append("")
    return "\n".join(out)


def _to_vtt(segments: list[dict]) -> str:
    out = ["WEBVTT", ""]
    for seg in segments:
        out.append(f"{_ts_vtt(seg['start'])} --> {_ts_vtt(seg['end'])}")
        spk = seg.get("speaker", "")
        prefix = f"<v {spk}>" if spk and spk != "SPEAKER_?" else ""
        out.append(prefix + seg["text"])
        out.append("")
    return "\n".join(out)


def _release_cuda():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _resolve_audio_source(audio: Optional[Path], file_url: str, file_string: str) -> str:
    if audio is not None:
        return str(audio)
    if file_url:
        import urllib.request
        suffix = PyPath(file_url.split("?")[0]).suffix or ".audio"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        urllib.request.urlretrieve(file_url, tmp.name)
        return tmp.name
    if file_string:
        data = base64.b64decode(file_string)
        tmp = tempfile.NamedTemporaryFile(suffix=".audio", delete=False)
        tmp.write(data)
        tmp.flush()
        return tmp.name
    raise ValueError("Provide one of: audio (file), file_url, or file_string (Base64)")


class Predictor(BasePredictor):
    def setup(self) -> None:
        pass

    def predict(
        self,
        audio: Optional[Path] = Input(
            description="Audio file (mp3/wav/m4a/mp4). Or use file_url / file_string.",
            default=None,
        ),
        file_url: str = Input(
            description="Audio file URL (alternative to `audio`). Public HTTPS URL.",
            default="",
        ),
        file_string: str = Input(
            description="Base64-encoded audio (alternative).",
            default="",
        ),
        language: str = Input(
            description=(
                "Language. Primary focus: zh (國語/Mandarin), zh-tw (台語/Taiwanese), "
                "zh-hk (客語/Hakka). Secondary: en/ja/ko. Empty=auto-detect. "
                "Note: 台語/客語 acoustic decoding uses Mandarin Whisper + dialect hotword "
                "vocab (user-supplied lists from 教育部辭典, if present)—improves proper nouns but cannot "
                "fully model dialect phonology. For best 台語 results, fine-tune required."
            ),
            default="",
            choices=["", "zh", "zh-tw", "zh-hk", "en", "ja", "ko"],
        ),
        num_speakers: int = Input(
            description="Number of speakers (1-10). 0 = auto-detect.",
            default=0,
            ge=0,
            le=10,
        ),
        prompt: str = Input(
            description=(
                "Custom hotwords/vocabulary to bias Whisper. Comma or space separated. "
                "Example: '蔡康永, 真情指數, OpenAI'. Appended to built-in language vocab."
            ),
            default="",
        ),
        use_builtin_vocab: bool = Input(
            description=(
                "Prepend built-in language vocabulary (top frequency words from "
                "教育部辭典 for zh/zh-tw/zh-hk, FrequencyWords corpus for en/ja/ko). "
                "Set false to use only your `prompt`."
            ),
            default=True,
        ),
        enable_diarization: bool = Input(
            description="Run speaker diarization (requires hf_token).",
            default=True,
        ),
        gap_threshold: float = Input(
            description="Merge adjacent same-speaker segments within this gap (seconds).",
            default=1.5,
            ge=0.1,
            le=5.0,
        ),
        word_timestamps: bool = Input(
            description="Include per-word timestamps and per-word probability.",
            default=False,
        ),
        output_format: str = Input(
            description="Primary output format (JSON segments always included).",
            default="srt",
            choices=["srt", "vtt", "json", "plain"],
        ),
        hf_token: Secret = Input(
            description=(
                "HuggingFace token (Read scope), MASKED. Required if enable_diarization=True. "
                "Get one: https://huggingface.co/settings/tokens. "
                "Accept: https://hf.co/pyannote/speaker-diarization-3.1 and "
                "https://hf.co/pyannote/segmentation-3.0."
            ),
            default=None,
        ),
    ) -> dict:
        import torch
        from faster_whisper import WhisperModel

        t_start = time.time()
        audio_path = _resolve_audio_source(audio, file_url, file_string)

        # ---- Diarization (pyannote 3.3) ----
        speaker_segs: list[tuple[float, float, str]] = []
        if hf_token is None:
            token_str = ""
        elif hasattr(hf_token, "get_secret_value"):
            token_str = hf_token.get_secret_value()
        else:
            token_str = str(hf_token)

        if enable_diarization:
            if not token_str:
                raise RuntimeError(
                    "hf_token required when enable_diarization=True. "
                    "Get one at https://huggingface.co/settings/tokens, "
                    "accept pyannote terms, or set enable_diarization=False."
                )
            from pyannote.audio import Pipeline

            print("[Diarize] loading pyannote.audio 3.3...")
            t0 = time.time()
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=token_str,
            )
            if pipeline is None:
                raise RuntimeError(
                    "Pyannote returned None. Check hf_token + accepted pyannote terms."
                )
            if torch.cuda.is_available():
                pipeline = pipeline.to(torch.device("cuda"))

            diarize_kwargs = {}
            if num_speakers > 0:
                diarize_kwargs["num_speakers"] = num_speakers
            print(f"[Diarize] loaded in {time.time()-t0:.1f}s, running...")
            annotation = pipeline(audio_path, **diarize_kwargs)
            speaker_segs = [
                (turn.start, turn.end, speaker)
                for turn, _, speaker in annotation.itertracks(yield_label=True)
            ]
            print(f"[Diarize] done in {time.time()-t0:.1f}s | {len(speaker_segs)} raw segs")

            del pipeline
            _release_cuda()

        # ---- Whisper transcription ----
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        lang_key = language if language else "auto"
        model_size = DEFAULT_MODEL_BY_LANG.get(lang_key, "large-v3-turbo")

        # 建構最終 prompt：內建詞庫 + 使用者自訂
        final_prompt_parts = []
        if use_builtin_vocab and language:
            builtin = _load_builtin_prompt(language)
            if builtin:
                final_prompt_parts.append(builtin)
                print(f"[Vocab] loaded built-in {language} vocab: {len(builtin)} chars")
        if prompt:
            final_prompt_parts.append(prompt)
        final_prompt = " ".join(final_prompt_parts) if final_prompt_parts else None

        # Whisper 解碼語言（台語/客語都送 zh）
        whisper_lang = WHISPER_LANG_MAP.get(language) if language else None

        print(f"[Whisper] loading {model_size} on {device}/{compute_type} (lang={lang_key} decoded as {whisper_lang or 'auto'})...")
        t0 = time.time()
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        seg_iter, info = model.transcribe(
            audio_path,
            language=whisper_lang,
            initial_prompt=final_prompt,
            beam_size=5,
            vad_filter=True,
            word_timestamps=word_timestamps,
        )

        whisper_segs = []
        for s in seg_iter:
            seg_d = {
                "start": s.start,
                "end": s.end,
                "text": s.text.strip(),
                "avg_logprob": round(getattr(s, "avg_logprob", 0.0), 4),
            }
            if word_timestamps and getattr(s, "words", None):
                seg_d["words"] = [
                    {
                        "start": w.start,
                        "end": w.end,
                        "word": w.word,
                        "probability": round(getattr(w, "probability", 0.0), 4),
                    }
                    for w in s.words
                ]
            whisper_segs.append(seg_d)
        print(f"[Whisper] done in {time.time()-t0:.1f}s | {len(whisper_segs)} segs | detected={info.language} ({info.language_probability:.2f})")
        del model
        _release_cuda()

        # ---- Align speakers to whisper segs ----
        aligned: list[dict] = []
        for ws in whisper_segs:
            best_spk = "SPEAKER_?"
            best_overlap = 0.0
            for ss, se, spk in speaker_segs:
                overlap = min(ws["end"], se) - max(ws["start"], ss)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_spk = spk
            aligned.append({**ws, "speaker": best_spk})

        # ---- Merge adjacent same-speaker segments ----
        merged: list[dict] = []
        for seg in aligned:
            if (
                merged
                and merged[-1]["speaker"] == seg["speaker"]
                and (seg["start"] - merged[-1]["end"]) < gap_threshold
            ):
                merged[-1]["end"] = seg["end"]
                merged[-1]["text"] = (merged[-1]["text"] + " " + seg["text"]).strip()
                if "words" in seg:
                    merged[-1].setdefault("words", []).extend(seg["words"])
            else:
                merged.append({
                    "start": round(seg["start"], 3),
                    "end": round(seg["end"], 3),
                    "speaker": seg["speaker"],
                    "text": seg["text"],
                    "avg_logprob": seg.get("avg_logprob"),
                    **({"words": seg["words"]} if "words" in seg else {}),
                })

        elapsed = round(time.time() - t_start, 1)
        n_speakers = len(set(s["speaker"] for s in merged))

        result = {
            "segments": merged,
            "n_segments": len(merged),
            "n_speakers": n_speakers,
            "language_requested": language or "auto",
            "language_detected": info.language,
            "language_probability": round(info.language_probability, 4),
            "duration_seconds": round(info.duration, 1),
            "elapsed_seconds": elapsed,
            "realtime_factor": round(info.duration / elapsed, 2) if elapsed > 0 else None,
            "model_used": model_size,
            "builtin_vocab_used": bool(final_prompt_parts and use_builtin_vocab and language),
        }
        if output_format == "srt":
            result["srt"] = _to_srt(merged)
        elif output_format == "vtt":
            result["vtt"] = _to_vtt(merged)
        elif output_format == "plain":
            result["plain_text"] = "\n\n".join(s["text"] for s in merged)

        print(f"[Pipeline] total {elapsed}s | {len(merged)} segs | {n_speakers} speakers | RTF={result['realtime_factor']}x")
        return result
