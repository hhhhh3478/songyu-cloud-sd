#!/usr/bin/env python3
"""
多模型云端 GPU 图生图工作台 (Multi-Model Cloud GPU Image-to-Image Studio)
核心特性：
  1. 纯图生图 / 多图参考融合架构（支持同时插入 1~4 张原图，在提示词中用 图1~图4 精准调度）
  2. 网页顶部横向选项卡自由切换 6 款海内外顶尖开源图生图大模型（无纯文生图模型）：
     - 阿里通义 Qwen-Image-2.1-Turbo（8步多图极速编辑 · 默认首选）
     - 黑森林 FLUX.3 Image Klein（16步2026最新一代海外多图旗舰 · 写实质感顶级）
     - Bria AI Fibo 2.0 Edit Turbo（4步 VLM 视觉双流专精改图 · 超极速强遵循）
     - 阿里通义 Qwen-Image-Edit-2511（20步专精一致性修图 · 防画面漂移）
     - 阿里通义 Qwen-Image-2.1 标准精修版（20步高细节多图编辑）
     - 稀宇 MiniMax-H3-Image（33.1B 超巨型旗舰 · 6步多图参考编辑）
  3. 内置 5 款可选 GGUF 语言模型（默认 Qwen3-8B，llama.cpp CUDA -ngl 99 GPU 推理，显存不足自动让出/懒加载重启），
     一键流式优化提示词，并自动校验字数（不足扩写、超长精简，最多 2 轮）
  5. 深色 Gradio 新界面：顶部 GPU/显存/语言模型状态栏、原图对比滑块、下载、设为原图继续编辑、历史记录
  4. 竖屏 (3:4) 与横屏 (4:3) 对称 4 档分辨率（最高支持 2880x3840 / 3840x2880 GPU RealESRGAN 4K 超分放大）与实时耗时预估
"""

import argparse
import atexit
import base64
import importlib.util
import io
import math
import statistics
import json
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
import traceback
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

if importlib.util.find_spec("hf_transfer") is not None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import gradio as gr
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter

WORK_DIR = Path(".").resolve()
MODELS_DIR = WORK_DIR / "models"
UPSCALERS_DIR = MODELS_DIR / "upscalers"
SD_BIN_DIR = WORK_DIR / "sd_bin"
LLAMA_BIN_DIR = WORK_DIR / "llama_bin"

SD_RELEASE_TAG = "master-982-0518b34-u27b9ddc"
SD_RELEASE_BASE = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{SD_RELEASE_TAG}"

LLAMA_RELEASE_TAG = "b12921"
LLAMA_RELEASE_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}"
LLAMA_CUDA_TAR_URL = f"{LLAMA_RELEASE_BASE}/llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_CUDART_TAR_URL = f"{LLAMA_RELEASE_BASE}/cudart-llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_CPU_TAR_URL = f"{LLAMA_RELEASE_BASE}/llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-x64.tar.gz"
DEFAULT_PROMPT_MODEL = "qwen3_8b"
# vram_gb：Q4_K_M 权重 + 4K 上下文 KV 缓存的显存估算（GB）
PROMPT_MODEL_CATALOG = {
    "qwen3_4b_2507": {
        "label": "Qwen3-4B-Instruct-2507（轻快）",
        "repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "file": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "vram_gb": 3.2,
    },
    "qwen3_8b": {
        "label": "Qwen3-8B（默认推荐）",
        "repo": "unsloth/Qwen3-8B-GGUF",
        "file": "Qwen3-8B-Q4_K_M.gguf",
        "vram_gb": 5.8,
    },
    "glm4_9b": {
        "label": "GLM-4-9B-0414（中文文笔）",
        "repo": "unsloth/GLM-4-9B-0414-GGUF",
        "file": "GLM-4-9B-0414-Q4_K_M.gguf",
        "vram_gb": 6.6,
    },
    "qwen3_14b": {
        "label": "Qwen3-14B（高质量）",
        "repo": "unsloth/Qwen3-14B-GGUF",
        "file": "Qwen3-14B-Q4_K_M.gguf",
        "vram_gb": 9.8,
    },
    "gemma3_12b": {
        "label": "Gemma-3-12B-it（海外多语言）",
        "repo": "unsloth/gemma-3-12b-it-GGUF",
        "file": "gemma-3-12b-it-Q4_K_M.gguf",
        "vram_gb": 8.6,
    },
}

ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

# 图生图 / 多图参考编辑模型配置；耗时由当前环境实测校准。
ENGINE_CATALOG = {
    "qwen_turbo": {
        "tab_title": "⚡ 通义 Qwen-2.1-Turbo（极速多图·推荐）",
        "label": "⚡ 阿里通义 Qwen-Image-2.1-Turbo（8步多图极速编辑 · 综合首选）",
        "short_name": "阿里通义 Qwen-Image-2.1-Turbo (8步多图版)",
        "max_refs": 4,
        "min_ram_gb": 10.0,
        "download_gb": 10.0,
        "desc": "兼顾极速出图与多图理解：原生支持同时传入 1~4 张参考图进行换装、换背景、主体融合或局部重绘，仅需 8 步采样。",
    },
    "flux3_klein": {
        "tab_title": "🔥 黑森林 FLUX.3 Klein（16步海外旗舰）",
        "label": "🔥 Black Forest Labs FLUX.3 Image Klein（2026最新一代海外多图编辑旗舰 · 写实质感顶级）",
        "short_name": "黑森林 FLUX.3 Image Klein (16步多图版)",
        "max_refs": 4,
        "min_ram_gb": 10.0,
        "download_gb": 6.5,
        "desc": "德国黑森林实验室（FLUX 原班团队）2026 最新轻量旗舰，仅 6.5GB 极速全驻显存，原生支持多图参考编辑，写实摄影光影、质感与指令遵循极强。",
    },
    "fibo2_edit_turbo": {
        "tab_title": "✨ Bria Fibo-2.0-Edit（4步VLM极速修图）",
        "label": "✨ Bria AI Fibo 2.0 Edit Turbo（4步VLM视觉双流专精改图 · 超快强遵循）",
        "short_name": "Bria Fibo 2.0 Edit Turbo (4步VLM修图版)",
        "max_refs": 4,
        "min_ram_gb": 11.0,
        "download_gb": 11.2,
        "desc": "Bria AI 专为多图编辑训练的 4 步蒸馏模型，与 FLUX.3 共享 Qwen3-VL-4B 与 VAE；同时具备「视觉多模态看图 + DiT 空间双流」对齐，改图极快且严格遵循指令。",
    },
    "qwen_edit_2511": {
        "tab_title": "🎯 通义 Qwen-Edit-2511（专精一致性修图）",
        "label": "🎯 阿里通义 Qwen-Image-Edit-2511（20步专精修图 · 多主体防漂移）",
        "short_name": "阿里通义 Qwen-Image-Edit-2511 (专精修图版)",
        "max_refs": 4,
        "min_ram_gb": 12.0,
        "download_gb": 17.9,
        "desc": "通义专门针对「图像编辑与多图一致性」强化的修图大模型（启用 zero_cond_t 防画面漂移），人物/商品跨图保持度与几何结构极稳。",
    },
    "qwen_hq": {
        "tab_title": "🎨 通义 Qwen-2.1（20步高细节多图）",
        "label": "🎨 阿里通义 Qwen-Image-2.1 标准版（20步非蒸馏精修 · 多图高细节）",
        "short_name": "阿里通义 Qwen-Image-2.1 (20步精修版)",
        "max_refs": 4,
        "min_ram_gb": 11.0,
        "download_gb": 11.2,
        "desc": "与 Qwen-2.1-Turbo 共享编码器与 VAE（切换仅需增量下载主干），完整 20 步 CFG 引导采样，支持 1~4 张原图精细纹理融合及透明背景指令。",
    },
    "minimax": {
        "tab_title": "👑 稀宇 MiniMax-H3（33B 旗舰多图）",
        "label": "👑 稀宇 MiniMax-H3-Image（33.1B 超巨型旗舰 · 6步多图参考编辑，需高内存）",
        "short_name": "稀宇 MiniMax-H3-Image (33.1B 旗舰版)",
        "max_refs": 4,
        "min_ram_gb": 40.0,
        "download_gb": 34.1,
        "desc": "331 亿参数全模态旗舰（含 32B 视觉语言编码器），支持多图主体抽取与光影重塑；需系统内存 >= 40GB（Colab 选 L4 / A100 或开启高 RAM）。",
    },
}

TAB_ORDER = (
    "qwen_turbo",
    "flux3_klein",
    "fibo2_edit_turbo",
    "qwen_edit_2511",
    "qwen_hq",
    "minimax",
)

# 竖屏 (3:4) 与横屏 (4:3) 完全对称的 4 档分辨率选项（不含方形）
RES_CHOICES = [
    "864x1152 (竖屏 3:4 · 标准快速)",
    "1152x1536 (竖屏 3:4 · 超清推荐)",
    "1536x2048 (竖屏 3:4 · 2K原画精修)",
    "2880x3840 (竖屏 3:4 · 4K超清放大)",
    "1152x864 (横屏 4:3 · 标准快速)",
    "1536x1152 (横屏 4:3 · 超清推荐)",
    "2048x1536 (横屏 4:3 · 2K原画精修)",
    "3840x2880 (横屏 4:3 · 4K超清放大)",
]

FOUR_K_BASE_MAP = {
    (2880, 3840): (1152, 1536),
    (3840, 2880): (1536, 1152),
}

OPTIMIZE_MODES = {
    "精准改图保真（严格锁定原图未修改部分）": (
        "重点明确哪些原图特征（如人物面部身份、主体结构、姿态、未提及的物体与构图）必须严格保持不变，"
        "同时将用户希望修改的内容描述得清晰具体，避免画面漂移。"
    ),
    "多图自然融合（理清图1~图4主次与光影衔接）": (
        "清晰指明从「图1」「图2」「图3」「图4」中分别提取哪些元素（如主体人物、服饰穿搭、手持道具、场景背景或色调风格），"
        "并补充统一的透视比例、边缘过渡与环境光影融合描述。"
    ),
    "画面质感扩写（增强摄影光影与材质细节）": (
        "在忠实保留用户核心改图意图的前提下，适度补充真实自然的光影层次、材质肌理、景深镜头感与色彩氛围，使生成的画面更具质感。"
    ),
}


def hf_download_isolated(repo_id: str, filename: str) -> Path:
    """按仓库隔离本地目录下载，彻底避免不同模型同名文件（如 mmproj-F16.gguf / vae）互相覆盖。"""
    subdir = MODELS_DIR / repo_id.replace("/", "__")
    subdir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(subdir)))


def contains_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def google_gtx_translate(text: str) -> str:
    q = urllib.parse.quote(text)
    url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl=en&dt=t&q={q}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return "".join(seg[0] for seg in data[0] if seg and seg[0])


def normalize_cn_image_refs(text: str) -> str:
    """将口语化的 第1张图/第一张图/原图1 等统一规范为 图1~图4。"""
    cn_nums = [("一", "1"), ("二", "2"), ("三", "3"), ("四", "4")]
    out = text
    for cn, digit in cn_nums:
        out = re.sub(rf"第\s*{cn}\s*张(?:原)?图", f"图{digit}", out)
        out = re.sub(rf"原图\s*{cn}", f"图{digit}", out)
        out = re.sub(rf"图\s*{cn}(?![\u4e00-\u9fff])", f"图{digit}", out)
    for digit in ("1", "2", "3", "4"):
        out = re.sub(rf"第\s*{digit}\s*张(?:原)?图", f"图{digit}", out)
        out = re.sub(rf"原图\s*{digit}", f"图{digit}", out)
        out = re.sub(rf"图\s+{digit}", f"图{digit}", out)
    return out


def detect_hardware() -> dict:
    gpu_name = "Unknown GPU"
    vram_gb = 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [x.strip() for x in out.split(",")]
        gpu_name = parts[0]
        vram_gb = round(float(parts[1]) / 1024.0, 1)
    except Exception:
        pass

    upper_gpu = gpu_name.upper()
    if any(k in upper_gpu for k in ("A100", "H100", "H200", "PRO 6000", "B200")):
        gpu_tier = "A100"
    elif any(k in upper_gpu for k in ("L4", "4090", "3090", "A10", "6000")):
        gpu_tier = "L4"
    elif any(k in upper_gpu for k in ("T4", "P100", "V100")):
        gpu_tier = "T4"
    else:
        gpu_tier = "OTHER"

    ram_gb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                kb = float(line.split()[1])
                ram_gb = round(kb / (1024.0 * 1024.0), 1)
                break
    except Exception:
        pass

    free_disk_gb = round(shutil.disk_usage(WORK_DIR).free / (1024.0**3), 1)
    cpu_cores = max(2, os.cpu_count() or 2)

    cuda_ver = "cuda12"
    try:
        ld_out = subprocess.check_output(["bash", "-lc", "ldconfig -p || ls /usr/local/cuda/lib64"], text=True)
        if "libcudart.so.13" in ld_out and "libcudart.so.12" not in ld_out:
            cuda_ver = "cuda13"
        elif Path("/usr/local/cuda/lib64/libcudart.so.13").exists() and not Path("/usr/local/cuda/lib64/libcudart.so.12").exists():
            cuda_ver = "cuda13"
    except Exception:
        pass

    return {
        "gpu_name": gpu_name,
        "gpu_tier": gpu_tier,
        "vram_gb": vram_gb,
        "ram_gb": ram_gb,
        "free_disk_gb": free_disk_gb,
        "cpu_cores": cpu_cores,
        "cuda_ver": cuda_ver,
    }


def ensure_sd_server_binary(cuda_ver: str) -> Path:
    SD_BIN_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [cuda_ver, "cuda13" if cuda_ver == "cuda12" else "cuda12"]

    for cv in candidates:
        folder_name = f"sd-{SD_RELEASE_TAG}-bin-Linux-Ubuntu-22.04-x86_64-{cv}"
        target_dir = SD_BIN_DIR / folder_name
        bin_path = target_dir / "sd-server"
        if not bin_path.exists():
            zip_name = f"{folder_name}.zip"
            zip_url = f"{SD_RELEASE_BASE}/{zip_name}"
            zip_path = SD_BIN_DIR / zip_name
            print(f"[生图内核] 正在下载预编译 CUDA 推理内核 ({cv}) ...")
            urllib.request.urlretrieve(zip_url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(SD_BIN_DIR)
            zip_path.unlink(missing_ok=True)
            for exe in ("sd-server", "sd-cli"):
                p = target_dir / exe
                if p.exists():
                    p.chmod(0o755)

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{target_dir}:/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
        res = subprocess.run([str(bin_path), "--help"], env=env, capture_output=True, text=True)
        if res.returncode == 0:
            first_line = (res.stdout or "sd-server ready").splitlines()[0]
            print(f"[生图内核就绪] {first_line} ({cv})")
            return bin_path

    raise RuntimeError("无法启动 sd-server，请确认云端实例已挂载 NVIDIA GPU 运行时。")


def count_cn_chars(text: str) -> int:
    """统计提示词字数：非空白字符数（中文按字计）。"""
    return len(re.sub(r"\s+", "", text or ""))


def query_gpu_memory() -> tuple[float, float] | None:
    """返回 (已用GB, 总GB)；无 GPU 时返回 None。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        used, total = [float(x.strip()) / 1024.0 for x in out.split(",")]
        return round(used, 1), round(total, 1)
    except Exception:
        return None


class LocalPromptOptimizer:
    """
    本地提示词优化语言模型服务：
    有 GPU 时使用 llama.cpp CUDA 预编译版（-ngl 99 全部层放入显存），无 GPU 时回退 CPU 版。
    显存不足时由生图后端调用 release_for_vram() 释放，下次点击优化时自动懒加载重启。
    """

    def __init__(self, port: int = 1235, cpu_cores: int = 4, has_gpu: bool = True):
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.cpu_cores = max(2, min(cpu_cores, 12))
        self.has_gpu = has_gpu
        self.proc: subprocess.Popen | None = None
        self.log_file = None
        self._lock = threading.RLock()
        self.model_key = DEFAULT_PROMPT_MODEL
        self.ready = False
        self.released_for_vram = False
        self.on_gpu = False
        self.init_error: str | None = None
        atexit.register(self.stop)

    def _ensure_llama_binary(self) -> Path:
        flavor = "cuda" if self.has_gpu else "cpu"
        target_dir = LLAMA_BIN_DIR / flavor
        target_dir.mkdir(parents=True, exist_ok=True)
        existing = list(target_dir.rglob("llama-server"))
        if existing:
            existing[0].chmod(0o755)
            return existing[0]

        urls = [LLAMA_CUDA_TAR_URL, LLAMA_CUDART_TAR_URL] if self.has_gpu else [LLAMA_CPU_TAR_URL]
        print(f"[提示词模型] 正在下载 llama-server ({LLAMA_RELEASE_TAG}, {flavor}) ...")
        for url in urls:
            tar_path = target_dir / url.rsplit("/", 1)[-1]
            urllib.request.urlretrieve(url, tar_path)
            try:
                subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(target_dir)], check=True)
            except Exception:
                with tarfile.open(tar_path, "r:gz") as tf:
                    tf.extractall(target_dir)
            tar_path.unlink(missing_ok=True)

        found = list(target_dir.rglob("llama-server"))
        if not found:
            raise RuntimeError("解压 llama.cpp 后未找到 llama-server 可执行文件")
        found[0].chmod(0o755)
        if self.has_gpu:
            # cudart 包解压在根目录，复制到可执行文件旁，便于 LD_LIBRARY_PATH 统一查找。
            for lib in target_dir.glob("*.so*"):
                dst = found[0].parent / lib.name
                if not dst.exists():
                    shutil.copy2(lib, dst)
        return found[0]

    @property
    def model_label(self):
        return PROMPT_MODEL_CATALOG[self.model_key]["label"]

    def model_vram_gb(self, model_key=None) -> float:
        return PROMPT_MODEL_CATALOG[model_key or self.model_key]["vram_gb"]

    @property
    def is_running(self) -> bool:
        return self.ready and self.proc is not None and self.proc.poll() is None

    def status_text(self) -> str:
        device = "GPU" if self.on_gpu else "CPU"
        if self.is_running:
            return f"🟢 {self.model_label} 常驻 {device}"
        if self.released_for_vram:
            return "🟡 为生图让出显存，已暂停（点击优化自动重启）"
        if self.init_error:
            return "🔴 启动失败（点击优化重试）"
        return "⚪ 未加载（点击优化时加载）"

    def ensure_ready(self, model_key=None):
        with self._lock:
            target = self.model_key if model_key is None else model_key
            if target not in PROMPT_MODEL_CATALOG:
                raise ValueError(f"未知提示词模型：{target}")
            if target == self.model_key and self.is_running:
                return
            # Download before stopping the current model, so download failures preserve it.
            meta = PROMPT_MODEL_CATALOG[target]
            bin_path = self._ensure_llama_binary()
            model_path = hf_download_isolated(meta["repo"], meta["file"])
            self._stop_locked()
            self.model_key = target
            ngl_options = ["99", "0"] if self.has_gpu else ["0"]
            for attempt, ngl in enumerate(ngl_options):
                try:
                    self._launch_locked(bin_path, model_path, ngl)
                    return
                except Exception as exc:
                    self.ready = False
                    self.init_error = str(exc)
                    self._stop_locked()
                    if attempt + 1 < len(ngl_options):
                        print(f"[提示词模型] GPU 启动失败（可能显存不足），回退 CPU 推理：{exc}")
                        continue
                    raise

    def _launch_locked(self, bin_path: Path, model_path: Path, ngl: str):
            if True:
                cmd = [
                    str(bin_path),
                    "-m", str(model_path),
                    "--host", "127.0.0.1",
                    "--port", str(self.port),
                    "-ngl", ngl,
                    "-c", "4096",
                    "-t", str(self.cpu_cores),
                    "--jinja",
                ]
                env = os.environ.copy()
                env["LD_LIBRARY_PATH"] = f"{bin_path.parent}:/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
                log_path = WORK_DIR / "llama_prompt_llm.log"
                self.log_file = open(log_path, "w", encoding="utf-8")
                print(f"[提示词模型] 正在启动 {self.model_label}（{'GPU -ngl 99' if ngl != '0' else 'CPU'}）...")
                self.proc = subprocess.Popen(cmd, stdout=self.log_file, stderr=subprocess.STDOUT, env=env)

                start_ts = time.time()
                while True:
                    if self.proc.poll() is not None:
                        tail = log_path.read_text(errors="ignore")[-1000:]
                        raise RuntimeError(f"llama-server 异常退出:\n{tail}")
                    try:
                        with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as resp:
                            data = json.loads(resp.read().decode("utf-8"))
                        if data.get("status") == "ok":
                            self.ready = True
                            self.released_for_vram = False
                            self.init_error = None
                            self.on_gpu = ngl != "0"
                            print(f"[提示词模型就绪] {self.model_label}（耗时 {round(time.time() - start_ts, 1)}s）")
                            return
                    except Exception:
                        pass
                    if time.time() - start_ts > 240:
                        raise TimeoutError("启动本地提示词模型超时")
                    time.sleep(0.8)

    def start_background(self):
        def _bg():
            try:
                self.ensure_ready()
            except Exception as exc:
                print(f"[提示词模型后台预热提示] {exc}")

        threading.Thread(target=_bg, daemon=True).start()

    def release_for_vram(self) -> bool:
        """为生图让出显存；返回是否确实停止了进程。"""
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                print("[智能驻留] 显存不足，暂停提示词模型以释放显存（下次优化自动重启）")
                self._stop_locked()
                self.released_for_vram = True
                return True
            self.released_for_vram = True
            return False

    def stop(self):
        with self._lock:
            self._stop_locked()

    def _stop_locked(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        self.proc = None
        self.ready = False
        if self.log_file is not None:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None

    @staticmethod
    def _clean_llm_output(text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL)  # 未闭合的思考块
        cleaned = cleaned.replace("</think>", "").replace("/no_think", "").strip()
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
        cleaned = re.sub(r"^(优化后的提示词|润色后的提示词|改写结果|扩写结果|精简结果|提示词)[：:]\s*", "", cleaned).strip()
        return cleaned.strip('"“”')

    def _chat_payload(self, messages: list[dict], max_tokens: int, temperature: float, stream: bool) -> dict:
        msgs = [dict(m) for m in messages]
        if self.model_key.startswith("qwen3") and "2507" not in self.model_key:
            msgs[-1]["content"] = msgs[-1]["content"] + " /no_think"
        return {
            "messages": msgs,
            "temperature": temperature,
            "top_p": 0.9,
            "max_tokens": max_tokens,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def _stream_chat(self, messages: list[dict], max_tokens: int, temperature: float = 0.45):
        payload = self._chat_payload(messages, max_tokens, temperature, True)
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        acc = ""
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                except Exception:
                    continue
                if delta:
                    acc += delta
                    cleaned = self._clean_llm_output(acc)
                    if cleaned:
                        yield cleaned

    def stream_optimize(self, user_prompt: str, mode_label: str, num_images: int, model_key=None, target_len: int = 120):
        """流式产出 (文本, 阶段说明)；包含字数自动校验与最多 2 轮扩写/精简。"""
        with self._lock:
            self.ensure_ready(model_key)
            yield from self._stream_optimize_locked(user_prompt, mode_label, num_images, target_len)

    def _stream_optimize_locked(self, user_prompt: str, mode_label: str, num_images: int, target_len: int = 120):
        mode_guide = OPTIMIZE_MODES.get(mode_label, next(iter(OPTIMIZE_MODES.values())))
        target_len = max(20, min(500, int(target_len or 120)))
        low_len = max(15, int(round(target_len * 0.85)))
        high_len = int(round(target_len * 1.15))
        max_tok = max(200, min(1600, int(target_len * 2.4) + 120))

        img_context = (
            f"当前用户共上传了 {max(1, num_images)} 张参考原图，编号依次为："
            + "、".join(f"「图{i}」" for i in range(1, max(1, num_images) + 1))
            + "。"
            if num_images > 0
            else "当前用户计划上传至少 1 张原图（「图1」）。"
        )
        sys_prompt = (
            "你是一位专业的 AI 图生图（Image-to-Image）与多图融合提示词工程师。\n"
            f"{img_context}\n"
            f"优化侧重：{mode_guide}\n"
            "请严格遵守以下规则改写用户的中文指令：\n"
            "1. 只输出一段可直接喂给图生图大模型的中文提示词正文，不要输出任何解释、寒暄、分点标题或 Markdown 符号。\n"
            "2. 只有当用户上传了多张图或在原话中提到了图1/图2等编号时，才使用「图1」「图2」准确指代对应原图元素；绝不要凭空捏造不存在的图片编号，也不要编造原图中未提及的具体人物姓名或无关剧情。\n"
            "3. 若用户要求在画面中生成或修改特定文字，请将该目标文字用英文双引号 \"\" 括起来。\n"
            f"4. 严格控制输出篇幅在约 {target_len} 个中文字左右（{low_len} ~ {high_len} 字之间），避免凑废话。\n"
            "5. 忠实保留用户的创作意图与审美风格，不添加无关的道德评价、说教或价值判断。"
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"请按约 {target_len} 字的篇幅优化这句图生图指令：{normalize_cn_image_refs(user_prompt)}"},
        ]
        latest = ""
        for partial in self._stream_chat(messages, max_tok):
            latest = partial
            yield latest, "初稿生成中"

        # 字数自动校验：< 85% 扩写，> 120% 精简，最多额外 2 轮。
        for round_idx in range(1, 3):
            n = count_cn_chars(latest)
            if not latest or target_len * 0.85 <= n <= target_len * 1.20:
                break
            if n < target_len * 0.85:
                instr = (
                    f"下面这段图生图提示词只有约 {n} 字，目标约 {target_len} 字。请在完全保留原有内容与意图的基础上扩写，"
                    "补充光影层次、材质肌理、构图与镜头景深、色彩氛围等具体画面细节，"
                    f"输出完整的一段约 {target_len} 字的提示词正文，不要任何解释：\n{latest}"
                )
                action = "扩写"
            else:
                instr = (
                    f"下面这段图生图提示词约 {n} 字，超过目标 {target_len} 字。请精简凝练，保留核心修改意图、"
                    f"图片编号指代与关键保真约束，删去重复修饰，输出约 {target_len} 字的一段提示词正文，不要任何解释：\n{latest}"
                )
                action = "精简"
            round_msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": instr}]
            candidate = ""
            for partial in self._stream_chat(round_msgs, max_tok, temperature=0.4):
                candidate = partial
                yield candidate, f"字数校验第 {round_idx} 轮{action}中（上一版 {n} 字）"
            if candidate:
                latest = candidate
        yield latest, "完成"


    def translate_edit_to_english(self, zh_text: str, tag_fmt: str = "<Picture {i}>") -> str:
        with self._lock:
            return self._translate_locked(zh_text, tag_fmt)

    def _translate_locked(self, zh_text: str, tag_fmt: str) -> str:
        """将包含 图1~图4 的中文修图指令精准翻译为英文（供 MiniMax-H3 / LLaDA-Edit 使用）。"""
        norm_text = normalize_cn_image_refs(zh_text)
        if not contains_chinese(norm_text):
            for i in range(1, 5):
                norm_text = norm_text.replace(f"图{i}", tag_fmt.format(i=i))
            return norm_text

        masked = norm_text
        for i in range(1, 5):
            masked = masked.replace(f"图{i}", f" IMGREFTOKEN{i} ")

        translated = None
        try:
            translated = google_gtx_translate(masked)
        except Exception:
            translated = None

        if not translated and self.ready and self.proc is not None and self.proc.poll() is None:
            try:
                payload = {
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Translate the following Chinese image-editing instruction into concise, natural English. "
                                "Keep any IMGREFTOKEN1..4 placeholders and any quoted text exactly intact. "
                                "Output ONLY the English translation without explanations."
                            ),
                        },
                        {"role": "user", "content": masked},
                    ],
                    "temperature": 0.15,
                    "max_tokens": 300,
                    "stream": False,
                }
                req = urllib.request.Request(
                    f"{self.base_url}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=25) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                translated = self._clean_llm_output(res["choices"][0]["message"]["content"])
            except Exception:
                translated = None

        result = translated or masked
        for i in range(1, 5):
            result = re.sub(rf"IMGREFTOKEN\s*{i}", tag_fmt.format(i=i), result, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", result).strip()


class Img2ImgStudioBackend:
    def __init__(self, requested_engine: str = "auto", port: int = 1234, llm_port: int = 1235):
        self.hw = detect_hardware()
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.sd_server_bin = ensure_sd_server_binary(self.hw["cuda_ver"])
        self.prompt_llm = LocalPromptOptimizer(port=llm_port, cpu_cores=self.hw["cpu_cores"], has_gpu=self.hw["vram_gb"] > 0)
        self.last_seed: int | None = None
        self.residency_note = ""
        self.proc: subprocess.Popen | None = None
        self.sd_log_file = None
        self.active_engine: str | None = None
        self.last_actual_sec: float | None = None
        self.requested_engine = requested_engine
        self._engine_lock = threading.Lock()
        self.timing_path = WORK_DIR / "generation_timings.json"
        try:
            records = json.loads(self.timing_path.read_text(encoding="utf-8"))
            self.timings = records if isinstance(records, dict) else {}
        except (OSError, ValueError):
            self.timings = {}
        atexit.register(self.stop_server)

    def choose_initial_engine(self) -> str:
        if self.requested_engine in ENGINE_CATALOG:
            return self.requested_engine
        return "qwen_turbo"

    def timing_key(self, engine_key: str, res_preset: str, num_refs: int) -> str:
        # Do not mix GPU generations, VRAM/offload policies, backend releases or sizes.
        return json.dumps([
            1, SD_RELEASE_TAG, self.hw["gpu_name"], self.hw["vram_gb"],
            self.hw["cpu_cores"], self.hw["ram_gb"], engine_key,
            res_preset.split()[0], min(max(1, num_refs), ENGINE_CATALOG[engine_key]["max_refs"]),
        ], ensure_ascii=False)

    def timing_samples(self, engine_key: str, res_preset: str, num_refs: int) -> list[float]:
        values = self.timings.get(self.timing_key(engine_key, res_preset, num_refs), [])
        if not isinstance(values, list):
            return []
        return [float(x) for x in values if isinstance(x, (int, float))
                and not isinstance(x, bool) and math.isfinite(x) and x > 0][-20:]

    def estimate_seconds(self, engine_key: str, res_preset: str, num_refs: int) -> tuple[int, int] | None:
        samples = self.timing_samples(engine_key, res_preset, num_refs)
        if not samples:
            return None
        # Empirical planning range, not a statistical confidence interval.
        # Keep slow runs: dropping them recreates the systematic underestimate.
        margin = 0.35 if len(samples) < 3 else 0.20
        return (max(1, math.floor(min(samples) * (1 - margin))),
                math.ceil(max(samples) * (1 + margin)))

    def estimate_label(self, engine_key: str, res_preset: str, num_refs: int) -> str:
        estimate = self.estimate_seconds(engine_key, res_preset, num_refs)
        if estimate is None:
            return "待实测校准（暂无相同配置记录）"
        count = len(self.timing_samples(engine_key, res_preset, num_refs))
        return f"约 {estimate[0]}~{estimate[1]} 秒（同配置 {count} 次实测，非保证区间）"

    def record_timing(self, engine_key: str, res_preset: str, num_refs: int, seconds: float):
        if not math.isfinite(seconds) or seconds <= 0:
            return
        key = self.timing_key(engine_key, res_preset, num_refs)
        self.timings[key] = (self.timing_samples(engine_key, res_preset, num_refs) + [seconds])[-20:]
        try:
            temporary = self.timing_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.timings, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self.timing_path)
        except OSError as exc:
            print(f"[耗时记录] 无法保存校准记录，本次仍可使用内存记录：{exc}")

    @staticmethod
    def sampling_remaining(observations: list[tuple[float, float]], total: float) -> float | None:
        # Only distinct completed-step observations; polling duplicates are not steps.
        if len(observations) < 3:
            return None
        rates = [(t1 - t0) / (c1 - c0)
                 for (t0, c0), (t1, c1) in zip(observations, observations[1:])
                 if c1 > c0 and t1 > t0]
        if not rates:
            return None
        return max(0.0, total - observations[-1][1]) * statistics.median(rates[-5:])

    @staticmethod
    def resolution_overhead_gb(res_preset: str) -> float:
        """按出图像素估算激活/VAE 显存开销（GB）；4K 档按基础分辨率生成后超分。"""
        res_key = res_preset.split()[0]
        w, h = (int(x) for x in res_key.split("x"))
        if (w, h) in FOUR_K_BASE_MAP:
            w, h = FOUR_K_BASE_MAP[(w, h)]
            extra = 1.0  # RealESRGAN 分块超分
        else:
            extra = 0.0
        return round(1.5 + (w * h) / (1024 * 1024) * 1.6 + extra, 1)

    def image_model_vram_gb(self, engine_key: str) -> float:
        """估算生图模型常驻显存：权重体积受显存上限/CPU 卸载约束。"""
        size = ENGINE_CATALOG[engine_key]["download_gb"]
        vram = self.hw["vram_gb"]
        # 小显存机器上启动参数会启用 --offload-to-cpu / --max-vram，实际驻留约为显存 - 2GB。
        return round(min(size, max(4.0, vram - 2.0)) if vram else size, 1)

    def ensure_vram_for(self, engine_key: str, res_preset: str):
        """智能驻留：显存不足以同时容纳生图模型与提示词模型时，暂停 llama-server。"""
        if not self.prompt_llm.has_gpu:
            self.residency_note = "提示词模型运行于 CPU，不占显存"
            return
        total = self.hw["vram_gb"]
        need_img = self.image_model_vram_gb(engine_key) + self.resolution_overhead_gb(res_preset)
        llm_gb = self.prompt_llm.model_vram_gb()
        need = need_img + llm_gb
        if engine_key == "minimax" or need > total - 1.0:
            released = self.prompt_llm.release_for_vram()
            reason = "MiniMax-H3 超大模型" if engine_key == "minimax" else f"预估需 {need:.1f}GB > 可用 {total:.1f}GB"
            self.residency_note = (
                f"{reason}，" + ("已暂停提示词模型释放显存" if released else "提示词模型保持暂停")
            )
        else:
            self.residency_note = f"预估需 {need:.1f}GB ≤ {total:.1f}GB，提示词模型保持常驻"

    def top_status_text(self) -> str:
        mem = query_gpu_memory()
        mem_txt = f"{mem[0]:.1f} / {mem[1]:.1f} GB" if mem else "无 GPU"
        active = ENGINE_CATALOG[self.active_engine]["short_name"] if self.active_engine else "未加载"
        note = f" ｜ {self.residency_note}" if self.residency_note else ""
        return (
            f"🖥️ **{self.hw['gpu_name']}** ｜ 显存 **{mem_txt}** ｜ 生图模型：{active} ｜ "
            f"提示词模型：{self.prompt_llm.status_text()}{note}"
        )

    def eta_text(self, engine_key: str, res_preset: str, num_refs: int) -> str:
        est = self.estimate_label(engine_key, res_preset, max(1, num_refs))
        loaded = "" if engine_key == self.active_engine else "（需先切换加载模型，加载时间不计入）"
        warn = ""
        if engine_key == "minimax" and self.hw["ram_gb"] < ENGINE_CATALOG["minimax"]["min_ram_gb"]:
            warn = f" ⚠️ 系统内存 {self.hw['ram_gb']}GB < 40GB，MiniMax-H3 无法加载"
        return f"⏱️ 预计耗时：{est}{loaded}{warn}"

    def ensure_esrgan_model(self, progress=None) -> Path:
        UPSCALERS_DIR.mkdir(parents=True, exist_ok=True)
        target = UPSCALERS_DIR / "RealESRGAN_x4plus.pth"
        if target.exists() and target.stat().st_size > 60_000_000:
            return target
        if progress:
            progress(0.88, desc="首次使用 4K 档位：正在下载 RealESRGAN 超分权重 (~64MB)...")
        tmp_path = UPSCALERS_DIR / "RealESRGAN_x4plus.pth.tmp"
        urllib.request.urlretrieve(ESRGAN_URL, tmp_path)
        tmp_path.replace(target)
        return target

    def format_status_banner(self, selected_engine: str, res_preset: str, num_refs: int) -> str:
        meta = ENGINE_CATALOG[selected_engine]
        estimate_text = self.estimate_label(selected_engine, res_preset, num_refs)
        res_key = res_preset.split()[0].strip()
        orient = "竖屏 3:4" if int(res_key.split("x")[0]) < int(res_key.split("x")[1]) else "横屏 4:3"
        four_k_note = "（含 GPU RealESRGAN 4K 超分重绘）" if res_key in ("2880x3840", "3840x2880") else ""

        is_loaded = selected_engine == self.active_engine
        load_badge = (
            "✅ **引擎已就绪，可提交生成（可能含 CPU 卸载）**"
            if is_loaded
            else "🔄 **待切换**（下载和加载单独计时，取决于网络、磁盘和内存）"
        )

        ref_badge = (
            f"当前已插入 **`{num_refs}` 张原图**"
            if num_refs > 0
            else "⚠️ **尚未上传原图**（请至少在下方「原图 1」上传 1 张参考图片）"
        )

        extra_warn = ""
        if selected_engine == "minimax" and self.hw["ram_gb"] < meta["min_ram_gb"]:
            extra_warn = (
                f"\n> ⚠️ **内存不足预警**：当前实例系统内存仅 `{self.hw['ram_gb']} GB`，而 33B 的 MiniMax-H3 需要 `>= 40 GB` 系统内存"
                f"（请在 Colab 选 **L4** / **A100**，或为 T4 开启 **「高 RAM」**）；当前机器建议优先使用其余 5 款模型！"
            )

        actual_note = (
            f" ｜ 上一张实测耗时：**`{self.last_actual_sec} 秒`**"
            if (is_loaded and self.last_actual_sec is not None)
            else ""
        )
        llm_badge = self.prompt_llm.status_text()

        return (
            f"### ⏱️ 实时算力与速度预估面板\n"
            f"- **当前云端显卡**：`{self.hw['gpu_name']}`（显存 `{self.hw['vram_gb']} GB` ｜ 系统内存 `{self.hw['ram_gb']} GB`） ｜ **本地提示词模型（{getattr(self.prompt_llm, 'model_label', '默认模型')}）**：{llm_badge}\n"
            f"- **所选图生图模型**：`{meta['short_name']}` — {load_badge}\n"
            f"- **原图输入状态**：{ref_badge}（该模型单次最多读取 `{meta['max_refs']}` 张原图）\n"
            f"- **预计单张耗时（`{res_key}` {orient}）**：**{estimate_text}**{four_k_note}{actual_note}\n"
            "- **计时范围**：提示词处理、原图编码、推理、解码及可选超分；不含网页排队、模型下载/加载。原图尺寸、提示词长度和 CPU 负载仍会影响耗时。\n"
            f"- **模型特点**：{meta['desc']}{extra_warn}"
        )

    def download_models(self, engine: str, progress=None) -> dict[str, Path]:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if progress:
            progress(0.12, desc=f"正在检查/拉取 {ENGINE_CATALOG[engine]['short_name']} 权重文件...")

        if engine == "minimax":
            return {
                "dit": hf_download_isolated("unsloth/MiniMax-H3-Image-GGUF", "minimax_h3_image_pruned-UD-Q4_K_XL.gguf"),
                "llm": hf_download_isolated("unsloth/MiniMax-H3-GGUF", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
                "vae": hf_download_isolated("MiniMaxAI/MiniMax-H3-Image", "vae/diffusion_pytorch_model.safetensors"),
            }
        elif engine == "flux3_klein":
            return {
                "dit": hf_download_isolated("leejet/flux-3-image-klein-GGUF", "flux3-image-klein-Q5_K.gguf"),
                "llm": hf_download_isolated("Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
                "vae": hf_download_isolated("Comfy-Org/Fibo-2.0", "vae/flux2-vae.safetensors"),
            }
        elif engine == "fibo2_edit_turbo":
            return {
                "dit": hf_download_isolated("Comfy-Org/Fibo-2.0", "diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors"),
                "llm": hf_download_isolated("Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
                "mmproj": hf_download_isolated("Qwen/Qwen3-VL-4B-Instruct-GGUF", "mmproj-Qwen3VL-4B-Instruct-F16.gguf"),
                "vae": hf_download_isolated("Comfy-Org/Fibo-2.0", "vae/flux2-vae.safetensors"),
            }
        elif engine == "qwen_edit_2511":
            return {
                "dit": hf_download_isolated("unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q4_K_M.gguf"),
                "llm": hf_download_isolated("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-UD-Q4_K_XL.gguf"),
                "mmproj": hf_download_isolated("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "mmproj-F16.gguf"),
                "vae": hf_download_isolated("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors"),
            }
        elif engine == "qwen_hq":
            return {
                "dit": hf_download_isolated("unsloth/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q5_K_M.gguf"),
                "llm": hf_download_isolated("unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-UD-Q3_K_XL.gguf"),
                "mmproj": hf_download_isolated("unsloth/Qwen3-VL-8B-Instruct-GGUF", "mmproj-F16.gguf"),
                "vae": hf_download_isolated("unsloth/Qwen-Image-2.1-FP8", "vae/qwen_image_2.1_vae_bf16.safetensors"),
            }
        else:  # qwen_turbo
            return {
                "dit": hf_download_isolated("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf"),
                "llm": hf_download_isolated("unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-UD-Q3_K_XL.gguf"),
                "mmproj": hf_download_isolated("unsloth/Qwen3-VL-8B-Instruct-GGUF", "mmproj-F16.gguf"),
                "vae": hf_download_isolated("unsloth/Qwen-Image-2.1-FP8", "vae/qwen_image_2.1_vae_bf16.safetensors"),
            }

    def stop_server(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except Exception:
                self.proc.kill()
            time.sleep(1.0)
        self.proc = None
        if self.sd_log_file is not None:
            try:
                self.sd_log_file.close()
            except Exception:
                pass
            self.sd_log_file = None

    def start_engine(self, engine: str, progress=None):
        if engine == self.active_engine and self.proc is not None and self.proc.poll() is None:
            return

        meta = ENGINE_CATALOG[engine]
        if engine == "minimax" and self.hw["ram_gb"] < meta["min_ram_gb"]:
            raise RuntimeError(
                f"当前实例系统内存仅 {self.hw['ram_gb']} GB，不足以装载 34GB 的 MiniMax-H3（需 >= 40GB 内存，请选 L4 / A100 或开启高 RAM）。请切换至其余 5 款图生图模型！"
            )

        self.stop_server()
        UPSCALERS_DIR.mkdir(parents=True, exist_ok=True)
        paths = self.download_models(engine, progress=progress)

        if progress:
            progress(0.55, desc=f"正在将 {meta['short_name']} 装载进 GPU 显存...")

        cmd = [
            str(self.sd_server_bin),
            "--listen-ip",
            "127.0.0.1",
            "--listen-port",
            str(self.port),
            "--diffusion-model",
            str(paths["dit"]),
            "--llm",
            str(paths["llm"]),
            "--vae",
            str(paths["vae"]),
            "--hires-upscalers-dir",
            str(UPSCALERS_DIR),
            "--sampling-method",
            "euler",
            "--vae-tiling",
        ]

        if engine == "minimax":
            cmd += [
                "--steps",
                "6",
                "--cfg-scale",
                "1.0",
                "--sigmas",
                "minimax-h3-image",
                "--rng",
                "cpu",
                "--diffusion-fa",
            ]
            if self.hw["vram_gb"] >= 38.0:
                budget = int(self.hw["vram_gb"] - 4.0)
                cmd += ["--max-vram", str(budget)]
            elif self.hw["vram_gb"] >= 20.0:
                cmd += ["--backend", "te=cpu"]
            else:
                cmd.append("--offload-to-cpu")

        elif engine == "flux3_klein":
            cmd += [
                "--steps",
                "16",
                "--cfg-scale",
                "1.0",
                "--diffusion-fa",
            ]
            if self.hw["vram_gb"] < 12.0:
                cmd.append("--offload-to-cpu")

        elif engine == "fibo2_edit_turbo":
            cmd += [
                "--llm_vision",
                str(paths["mmproj"]),
                "--steps",
                "4",
                "--cfg-scale",
                "1.0",
                "--diffusion-fa",
            ]
            if self.hw["vram_gb"] < 15.0:
                cmd.append("--offload-to-cpu")

        elif engine == "qwen_edit_2511":
            cmd += [
                "--llm_vision",
                str(paths["mmproj"]),
                "--steps",
                "20",
                "--cfg-scale",
                "2.5",
                "--flow-shift",
                "3",
                "--model-args",
                "qwen_image_zero_cond_t=true",
                "--diffusion-fa",
            ]
            if self.hw["vram_gb"] < 21.0:
                budget = max(10.0, round(self.hw["vram_gb"] - 2.0, 1))
                cmd += ["--max-vram", str(budget)]

        elif engine == "qwen_hq":
            cmd += [
                "--llm_vision",
                str(paths["mmproj"]),
                "--steps",
                "20",
                "--cfg-scale",
                "4.0",
                "--diffusion-fa",
            ]
            if self.hw["vram_gb"] < 16.0:
                cmd += ["--max-vram", "13.5"]

        else:  # qwen_turbo
            cmd += [
                "--llm_vision",
                str(paths["mmproj"]),
                "--steps",
                "8",
                "--cfg-scale",
                "1.0",
                "--sigmas",
                "qwen-image-2.1-turbo",
                "--diffusion-fa",
            ]
            if self.hw["vram_gb"] < 14.0:
                cmd.append("--offload-to-cpu")

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{self.sd_server_bin.parent}:/usr/local/cuda/lib64:" + env.get(
            "LD_LIBRARY_PATH", ""
        )

        log_path = WORK_DIR / f"sd_server_{engine}.log"
        self.sd_log_file = open(log_path, "w", encoding="utf-8")
        print(f"[模型切换] 正在装载 {meta['short_name']} ...")
        self.proc = subprocess.Popen(cmd, stdout=self.sd_log_file, stderr=subprocess.STDOUT, env=env)

        start_ts = time.time()
        while True:
            if self.proc.poll() is not None:
                tail = log_path.read_text(errors="ignore")[-1500:]
                self.active_engine = None
                raise RuntimeError(f"{meta['short_name']} 启动异常退出:\n{tail}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/sdcpp/v1/models/status", timeout=3) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                state = st.get("state")
                if state == "ready":
                    elapsed = round(time.time() - start_ts, 1)
                    print(f"[装载完成] {meta['short_name']} 已就绪（耗时 {elapsed}s）！")
                    self.active_engine = engine
                    self.last_actual_sec = None
                    return
                elif state == "error":
                    raise RuntimeError(f"模型加载失败: {st.get('error')}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                pass
            if progress:
                waited = int(time.time() - start_ts)
                progress(min(0.92, 0.55 + waited / 180.0), desc=f"正在装载 {meta['short_name']} 至显存（已等待 {waited}s）...")
            if time.time() - start_ts > 480:
                raise TimeoutError(f"{meta['short_name']} 装载超时")
            time.sleep(1.5)

    def initialize_default(self):
        # 先装载生图模型，再按显存余量决定是否预热提示词模型（智能驻留）
        initial = self.choose_initial_engine()
        with self._engine_lock:
            try:
                self.start_engine(initial)
            except Exception as exc:
                if initial != "qwen_turbo":
                    print(f"[自动兜底] {initial} 初始化受限 ({exc})，自动切换为 阿里通义 Qwen-Image-2.1-Turbo ...")
                    self.start_engine("qwen_turbo")
                else:
                    raise
        self.ensure_vram_for(self.active_engine or initial, RES_CHOICES[1])
        if not self.prompt_llm.released_for_vram:
            self.prompt_llm.start_background()

    def build_prompt(self, engine: str, user_prompt: str, num_refs: int) -> str:
        raw = (user_prompt or "").strip()
        if not raw:
            raw = "保持原图主体结构与光影一致，提升整体清晰度与画面细节质感"
        norm_zh = normalize_cn_image_refs(raw)

        if engine == "minimax":
            en_inst = self.prompt_llm.translate_edit_to_english(norm_zh, tag_fmt="<Picture {i}>")
            if not re.match(r"^(Edit\s+<Picture\s+\d+>|subject_definitions:)", en_inst, flags=re.IGNORECASE):
                en_inst = f"Edit <Picture 1>. {en_inst}"
            return en_inst

        elif engine == "fibo2_edit_turbo":
            # Fibo 2.0 多图指令原生使用 <image_1>, <image_2>...
            return self.prompt_llm.translate_edit_to_english(norm_zh, tag_fmt="<image_{i}>")

        elif engine == "flux3_klein":
            # FLUX.3 Image Klein 英文指令遵循最精准
            return self.prompt_llm.translate_edit_to_english(norm_zh, tag_fmt="image {i}")

        else:
            # 通义 Qwen-2.1-Turbo / Qwen-Edit-2511 / Qwen-2.1：原生精通中文，多图时对齐 Picture N
            aligned = norm_zh
            if num_refs >= 2:
                for i in range(1, num_refs + 1):
                    aligned = re.sub(rf"图{i}(?!\s*\(Picture\s*{i}\))", f"图{i} (Picture {i})", aligned)
            return aligned

    @staticmethod
    def collect_ref_images(*imgs: Image.Image | None) -> list[Image.Image]:
        return [im for im in imgs if im is not None]

    @staticmethod
    def encode_ref_image_b64(img: Image.Image, max_side: int = 1280) -> str:
        """保持每张原图自身原始宽高比缩放至合理长边并对齐 32 像素，防变形且避免 2K/4K 编码膨胀。"""
        orig_w, orig_h = img.size
        scale = min(1.0, float(max_side) / float(max(orig_w, orig_h)))
        ref_w = max(256, (int(round(orig_w * scale)) // 32) * 32)
        ref_h = max(256, (int(round(orig_h * scale)) // 32) * 32)
        rgb = img.convert("RGB")
        if (ref_w, ref_h) != (orig_w, orig_h):
            rgb = rgb.resize((ref_w, ref_h), Image.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def switch_model_handler(
        self,
        engine_key: str,
        res_preset: str,
        img1: Image.Image | None,
        img2: Image.Image | None,
        img3: Image.Image | None,
        img4: Image.Image | None,
        progress=gr.Progress(),
    ):
        refs = self.collect_ref_images(img1, img2, img3, img4)
        try:
            with self._engine_lock:
                self.start_engine(engine_key, progress=progress)
            progress(1.0, desc="模型切换就绪！")
            return self.format_status_banner(engine_key, res_preset, len(refs))
        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f"模型切换失败：{exc}")

    def optimize_prompt_handler(
        self,
        current_prompt: str,
        opt_mode: str,
        target_len: int,
        prev_backup: str,
        img1: Image.Image | None,
        img2: Image.Image | None,
        img3: Image.Image | None,
        img4: Image.Image | None,
        prompt_model_key: str = DEFAULT_PROMPT_MODEL,
    ):
        raw = (current_prompt or "").strip()
        if not raw:
            raise gr.Error("请先在提示词输入框里写一句您的改图想法（例如：把图1人物换上图2的外套，背景改成夜景街头），再点优化！")

        refs = self.collect_ref_images(img1, img2, img3, img4)
        desired = max(20, min(500, int(target_len or 120)))
        if prompt_model_key not in PROMPT_MODEL_CATALOG:
            raise gr.Error("请选择有效的提示词模型")
        model_label = PROMPT_MODEL_CATALOG[prompt_model_key]["label"]
        backup = raw
        yield raw, backup, f"⏳ 正在准备 {model_label}；首次使用需要下载权重..."
        try:
            latest = raw
            for partial in self.prompt_llm.stream_optimize(raw, opt_mode, len(refs), prompt_model_key, target_len=desired):
                latest = partial
                yield latest, backup, f"✍️ {model_label} 正在实时扩写提示词..."
            yield latest, backup, "✅ 提示词优化完成（如需恢复原话可点右侧「撤回优化前原话」）"
        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f"本地提示词小模型调用出错：{exc}")

    def generate(
        self,
        engine_key: str,
        user_prompt: str,
        img1: Image.Image | None,
        img2: Image.Image | None,
        img3: Image.Image | None,
        img4: Image.Image | None,
        resolution_preset: str,
        seed: int,
        progress=gr.Progress(),
        steps: int = 0,
        cfg_scale: float = 0.0,
        negative_prompt: str = "",
    ):
        all_refs = self.collect_ref_images(img1, img2, img3, img4)
        if not all_refs:
            raise gr.Error("请至少在「原图 1」上传 1 张图片！当前为纯图生图 / 多图编辑工作台。")

        try:
            with self._engine_lock:
                self.ensure_vram_for(engine_key, resolution_preset)
                self.start_engine(engine_key, progress=progress)
                gen_start = time.perf_counter()

                meta = ENGINE_CATALOG[engine_key]
                used_refs = all_refs[: meta["max_refs"]]

                w_str, h_str = resolution_preset.split("x")
                out_w, out_h = int(w_str.strip()), int(h_str.strip().split()[0])
                is_4k = (out_w, out_h) in FOUR_K_BASE_MAP
                gen_w, gen_h = FOUR_K_BASE_MAP[(out_w, out_h)] if is_4k else (out_w, out_h)
                seed_val = int(seed) if seed is not None else -1

                final_prompt = self.build_prompt(engine_key, user_prompt, num_refs=len(used_refs))
                estimate_text = self.estimate_label(engine_key, resolution_preset, len(used_refs))

                payload: dict = {
                    "prompt": final_prompt,
                    "width": gen_w,
                    "height": gen_h,
                    "seed": seed_val,
                    "output_format": "png",
                    "ref_images": [self.encode_ref_image_b64(im) for im in used_refs],
                }
                if seed_val < 0:
                    seed_val = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
                    payload["seed"] = seed_val
                self.last_seed = seed_val
                # 高级参数：仅在用户显式设置时覆盖模型默认值（同时不计入耗时校准）。
                if steps and int(steps) > 0:
                    payload["sample_steps"] = int(steps)
                    payload["steps"] = int(steps)
                if cfg_scale and float(cfg_scale) > 0:
                    payload["cfg_scale"] = float(cfg_scale)
                if negative_prompt and negative_prompt.strip():
                    payload["negative_prompt"] = negative_prompt.strip()

                sampling_observations = []
                sampling_total = None
                previous_stage = None
                timing_valid = not ((steps and int(steps) > 0) or (cfg_scale and float(cfg_scale) > 0))
                progress(0.05, desc=f"已提交 {len(used_refs)} 张原图至 GPU（预计耗时：{estimate_text}）...")
                req = urllib.request.Request(
                    f"{self.base_url}/sdcpp/v1/img_gen",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    job_info = json.loads(resp.read().decode("utf-8"))
                job_id = job_info["id"]

                stage_names = {
                    "queued": "排队中",
                    "waiting": "等待显卡锁",
                    "preparing": "准备画布",
                    "conditioning": f"正在解析提示词与 {len(used_refs)} 张原图多模态特征",
                    "vae_encode": f"正在编码 {len(used_refs)} 张原图空间结构",
                    "sampling": "正在 GPU 上执行去噪重绘",
                    "vae_decode": "正在解码超清画面纹理",
                    "encoding": "正在输出图像",
                }

                while True:
                    time.sleep(0.7)
                    with urllib.request.urlopen(f"{self.base_url}/sdcpp/v1/jobs/{job_id}", timeout=15) as jresp:
                        job = json.loads(jresp.read().decode("utf-8"))

                    status = job.get("status")
                    prog = job.get("progress") or {}
                    stage = prog.get("stage", "generating")
                    comp = prog.get("completed")
                    tot = prog.get("total")
                    elapsed_s = round(time.perf_counter() - gen_start, 1)
                    zh_stage = stage_names.get(stage, stage)

                    live_note = ""
                    if stage == "sampling" and comp is not None and tot:
                        completed, total = float(comp), float(tot)
                        if (previous_stage != stage or sampling_total != total
                                or (sampling_observations and completed < sampling_observations[-1][1])):
                            sampling_observations = []
                        sampling_total = total
                        if completed > 0 and (not sampling_observations or completed > sampling_observations[-1][1]):
                            sampling_observations.append((time.perf_counter(), completed))
                        remaining = self.sampling_remaining(sampling_observations, total)
                        if remaining is not None:
                            live_note = f" · 采样约剩 {math.ceil(remaining)}s，另需解码" + ("及超分" if is_4k else "")
                    previous_stage = stage
                    historical = self.estimate_seconds(engine_key, resolution_preset, len(used_refs))
                    if not live_note and historical:
                        if elapsed_s > historical[1]:
                            live_note = " · 已超出历史范围，继续运行并更新实测记录"

                    if comp is not None and tot:
                        frac = 0.20 + (0.62 if is_4k else 0.70) * (float(comp) / float(tot))
                        progress(
                            min(frac, 0.86 if is_4k else 0.93),
                            desc=f"{zh_stage} ({comp}/{tot} 步 · 已用 {elapsed_s}s / 参考 {estimate_text}{live_note})",
                        )
                    elif stage == "vae_decode":
                        progress(0.86 if is_4k else 0.95, desc=f"{zh_stage} (已用 {elapsed_s}s / 参考 {estimate_text}{live_note})")
                    else:
                        progress(0.15, desc=f"{zh_stage} (已用 {elapsed_s}s / 参考 {estimate_text}{live_note})")

                    if status == "completed":
                        b64_img = job["result"]["images"][0]["b64_json"]
                        out_im = Image.open(io.BytesIO(base64.b64decode(b64_img)))

                        if is_4k:
                            upscaler_path = UPSCALERS_DIR / "RealESRGAN_x4plus.pth"
                            if not upscaler_path.exists() or upscaler_path.stat().st_size <= 60_000_000:
                                timing_valid = False  # Download duration is not inference throughput.
                            self.ensure_esrgan_model(progress=progress)
                            elapsed_s = round(time.perf_counter() - gen_start, 1)
                            progress(
                                0.92,
                                desc=f"正在 GPU 上执行 RealESRGAN 4K 超分重绘 -> {out_w}x{out_h} (已用 {elapsed_s}s)...",
                            )
                            try:
                                up_req = urllib.request.Request(
                                    f"{self.base_url}/sdcpp/v1/upscale",
                                    data=json.dumps(
                                        {
                                            "image": b64_img,
                                            "tile_size": 256,
                                            "output_format": "png",
                                        }
                                    ).encode("utf-8"),
                                    headers={"Content-Type": "application/json"},
                                    method="POST",
                                )
                                with urllib.request.urlopen(up_req, timeout=180) as uresp:
                                    up_data = json.loads(uresp.read().decode("utf-8"))
                                up_b64 = up_data["images"][0]["b64_json"]
                                up_im = Image.open(io.BytesIO(base64.b64decode(up_b64)))
                                out_im = up_im.resize((out_w, out_h), Image.LANCZOS)
                            except Exception as up_exc:
                                timing_valid = False  # Fallback is a different workload.
                                print(f"[4K 超分回退] GPU ESRGAN 异常 ({up_exc})，启用高精度 Lanczos 锐化放大")
                                out_im = out_im.resize((out_w, out_h), Image.LANCZOS).filter(
                                    ImageFilter.UnsharpMask(radius=1.4, percent=115, threshold=2)
                                )

                        out_im.load()
                        self.last_actual_sec = round(time.perf_counter() - gen_start, 1)
                        progress(1.0, desc=f"生成完成 ({out_w}x{out_h})！实际耗时 {self.last_actual_sec}s")
                        if timing_valid:
                            self.record_timing(engine_key, resolution_preset, len(used_refs), self.last_actual_sec)
                        updated_banner = self.format_status_banner(engine_key, resolution_preset, len(all_refs))
                        return out_im, final_prompt, updated_banner
                    elif status in ("failed", "cancelled"):
                        err_msg = (job.get("error") or {}).get("message", "未知后端错误")
                        raise RuntimeError(f"引擎生成失败: {err_msg}")

        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f"生图出错：{exc}")


CUSTOM_CSS = """
:root, .dark {
  --accent-a: #6366f1; --accent-b: #8b5cf6;
}
.gradio-container { max-width: 1480px !important; margin: auto; background: #0b0d17 !important; }
body, .gradio-container { color: #e5e7eb; }
#top-status { background: linear-gradient(90deg, rgba(99,102,241,.18), rgba(139,92,246,.18));
  border: 1px solid rgba(139,92,246,.35); border-radius: 16px; padding: 10px 18px; margin-bottom: 10px; }
#top-status p { margin: 0 !important; font-size: 14px; }
.card { background: #141726 !important; border: 1px solid #262a40 !important; border-radius: 18px !important;
  padding: 14px !important; margin-bottom: 12px !important; box-shadow: 0 6px 24px rgba(0,0,0,.35); }
.card-title p, .card-title h3 { margin: 0 0 6px 0 !important; font-weight: 700; color: #c7d2fe; }
#gen-btn { background: linear-gradient(90deg, var(--accent-a), var(--accent-b)) !important; border: none !important;
  color: #fff !important; font-size: 20px !important; font-weight: 800 !important; min-height: 64px; border-radius: 16px !important; }
#gen-btn:hover { filter: brightness(1.12); }
#opt-btn { background: linear-gradient(90deg, #4f46e5, #7c3aed) !important; color: #fff !important; border: none !important; border-radius: 12px !important; }
.count-badge p { color: #a5b4fc; font-size: 13px; margin: 2px 0 !important; }
#result-img { border-radius: 16px; overflow: hidden; }
#app-title h1 { background: linear-gradient(90deg, #a5b4fc, #c4b5fd); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent; font-size: 28px; margin: 4px 0 8px 0; }
@media (max-width: 900px) {
  #main-row { flex-direction: column !important; }
  #main-row > div { width: 100% !important; min-width: 100% !important; flex: 1 1 100% !important; }
  #gen-btn { font-size: 18px !important; }
}
"""

TIER_CHOICES = ["标准快速", "超清推荐", "2K 原画精修", "4K 超清放大"]
_TIER_RES = {
    ("竖屏 3:4", "标准快速"): RES_CHOICES[0],
    ("竖屏 3:4", "超清推荐"): RES_CHOICES[1],
    ("竖屏 3:4", "2K 原画精修"): RES_CHOICES[2],
    ("竖屏 3:4", "4K 超清放大"): RES_CHOICES[3],
    ("横屏 4:3", "标准快速"): RES_CHOICES[4],
    ("横屏 4:3", "超清推荐"): RES_CHOICES[5],
    ("横屏 4:3", "2K 原画精修"): RES_CHOICES[6],
    ("横屏 4:3", "4K 超清放大"): RES_CHOICES[7],
}


def resolve_res_preset(orientation: str, tier: str) -> str:
    return _TIER_RES.get((orientation, tier), RES_CHOICES[1])


def _load_gallery_images(files) -> list[Image.Image]:
    imgs = []
    for f in files or []:
        path = f[0] if isinstance(f, (list, tuple)) else (getattr(f, "name", None) or f)
        try:
            im = Image.open(path)
            im.load()
            imgs.append(im)
        except Exception:
            continue
    return imgs[:4]


def build_ui(backend: Img2ImgStudioBackend) -> gr.Blocks:
    initial_engine = backend.active_engine or "qwen_turbo"
    opt_mode_choices = list(OPTIMIZE_MODES.keys())
    has_slider = hasattr(gr, "ImageSlider")
    out_dir = WORK_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet", neutral_hue="slate", radius_size="lg")
    style_kwargs = {"theme": theme, "css": CUSTOM_CSS, "js": "() => { document.body.classList.add('dark'); }"}
    gradio_major = int(str(getattr(gr, "__version__", "4")).split(".")[0])
    if gradio_major >= 6:
        demo_ctx = gr.Blocks(title="多模型 · 云端 GPU 图生图工作台")  # Gradio 6：样式参数移至 launch()
    else:
        demo_ctx = gr.Blocks(title="多模型 · 云端 GPU 图生图工作台", **style_kwargs)
    with demo_ctx as demo:
        history_state = gr.State(value=[])
        last_result_state = gr.State(value=None)

        gr.Markdown("# 🖼️ 多模型云端 GPU 图生图工作台", elem_id="app-title")
        status_bar = gr.Markdown(backend.top_status_text(), elem_id="top-status")

        with gr.Row(elem_id="main-row", equal_height=False):
            # ───────── 左栏：输入 ─────────
            with gr.Column(scale=45, min_width=360):
                with gr.Group(elem_classes="card"):
                    gr.Markdown("① 原图（1~4 张，提示词中用 图1~图4 指代）", elem_classes="card-title")
                    src_gallery = gr.Gallery(label="原图", columns=4, height=200, type="filepath",
                                             interactive=True, object_fit="contain")
                    src_files = gr.File(label="上传原图（可多选，最多 4 张）", file_count="multiple",
                                        file_types=["image"], height=80)

                with gr.Group(elem_classes="card"):
                    gr.Markdown("② 提示词", elem_classes="card-title")
                    prompt_box = gr.Textbox(
                        lines=3, label="原始提示词",
                        placeholder="示例：保留图1人物五官不变，服装换成深灰色羊毛大衣，背景改为飘雪的傍晚城市街景",
                    )
                    with gr.Row():
                        opt_len_slider = gr.Slider(30, 400, value=120, step=10, label="目标字数")
                        prompt_model_dropdown = gr.Dropdown(
                            choices=[(v["label"], k) for k, v in PROMPT_MODEL_CATALOG.items()],
                            value=DEFAULT_PROMPT_MODEL, label="提示词模型",
                        )
                    opt_mode_radio = gr.Radio(opt_mode_choices, value=opt_mode_choices[0], label="优化侧重")
                    opt_btn = gr.Button("✨ 优化", elem_id="opt-btn")
                    optimized_box = gr.Textbox(
                        lines=5, label="优化后提示词（可编辑；非空时生成使用此框，否则使用原始提示词）",
                    )
                    count_md = gr.Markdown("目标 120 字 / 实际 0 字", elem_classes="count-badge")

                with gr.Group(elem_classes="card"):
                    gr.Markdown("③ 生图模型 + 图幅", elem_classes="card-title")
                    engine_dropdown = gr.Dropdown(
                        choices=[(ENGINE_CATALOG[k]["label"], k) for k in TAB_ORDER],
                        value=initial_engine, label="生图模型",
                    )
                    engine_desc = gr.Markdown(ENGINE_CATALOG[initial_engine]["desc"])
                    with gr.Row():
                        orient_radio = gr.Radio(["竖屏 3:4", "横屏 4:3"], value="竖屏 3:4", label="方向")
                        tier_radio = gr.Radio(TIER_CHOICES, value="超清推荐", label="档位")

                eta_md = gr.Markdown(backend.eta_text(initial_engine, RES_CHOICES[1], 0), elem_classes="count-badge")
                run_btn = gr.Button("🎨 生成图片", elem_id="gen-btn")

                with gr.Accordion("高级参数", open=False):
                    steps_slider = gr.Slider(0, 50, value=0, step=1, label="采样步数（0 = 使用模型默认）")
                    cfg_slider = gr.Slider(0, 10, value=0, step=0.1, label="CFG（0 = 使用模型默认）")
                    seed_input = gr.Number(value=-1, precision=0, label="随机种子（-1 随机）")
                    negative_box = gr.Textbox(lines=2, label="反向提示词（可选）")
                    compiled_prompt_box = gr.Textbox(label="实际发送给引擎的指令", lines=3, interactive=False)

            # ───────── 右栏：结果 ─────────
            with gr.Column(scale=55, min_width=360):
                with gr.Group(elem_classes="card"):
                    result_img = gr.Image(label="生成结果", type="pil", height=620, elem_id="result-img")
                with gr.Group(elem_classes="card"):
                    gr.Markdown("原图 vs 结果", elem_classes="card-title")
                    if has_slider:
                        compare = gr.ImageSlider(label="拖动对比", type="pil", height=420)
                    else:
                        with gr.Row():
                            compare_a = gr.Image(label="原图", type="pil", height=320)
                            compare_b = gr.Image(label="结果", type="pil", height=320)
                    with gr.Row():
                        download_file = gr.File(label="下载 PNG", interactive=False)
                        reuse_btn = gr.Button("↪️ 设为原图继续编辑")
                    info_md = gr.Markdown("尚未生成。")
                with gr.Group(elem_classes="card"):
                    history_gallery = gr.Gallery(label="历史记录", columns=4, height=220, object_fit="cover")

        # ───────── 事件 ─────────
        def files_to_gallery(files):
            paths = []
            for f in (files or [])[:4]:
                paths.append(getattr(f, "name", None) or f)
            return paths

        src_files.upload(files_to_gallery, inputs=[src_files], outputs=[src_gallery])

        def refresh_eta(eng, orient, tier, gallery):
            preset = resolve_res_preset(orient, tier)
            return backend.eta_text(eng, preset, len(_load_gallery_images(gallery)))

        def on_engine(eng, orient, tier, gallery):
            return ENGINE_CATALOG[eng]["desc"], refresh_eta(eng, orient, tier, gallery)

        engine_dropdown.change(on_engine, [engine_dropdown, orient_radio, tier_radio, src_gallery], [engine_desc, eta_md])
        for comp in (orient_radio, tier_radio, src_gallery):
            comp.change(refresh_eta, [engine_dropdown, orient_radio, tier_radio, src_gallery], [eta_md])

        def do_optimize(raw, mode, target, model_key, gallery):
            raw = (raw or "").strip()
            if not raw:
                raise gr.Error("请先在「原始提示词」里写一句改图想法再点优化。")
            target = int(target or 120)
            n_imgs = len(_load_gallery_images(gallery))
            yield gr.update(), f"⏳ 正在准备 {PROMPT_MODEL_CATALOG[model_key]['label']}（首次需下载/加载）...", backend.top_status_text()
            text = ""
            try:
                for text, stage in backend.prompt_llm.stream_optimize(raw, mode, n_imgs, model_key, target_len=target):
                    yield text, f"{stage} · 目标 {target} 字 / 实际 {count_cn_chars(text)} 字", gr.update()
            except Exception as exc:
                traceback.print_exc()
                raise gr.Error(f"提示词模型调用出错：{exc}")
            n = count_cn_chars(text)
            ok = "✅" if target * 0.85 <= n <= target * 1.20 else "⚠️ 已达最大校验轮数"
            yield text, f"{ok} 目标 {target} 字 / 实际 {n} 字", backend.top_status_text()

        opt_btn.click(do_optimize, [prompt_box, opt_mode_radio, opt_len_slider, prompt_model_dropdown, src_gallery],
                      [optimized_box, count_md, status_bar])

        def on_opt_edit(text, target):
            return f"目标 {int(target)} 字 / 实际 {count_cn_chars(text)} 字"

        optimized_box.input(on_opt_edit, [optimized_box, opt_len_slider], [count_md])
        opt_len_slider.change(on_opt_edit, [optimized_box, opt_len_slider], [count_md])

        def do_generate(eng, raw, optimized, gallery, orient, tier, seed, steps, cfg, negative, history,
                        progress=gr.Progress()):
            refs = _load_gallery_images(gallery)
            prompt = (optimized or "").strip() or (raw or "").strip()
            preset = resolve_res_preset(orient, tier)
            imgs = refs + [None] * (4 - len(refs))
            out_im, final_prompt, _ = backend.generate(
                eng, prompt, *imgs, preset, seed, progress=progress,
                steps=int(steps or 0), cfg_scale=float(cfg or 0), negative_prompt=negative or "",
            )
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = out_dir / f"img2img_{stamp}.png"
            out_im.save(path)
            history = ([(str(path), f"{ENGINE_CATALOG[eng]['short_name']} · {stamp}")] + list(history or []))[:24]
            info = (
                f"**耗时** {backend.last_actual_sec}s ｜ **种子** {backend.last_seed} ｜ **模型** {ENGINE_CATALOG[eng]['short_name']}\n\n"
                f"**图幅** {preset} ｜ **步数** {int(steps) or '默认'} ｜ **CFG** {cfg or '默认'} ｜ **原图** {len(refs)} 张"
            )
            first = refs[0].convert("RGB").resize(out_im.size) if refs else out_im
            outs = [out_im]
            outs += [(first, out_im)] if has_slider else [first, out_im]
            outs += [str(path), info, history, history, out_im, final_prompt,
                     backend.eta_text(eng, preset, len(refs)), backend.top_status_text()]
            return tuple(outs)

        compare_outputs = [compare] if has_slider else [compare_a, compare_b]
        run_btn.click(
            do_generate,
            [engine_dropdown, prompt_box, optimized_box, src_gallery, orient_radio, tier_radio, seed_input,
             steps_slider, cfg_slider, negative_box, history_state],
            [result_img, *compare_outputs, download_file, info_md, history_gallery, history_state,
             last_result_state, compiled_prompt_box, eta_md, status_bar],
        )

        def reuse(last):
            if last is None:
                raise gr.Error("还没有生成结果。")
            path = out_dir / f"src_{time.strftime('%Y%m%d_%H%M%S')}.png"
            last.save(path)
            return [str(path)]

        reuse_btn.click(reuse, [last_result_state], [src_gallery])
        demo.studio_launch_kwargs = style_kwargs if gradio_major >= 6 else {}

        try:
            timer = gr.Timer(5)
            timer.tick(backend.top_status_text, None, [status_bar])
        except Exception:
            pass

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--engine",
        choices=["auto", *TAB_ORDER],
        default="auto",
    )
    parser.add_argument("--backend-port", type=int, default=1234)
    parser.add_argument("--llm-port", type=int, default=1235)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", default=True)
    args = parser.parse_args()

    backend = Img2ImgStudioBackend(
        requested_engine=args.engine,
        port=args.backend_port,
        llm_port=args.llm_port,
    )
    backend.initialize_default()
    ui = build_ui(backend)
    ui.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share,
                      **getattr(ui, "studio_launch_kwargs", {}))


if __name__ == "__main__":
    main()
