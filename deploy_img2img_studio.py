#!/usr/bin/env python3
"""
国产多模型云端 GPU 图生图工作台 (Multi-Model Cloud GPU Image-to-Image Studio)
核心特性：
  1. 纯图生图 / 多图参考融合架构（支持同时插入 1~4 张原图，在提示词中用 图1~图4 精准调度）
  2. 网页顶部横向选项卡自由切换 6 款国产开源图生图大模型（无纯文生图凑数模型）：
     - 阿里通义 Qwen-Image-2.1-Turbo（8步多图极速编辑 · 默认首选）
     - 阿里通义 Qwen-Image-Edit-2511（20步专精一致性修图 · 防画面漂移）
     - 美团 LongCat-Image-Edit-Turbo（8步轻量双语修图 · 低显存友好）
     - 阿里通义 Qwen-Image-2.1 标准精修版（20步高细节多图编辑）
     - 蚂蚁百灵 LLaDA-Image-Turbo-Edit（4步超极速单图指令改图）
     - 稀宇 MiniMax-H3-Image（33.1B 超巨型旗舰 · 6步多图参考编辑）
  3. 内置本地轻量大语言模型（Qwen3-4B-Instruct-2507 + llama.cpp CPU 推理，零显存占用），一键流式优化/扩写图生图提示词
  4. 竖屏 (3:4) 与横屏 (4:3) 对称 4 档分辨率（最高支持 2880x3840 / 3840x2880 GPU RealESRGAN 4K 超分放大）与实时耗时预估
"""

import argparse
import atexit
import base64
import importlib.util
import io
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
LLAMA_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}/"
    f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-x64.tar.gz"
)
PROMPT_LLM_REPO = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
PROMPT_LLM_FILE = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"

ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

# 6 款国产开源【图生图 / 多图参考编辑】大模型配置与标准画幅 (864x1152 / 1152x864) 单图基准耗时表
ENGINE_CATALOG = {
    "qwen_turbo": {
        "tab_title": "⚡ 通义 Qwen-2.1-Turbo（极速多图·推荐）",
        "label": "⚡ 阿里通义 Qwen-Image-2.1-Turbo（8步多图极速编辑 · 综合首选）",
        "short_name": "阿里通义 Qwen-Image-2.1-Turbo (8步多图版)",
        "max_refs": 4,
        "min_ram_gb": 10.0,
        "download_gb": 10.0,
        "load_eta_sec": (35, 75),
        "base_time": {
            "A100": (4, 7),
            "L4": (6, 11),
            "T4": (18, 32),
            "OTHER": (12, 25),
        },
        "desc": "兼顾极速出图与多图理解：原生支持同时传入 1~4 张参考图进行换装、换背景、主体融合或局部重绘，仅需 8 步采样。",
    },
    "qwen_edit_2511": {
        "tab_title": "🎯 通义 Qwen-Edit-2511（专精一致性修图）",
        "label": "🎯 阿里通义 Qwen-Image-Edit-2511（20步专精修图 · 多主体防漂移）",
        "short_name": "阿里通义 Qwen-Image-Edit-2511 (专精修图版)",
        "max_refs": 4,
        "min_ram_gb": 12.0,
        "download_gb": 17.9,
        "load_eta_sec": (45, 95),
        "base_time": {
            "A100": (10, 16),
            "L4": (16, 26),
            "T4": (55, 88),
            "OTHER": (28, 50),
        },
        "desc": "通义专门针对「图像编辑与多图一致性」强化的修图大模型（启用 zero_cond_t 防画面漂移），人物/商品跨图保持度与几何结构极稳。",
    },
    "longcat_edit_turbo": {
        "tab_title": "🐱 美团 LongCat-Edit-Turbo（8步轻量修图）",
        "label": "🐱 美团 LongCat-Image-Edit-Turbo（6B 8步双语极速修图 · 低显存友好）",
        "short_name": "美团 LongCat-Image-Edit-Turbo (8步修图版)",
        "max_refs": 4,
        "min_ram_gb": 10.0,
        "download_gb": 10.4,
        "load_eta_sec": (30, 65),
        "base_time": {
            "A100": (3, 6),
            "L4": (5, 9),
            "T4": (15, 26),
            "OTHER": (10, 20),
        },
        "desc": "美团开源 6B 蒸馏图像编辑模型，与 Qwen-Edit-2511 共享视觉编码器，8 步极速精准改图，擅长中英文指令局部修改与文字替换，T4 亦可流畅全驻显存。",
    },
    "qwen_hq": {
        "tab_title": "🎨 通义 Qwen-2.1（20步高细节多图）",
        "label": "🎨 阿里通义 Qwen-Image-2.1 标准版（20步非蒸馏精修 · 多图高细节）",
        "short_name": "阿里通义 Qwen-Image-2.1 (20步精修版)",
        "max_refs": 4,
        "min_ram_gb": 11.0,
        "download_gb": 11.2,
        "load_eta_sec": (35, 80),
        "base_time": {
            "A100": (10, 16),
            "L4": (16, 25),
            "T4": (52, 82),
            "OTHER": (26, 48),
        },
        "desc": "与 Qwen-2.1-Turbo 共享编码器与 VAE（切换仅需增量下载主干），完整 20 步 CFG 引导采样，支持 1~4 张原图精细纹理融合及透明背景指令。",
    },
    "llada_edit_turbo": {
        "tab_title": "🐜 蚂蚁 LLaDA-Edit-Turbo（4步极速单图）",
        "label": "🐜 蚂蚁百灵 LLaDA-Image-Turbo-Edit（4步超极速单图改图 · SigVQ 语义保持）",
        "short_name": "蚂蚁百灵 LLaDA-Image-Turbo-Edit (4步单图版)",
        "max_refs": 1,
        "min_ram_gb": 12.0,
        "download_gb": 18.8,
        "load_eta_sec": (45, 95),
        "base_time": {
            "A100": (3, 5),
            "L4": (4, 8),
            "T4": (14, 25),
            "OTHER": (9, 18),
        },
        "desc": "蚂蚁集团 InclusionAI 扩散语言模型引导的 4 步超极速修图引擎（通过 SigVQ 编码器锁定「原图 1」结构语义，仅读取单张主图）。",
    },
    "minimax": {
        "tab_title": "👑 稀宇 MiniMax-H3（33B 旗舰多图）",
        "label": "👑 稀宇 MiniMax-H3-Image（33.1B 超巨型旗舰 · 6步多图参考编辑，需高内存）",
        "short_name": "稀宇 MiniMax-H3-Image (33.1B 旗舰版)",
        "max_refs": 4,
        "min_ram_gb": 40.0,
        "download_gb": 34.1,
        "load_eta_sec": (120, 260),
        "base_time": {
            "A100": (12, 22),
            "L4": (45, 72),
            "T4": (140, 195),
            "OTHER": (45, 90),
        },
        "desc": "331 亿参数全模态旗舰（含 32B 视觉语言编码器），支持多图主体抽取与光影重塑；需系统内存 >= 40GB（Colab 选 L4 / A100 或开启高 RAM）。",
    },
}

TAB_ORDER = (
    "qwen_turbo",
    "qwen_edit_2511",
    "longcat_edit_turbo",
    "qwen_hq",
    "llada_edit_turbo",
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

RES_MULTIPLIER = {
    "864x1152": 1.0,
    "1152x864": 1.0,
    "1152x1536": 1.75,
    "1536x1152": 1.75,
    "1536x2048": 3.10,
    "2048x1536": 3.10,
    "2880x3840": 1.75,
    "3840x2880": 1.75,
}

FOUR_K_BASE_MAP = {
    (2880, 3840): (1152, 1536),
    (3840, 2880): (1536, 1152),
}

FOUR_K_UPSCALE_SEC = {
    "A100": (5, 10),
    "L4": (7, 14),
    "T4": (14, 26),
    "OTHER": (10, 20),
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


class LocalPromptOptimizer:
    """
    本地轻量提示词润色小模型服务：
    使用预编译 llama.cpp (CPU) 驱动 Qwen3-4B-Instruct-2507 (Q4_K_M, ~2.3GB)，
    不抢占任何 GPU 显存，支持流式重写与多图指代优化。
    """

    def __init__(self, port: int = 1235, cpu_cores: int = 4):
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.cpu_cores = max(2, min(cpu_cores, 12))
        self.proc: subprocess.Popen | None = None
        self.log_file = None
        self._lock = threading.Lock()
        self.ready = False
        self.init_error: str | None = None
        atexit.register(self.stop)

    def _ensure_llama_binary(self) -> Path:
        LLAMA_BIN_DIR.mkdir(parents=True, exist_ok=True)
        existing = list(LLAMA_BIN_DIR.rglob("llama-server"))
        if existing:
            existing[0].chmod(0o755)
            return existing[0]

        tar_path = LLAMA_BIN_DIR / f"llama-{LLAMA_RELEASE_TAG}.tar.gz"
        print(f"[提示词小模型] 正在下载轻量推理组件 llama-server ({LLAMA_RELEASE_TAG}) ...")
        urllib.request.urlretrieve(LLAMA_TAR_URL, tar_path)
        try:
            subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(LLAMA_BIN_DIR)], check=True)
        except Exception:
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(LLAMA_BIN_DIR)
        tar_path.unlink(missing_ok=True)

        found = list(LLAMA_BIN_DIR.rglob("llama-server"))
        if not found:
            raise RuntimeError("解压 llama.cpp 后未找到 llama-server 可执行文件")
        found[0].chmod(0o755)
        return found[0]

    def ensure_ready(self):
        with self._lock:
            if self.ready and self.proc is not None and self.proc.poll() is None:
                return
            self.stop()
            try:
                bin_path = self._ensure_llama_binary()
                model_path = hf_download_isolated(PROMPT_LLM_REPO, PROMPT_LLM_FILE)
                cmd = [
                    str(bin_path),
                    "-m",
                    str(model_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.port),
                    "-c",
                    "2048",
                    "-t",
                    str(self.cpu_cores),
                ]
                env = os.environ.copy()
                env["LD_LIBRARY_PATH"] = f"{bin_path.parent}:" + env.get("LD_LIBRARY_PATH", "")
                log_path = WORK_DIR / "llama_prompt_llm.log"
                self.log_file = open(log_path, "w", encoding="utf-8")
                print("[提示词小模型] 正在启动本地 Qwen3-4B-Instruct 提示词优化引擎 ...")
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
                            self.init_error = None
                            print(f"[提示词小模型就绪] Qwen3-4B-Instruct 已上线（耗时 {round(time.time() - start_ts, 1)}s，零显存占用）")
                            return
                    except Exception:
                        pass
                    if time.time() - start_ts > 180:
                        raise TimeoutError("启动本地提示词小模型超时")
                    time.sleep(0.8)
            except Exception as exc:
                self.ready = False
                self.init_error = str(exc)
                raise

    def start_background(self):
        def _bg():
            try:
                self.ensure_ready()
            except Exception as exc:
                print(f"[提示词小模型后台预热提示] {exc}")

        threading.Thread(target=_bg, daemon=True).start()

    def stop(self):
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
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
        cleaned = re.sub(r"^(优化后的提示词|润色后的提示词|改写结果|提示词)[：:]\s*", "", cleaned).strip()
        return cleaned.strip('"“”')

    def stream_optimize(self, user_prompt: str, mode_label: str, num_images: int, target_len: int = 120):
        self.ensure_ready()
        mode_guide = OPTIMIZE_MODES.get(mode_label, next(iter(OPTIMIZE_MODES.values())))
        target_len = max(20, min(500, int(target_len or 120)))
        low_len = max(15, int(round(target_len * 0.85)))
        high_len = int(round(target_len * 1.15))
        max_tok = max(160, min(1024, int(target_len * 2.2) + 80))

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
            f"4. 严格控制输出篇幅在约 {target_len} 个中文字左右（{low_len} ~ {high_len} 字之间），字数越少越凝练精准，字数越多越丰富细腻，避免凑废话。"
        )
        payload = {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"请按约 {target_len} 字的篇幅优化这句图生图指令：{normalize_cn_image_refs(user_prompt)}"},
            ],
            "temperature": 0.45,
            "top_p": 0.9,
            "max_tokens": max_tok,
            "stream": True,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        acc = ""
        with urllib.request.urlopen(req, timeout=90) as resp:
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
                    if delta:
                        acc += delta
                        cleaned = self._clean_llm_output(acc)
                        if cleaned:
                            yield cleaned
                except Exception:
                    continue

    def translate_edit_to_english(self, zh_text: str, tag_fmt: str = "<Picture {i}>") -> str:
        """将包含 图1~图4 的中文修图指令精准翻译为英文（供 MiniMax-H3 / LLaDA-Edit 使用）。"""
        norm_text = normalize_cn_image_refs(zh_text)
        for i in range(1, 5):
            norm_text = norm_text.replace(f"图{i}", tag_fmt.format(i=i))

        if not contains_chinese(norm_text):
            return norm_text

        if self.ready and self.proc is not None and self.proc.poll() is None:
            try:
                payload = {
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Translate the following Chinese image-editing instruction into concise, natural English. "
                                "Keep any <Picture 1>, <Picture 2>, <Picture 3>, <Picture 4> tags and any quoted text exactly intact. "
                                "Output ONLY the English translation without explanations."
                            ),
                        },
                        {"role": "user", "content": norm_text},
                    ],
                    "temperature": 0.15,
                    "max_tokens": 260,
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
                out = self._clean_llm_output(res["choices"][0]["message"]["content"])
                if out:
                    return out
            except Exception:
                pass

        try:
            return google_gtx_translate(norm_text)
        except Exception:
            return norm_text


class Img2ImgStudioBackend:
    def __init__(self, requested_engine: str = "auto", port: int = 1234, llm_port: int = 1235):
        self.hw = detect_hardware()
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.sd_server_bin = ensure_sd_server_binary(self.hw["cuda_ver"])
        self.prompt_llm = LocalPromptOptimizer(port=llm_port, cpu_cores=self.hw["cpu_cores"])
        self.proc: subprocess.Popen | None = None
        self.sd_log_file = None
        self.active_engine: str | None = None
        self.last_actual_sec: float | None = None
        self.requested_engine = requested_engine
        self._engine_lock = threading.Lock()
        atexit.register(self.stop_server)

    def choose_initial_engine(self) -> str:
        if self.requested_engine in ENGINE_CATALOG:
            return self.requested_engine
        return "qwen_turbo"

    def estimate_seconds(self, engine_key: str, res_preset: str, num_refs: int) -> tuple[int, int]:
        meta = ENGINE_CATALOG[engine_key]
        eff_refs = min(max(1, num_refs), meta["max_refs"])
        res_key = res_preset.split()[0].strip()
        mult = RES_MULTIPLIER.get(res_key, 1.0)
        is_4k = res_key in ("2880x3840", "3840x2880")
        up_min, up_max = FOUR_K_UPSCALE_SEC.get(self.hw["gpu_tier"], FOUR_K_UPSCALE_SEC["OTHER"]) if is_4k else (0, 0)

        # 多图视觉与 VAE 编码开销：第 1 张基准 1.15x，每多 1 张增加约 0.14x
        ref_factor = 1.15 + 0.14 * (eff_refs - 1)

        if engine_key == "minimax" and self.hw["gpu_tier"] == "L4":
            cpu_min = 42 + 12 * (eff_refs - 1)
            cpu_max = 66 + 18 * (eff_refs - 1)
            est_min = int(round(cpu_min + 12 * mult + up_min))
            est_max = int(round(cpu_max + 22 * mult + up_max))
            return est_min, est_max

        base_min, base_max = meta["base_time"].get(self.hw["gpu_tier"], meta["base_time"]["OTHER"])
        est_min = max(2, int(round(base_min * mult * ref_factor + up_min)))
        est_max = max(est_min + 2, int(round(base_max * mult * ref_factor + up_max)))
        return est_min, est_max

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
        est_min, est_max = self.estimate_seconds(selected_engine, res_preset, num_refs)
        res_key = res_preset.split()[0].strip()
        orient = "竖屏 3:4" if int(res_key.split("x")[0]) < int(res_key.split("x")[1]) else "横屏 4:3"
        four_k_note = "（含 GPU RealESRGAN 4K 超分重绘）" if res_key in ("2880x3840", "3840x2880") else ""

        is_loaded = selected_engine == self.active_engine
        load_min, load_max = meta["load_eta_sec"]
        load_badge = (
            "✅ **当前已装载进显卡，点击生成可立即出图**"
            if is_loaded
            else f"🔄 **待切换**（首次切换约需 `{load_min}~{load_max} 秒` 下载/装载权重，切换后常驻显存）"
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
        elif selected_engine == "llada_edit_turbo" and num_refs > 1:
            extra_warn = (
                "\n> 💡 **单图引擎提示**：`蚂蚁百灵 LLaDA-Edit-Turbo` 仅支持单张主图改图，生图时将自动读取第 1 张上传的原图；"
                "如需 **多图融合（图1+图2+...）**，请点击上方通义 `Qwen`、美团 `LongCat` 或 `MiniMax-H3` 选项卡。"
            )

        actual_note = (
            f" ｜ 上一张实测耗时：**`{self.last_actual_sec} 秒`**"
            if (is_loaded and self.last_actual_sec is not None)
            else ""
        )
        llm_badge = "🟢 已就绪（零显存占用）" if self.prompt_llm.ready else "🟡 后台预热中（首次点击优化自动连接）"

        return (
            f"### ⏱️ 实时算力与速度预估面板\n"
            f"- **当前云端显卡**：`{self.hw['gpu_name']}`（显存 `{self.hw['vram_gb']} GB` ｜ 系统内存 `{self.hw['ram_gb']} GB`） ｜ **本地提示词小模型 (`Qwen3-4B`)**：{llm_badge}\n"
            f"- **所选图生图模型**：`{meta['short_name']}` — {load_badge}\n"
            f"- **原图输入状态**：{ref_badge}（该模型单次最多读取 `{meta['max_refs']}` 张原图）\n"
            f"- **预计单张耗时（`{res_key}` {orient}）**：**约 `{est_min} ~ {est_max} 秒` / 张**{four_k_note}{actual_note}\n"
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
        elif engine == "qwen_edit_2511":
            return {
                "dit": hf_download_isolated("unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q4_K_M.gguf"),
                "llm": hf_download_isolated("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-UD-Q4_K_XL.gguf"),
                "mmproj": hf_download_isolated("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "mmproj-F16.gguf"),
                "vae": hf_download_isolated("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors"),
            }
        elif engine == "longcat_edit_turbo":
            return {
                "dit": hf_download_isolated("vantagewithai/LongCat-Image-Edit-Turbo-GGUF", "LongCat-Image-Edit-Turbo-Q5_K_M.gguf"),
                "llm": hf_download_isolated("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-UD-Q4_K_XL.gguf"),
                "mmproj": hf_download_isolated("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "mmproj-F16.gguf"),
                "vae": hf_download_isolated("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors"),
            }
        elif engine == "llada_edit_turbo":
            return {
                "dit": hf_download_isolated("fszontagh/LLaDA-Image-Turbo-GGUF", "llada-image-turbo-q8_0.gguf"),
                "llm": hf_download_isolated("fszontagh/LLaDA-Image-Turbo-GGUF", "llada-image-turbo-text_encoder-q4_K.gguf"),
                "connectors": hf_download_isolated("fszontagh/LLaDA-Image-Turbo-GGUF", "llada-image-turbo-connectors-edit.safetensors"),
                "vae": hf_download_isolated("inclusionAI/LLaDA-Image-Turbo", "vae/diffusion_pytorch_model.safetensors"),
                "tokenizer": hf_download_isolated("inclusionAI/LLaDA-Image-Turbo", "tokenizer/tokenizer.json"),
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

        elif engine == "longcat_edit_turbo":
            cmd += [
                "--llm_vision",
                str(paths["mmproj"]),
                "--steps",
                "8",
                "--cfg-scale",
                "1.0",
                "--flow-shift",
                "3",
                "--diffusion-fa",
            ]
            if self.hw["vram_gb"] < 14.0:
                cmd.append("--offload-to-cpu")

        elif engine == "llada_edit_turbo":
            cmd += [
                "--tokenizer",
                str(paths["tokenizer"]),
                "--embeddings-connectors",
                str(paths["connectors"]),
                "--steps",
                "4",
                "--cfg-scale",
                "1.0",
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
        # 后台异步预热本地 Qwen3-4B 提示词小模型（CPU 运行，与 GPU 模型互不抢资源）
        self.prompt_llm.start_background()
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

        elif engine == "llada_edit_turbo":
            return self.prompt_llm.translate_edit_to_english(norm_zh, tag_fmt="the input image")

        elif engine == "longcat_edit_turbo":
            # 美团 LongCat 原生支持中英双语编辑指令
            return norm_zh

        else:
            # 通义 Qwen-2.1-Turbo / Qwen-Edit-2511 / Qwen-2.1：底层前缀为 Picture 1:, Picture 2:...
            # 多图时将 图1 -> 图1 (Picture 1) 做显式对齐，确保多图元素提取 100% 精准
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
    ):
        raw = (current_prompt or "").strip()
        if not raw:
            raise gr.Error("请先在提示词输入框里写一句您的改图想法（例如：把图1人物换上图2的外套，背景改成夜景街头），再点优化！")

        refs = self.collect_ref_images(img1, img2, img3, img4)
        desired = max(20, min(500, int(target_len or 120)))
        backup = raw
        yield raw, backup, f"⏳ 正在唤醒本地 `Qwen3-4B-Instruct` 小模型按约 `{desired} 字` 流式润色提示词..."
        try:
            latest = raw
            for partial in self.prompt_llm.stream_optimize(raw, opt_mode, len(refs), target_len=desired):
                latest = partial
                yield latest, backup, f"✍️ 本地 `Qwen3-4B-Instruct` 正在扩写中（当前 `{len(latest)} 字` / 期望 `{desired} 字`）..."
            yield latest, backup, f"✅ 提示词优化完成（实际 `{len(latest)} 字` / 期望 `{desired} 字`，如需恢复可点「撤回优化前原话」）"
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
    ):
        all_refs = self.collect_ref_images(img1, img2, img3, img4)
        if not all_refs:
            raise gr.Error("请至少在「原图 1」上传 1 张图片！当前为纯图生图 / 多图编辑工作台。")

        try:
            with self._engine_lock:
                if engine_key != self.active_engine:
                    self.start_engine(engine_key, progress=progress)

                meta = ENGINE_CATALOG[engine_key]
                used_refs = all_refs[: meta["max_refs"]]

                w_str, h_str = resolution_preset.split("x")
                out_w, out_h = int(w_str.strip()), int(h_str.strip().split()[0])
                is_4k = (out_w, out_h) in FOUR_K_BASE_MAP
                gen_w, gen_h = FOUR_K_BASE_MAP[(out_w, out_h)] if is_4k else (out_w, out_h)
                seed_val = int(seed) if seed is not None else -1

                final_prompt = self.build_prompt(engine_key, user_prompt, num_refs=len(used_refs))
                est_min, est_max = self.estimate_seconds(engine_key, resolution_preset, len(used_refs))

                payload: dict = {
                    "prompt": final_prompt,
                    "width": gen_w,
                    "height": gen_h,
                    "seed": seed_val,
                    "output_format": "png",
                    "ref_images": [self.encode_ref_image_b64(im) for im in used_refs],
                }

                gen_start = time.time()
                progress(0.05, desc=f"已提交 {len(used_refs)} 张原图至 GPU（预计总耗时 {est_min}~{est_max}s）...")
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
                    elapsed_s = round(time.time() - gen_start, 1)
                    zh_stage = stage_names.get(stage, stage)

                    if comp is not None and tot:
                        frac = 0.20 + (0.62 if is_4k else 0.70) * (float(comp) / float(tot))
                        progress(
                            min(frac, 0.86 if is_4k else 0.93),
                            desc=f"{zh_stage} ({comp}/{tot} 步 · 已用 {elapsed_s}s / 预计 {est_min}~{est_max}s)",
                        )
                    elif stage == "vae_decode":
                        progress(0.86 if is_4k else 0.95, desc=f"{zh_stage} (已用 {elapsed_s}s / 预计 {est_min}~{est_max}s)")
                    else:
                        progress(0.15, desc=f"{zh_stage} (已用 {elapsed_s}s / 预计 {est_min}~{est_max}s)")

                    if status == "completed":
                        b64_img = job["result"]["images"][0]["b64_json"]
                        out_im = Image.open(io.BytesIO(base64.b64decode(b64_img)))

                        if is_4k:
                            self.ensure_esrgan_model(progress=progress)
                            elapsed_s = round(time.time() - gen_start, 1)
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
                                print(f"[4K 超分回退] GPU ESRGAN 异常 ({up_exc})，启用高精度 Lanczos 锐化放大")
                                out_im = out_im.resize((out_w, out_h), Image.LANCZOS).filter(
                                    ImageFilter.UnsharpMask(radius=1.4, percent=115, threshold=2)
                                )

                        self.last_actual_sec = round(time.time() - gen_start, 1)
                        progress(1.0, desc=f"生成完成 ({out_w}x{out_h})！实际耗时 {self.last_actual_sec}s")
                        updated_banner = self.format_status_banner(engine_key, resolution_preset, len(all_refs))
                        return out_im, final_prompt, updated_banner
                    elif status in ("failed", "cancelled"):
                        err_msg = (job.get("error") or {}).get("message", "未知后端错误")
                        raise RuntimeError(f"引擎生成失败: {err_msg}")

        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f"生图出错：{exc}")


def build_ui(backend: Img2ImgStudioBackend) -> gr.Blocks:
    initial_engine = backend.active_engine
    initial_res = RES_CHOICES[1]  # 默认 1152x1536 超清推荐档
    opt_mode_choices = list(OPTIMIZE_MODES.keys())

    with gr.Blocks(title="国产多模型云端 GPU 图生图工作台") as demo:
        gr.Markdown("# 🖼️ 国产六大模型自由切换 · 云端 GPU 图生图 / 多图融合工作台")
        selected_engine_state = gr.State(value=initial_engine)
        backup_prompt_state = gr.State(value="")

        gr.Markdown("### 👇 1. 点击【模型选项卡】切换不同国产图生图大模型（自动联动刷新预计耗时）")
        tab_items = {}
        with gr.Tabs(selected=initial_engine):
            for eng_key in TAB_ORDER:
                meta = ENGINE_CATALOG[eng_key]
                ref_cap = f"支持最多 {meta['max_refs']} 张原图融合/编辑" if meta["max_refs"] > 1 else "单张主图极速改图（读取图1）"
                with gr.Tab(meta["tab_title"], id=eng_key) as t_item:
                    gr.Markdown(
                        f"**{meta['label']}** ｜ 🖼️ {ref_cap} ｜ 权重体积约 `{meta['download_gb']} GB`"
                    )
                    tab_items[eng_key] = t_item

        with gr.Row():
            with gr.Column(scale=6):
                status_banner = gr.Markdown(
                    value=backend.format_status_banner(initial_engine, initial_res, 0)
                )
                switch_btn = gr.Button(
                    "🔄 立即预加载/切换至当前选项卡模型（也可直接点最下方「立即生成」自动切换）",
                    size="sm",
                )

                gr.Markdown(
                    "### 🖼️ 2. 插入参考原图（可上传 1 ~ 4 张，在下方提示词中用 `图1` `图2` `图3` `图4` 对应指代）"
                )
                with gr.Row():
                    img1_box = gr.Image(type="pil", label="原图 1（必选主图 · 对应「图1」）", height=185)
                    img2_box = gr.Image(type="pil", label="原图 2（可选参考 · 对应「图2」）", height=185)
                with gr.Row():
                    img3_box = gr.Image(type="pil", label="原图 3（可选参考 · 对应「图3」）", height=185)
                    img4_box = gr.Image(type="pil", label="原图 4（可选参考 · 对应「图4」）", height=185)

                gr.Markdown("### 📝 3. 输入图生图提示词 & 本地小模型一键润色")
                prompt_box = gr.Textbox(
                    value="",
                    lines=4,
                    label="编辑 / 融合指令（支持直接用自然中文描述修改内容与原图编号）",
                    placeholder=(
                        "示例 1（单图编辑）：保留图1人物五官与神态不变，将服装改为深灰色羊毛大衣，背景替换为飘雪的傍晚城市街景，电影感柔和光影\n"
                        "示例 2（多图融合）：让图1中的模特穿上图2的连衣裙，手提图3的皮包，置身于图4的阳光花园露台场景中，光影自然融合"
                    ),
                )

                with gr.Group():
                    opt_mode_radio = gr.Radio(
                        choices=opt_mode_choices,
                        value=opt_mode_choices[0],
                        label="🧠 本地提示词小模型 (Qwen3-4B-Instruct) 优化侧重",
                    )
                    opt_len_slider = gr.Slider(
                        minimum=30,
                        maximum=400,
                        step=10,
                        value=120,
                        label="📏 期望优化后的提示词字数 / 词量（约 N 字，可拖动或直接输入数字）",
                    )
                    with gr.Row():
                        opt_btn = gr.Button("✨ 用本地小模型优化提示词", variant="secondary")
                        undo_btn = gr.Button("↩️ 撤回优化前原话", size="sm")
                    llm_status_md = gr.Markdown("💡 *写一句简短想法、调好期望字数后点击「用本地小模型优化提示词」，本地 Qwen3-4B 将自动补全保真约束与画面细节（不占用显卡显存）。*")

                with gr.Row():
                    res_dropdown = gr.Dropdown(
                        choices=RES_CHOICES,
                        value=initial_res,
                        label="📐 输出画幅方向与分辨率（竖屏4档 + 横屏对称4档，最高支持 4K 超分）",
                    )
                    seed_input = gr.Number(value=-1, precision=0, label="🎲 随机种子 (-1 为每次随机)")

                run_btn = gr.Button("🚀 立即执行图生图渲染", variant="primary", size="lg")

                with gr.Accordion("查看发送给底层图生图引擎的实际执行指令", open=False):
                    compiled_prompt_box = gr.Textbox(label="底层实际执行指令", lines=3, interactive=False)

            with gr.Column(scale=5):
                output_img = gr.Image(label="图生图输出结果（支持右上角一键下载原图）", type="pil", height=680)

        img_inputs = [img1_box, img2_box, img3_box, img4_box]

        def count_valid_imgs(i1, i2, i3, i4) -> int:
            return sum(1 for x in (i1, i2, i3, i4) if x is not None)

        def make_on_tab_select(eng_key: str):
            def _on_select(r_preset: str, i1, i2, i3, i4):
                n = count_valid_imgs(i1, i2, i3, i4)
                return eng_key, backend.format_status_banner(eng_key, r_preset, n)

            return _on_select

        for eng_key, t_item in tab_items.items():
            t_item.select(
                make_on_tab_select(eng_key),
                inputs=[res_dropdown, *img_inputs],
                outputs=[selected_engine_state, status_banner],
            )

        def refresh_eta(eng_key: str, r_preset: str, i1, i2, i3, i4):
            return backend.format_status_banner(eng_key, r_preset, count_valid_imgs(i1, i2, i3, i4))

        res_dropdown.change(refresh_eta, inputs=[selected_engine_state, res_dropdown, *img_inputs], outputs=[status_banner])
        for box in img_inputs:
            box.change(refresh_eta, inputs=[selected_engine_state, res_dropdown, *img_inputs], outputs=[status_banner])

        switch_btn.click(
            backend.switch_model_handler,
            inputs=[selected_engine_state, res_dropdown, *img_inputs],
            outputs=[status_banner],
        )

        opt_btn.click(
            backend.optimize_prompt_handler,
            inputs=[prompt_box, opt_mode_radio, opt_len_slider, backup_prompt_state, *img_inputs],
            outputs=[prompt_box, backup_prompt_state, llm_status_md],
        )

        def restore_backup(cur: str, bak: str):
            if bak:
                return bak, "↩️ 已恢复为您优化前的原始提示词。"
            return cur, "💡 当前没有可撤回的历史原话。"

        undo_btn.click(
            restore_backup,
            inputs=[prompt_box, backup_prompt_state],
            outputs=[prompt_box, llm_status_md],
        )

        run_btn.click(
            backend.generate,
            inputs=[selected_engine_state, prompt_box, *img_inputs, res_dropdown, seed_input],
            outputs=[output_img, compiled_prompt_box, status_banner],
        )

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
    ui.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
