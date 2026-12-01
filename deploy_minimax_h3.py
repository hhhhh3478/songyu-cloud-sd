#!/usr/bin/env python3
"""
国产四大旗舰模型自由切换版 · 云端 GPU 生图工作台（针对《凡人修仙传·宋玉》定制）
支持在网页界面内随时手动切换：
  1. 阿里通义 Qwen-Image-2.1-Turbo（8步蒸馏极速版 · 支持宋玉3D原图锁脸）
  2. 阿里通义 Z-Image-Turbo（6B 闪电文生图版 · 全场最快秒出）
  3. 阿里通义 Qwen-Image-2.1 标准精修版（20步高细节版 · 支持宋玉3D原图锁脸）
  4. MiniMax-H3-Image（33.1B 超巨型全模态旗舰 · 6步直出 + 宋玉3D原图锁脸）
并根据当前实际识别到的 GPU 型号（T4 / L4 / A100）与分辨率，实时动态估算单张生图耗时。
"""

import argparse
import atexit
import base64
import io
import json
import os
import re
import shutil
import subprocess
import time
import traceback
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import gradio as gr
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter

WORK_DIR = Path(".").resolve()
MODELS_DIR = WORK_DIR / "models"
UPSCALERS_DIR = MODELS_DIR / "upscalers"
SD_BIN_DIR = WORK_DIR / "sd_bin"
DEFAULT_REF_PATH = WORK_DIR / "songyu_ref.jpg"

SD_RELEASE_TAG = "master-982-0518b34-u27b9ddc"
SD_RELEASE_BASE = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{SD_RELEASE_TAG}"
ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

# 四大可选国产开源生图模型元数据与基准耗时表（单位：秒，按 864x1152 / 1152x864 标准画幅基准）
ENGINE_CATALOG = {
    "qwen_turbo": {
        "tab_title": "⚡ 通义 Qwen-2.1-Turbo（极速锁脸·推荐）",
        "label": "⚡ 阿里通义 Qwen-Image-2.1-Turbo（8步极速 + 宋玉3D锁脸 · 综合最推荐）",
        "short_name": "阿里通义 Qwen-Image-2.1-Turbo (8步锁脸版)",
        "supports_ref": True,
        "min_ram_gb": 10.0,
        "download_gb": 10.0,
        "load_eta_sec": (35, 75),
        # 不同显卡在标准画幅 (864x1152 / 1152x864) 下的预计生图秒数区间 (min_s, max_s)
        "base_time": {
            "A100": (3, 6),
            "L4": (5, 9),
            "T4": (16, 28),
            "OTHER": (10, 22),
        },
        "desc": "兼顾速度与角色还原度：支持读取宋玉 3D 原图锁死五官发饰，仅需 8 步采样且 100% 常驻显存。",
    },
    "minimax": {
        "tab_title": "👑 MiniMax-H3（33B 旗舰锁脸）",
        "label": "👑 MiniMax-H3-Image（33.1B 超巨型旗舰 · 6步直出 + 宋玉3D锁脸，需高内存）",
        "short_name": "MiniMax-H3-Image (33.1B 旗舰版)",
        "supports_ref": True,
        "min_ram_gb": 40.0,
        "download_gb": 34.1,
        "load_eta_sec": (120, 260),
        "base_time": {
            "A100": (10, 18),
            "L4": (45, 72),
            "T4": (135, 190),
            "OTHER": (45, 90),
        },
        "desc": "全球榜单前四的 331 亿参数巨无霸（含 32B 视觉语言编码器），需系统内存 >= 40GB（选 L4 或 A100 即可）；A100 下全 GPU 直驱极快，L4 下约 1~2 分钟出图。",
    },
    "qwen_hq": {
        "tab_title": "🎨 通义 Qwen-2.1（20步精修锁脸）",
        "label": "🎨 阿里通义 Qwen-Image-2.1 标准精修版（20步高细节 + 宋玉3D锁脸）",
        "short_name": "阿里通义 Qwen-Image-2.1 (20步高细节锁脸版)",
        "supports_ref": True,
        "min_ram_gb": 11.0,
        "download_gb": 11.2,
        "load_eta_sec": (35, 80),
        "base_time": {
            "A100": (9, 14),
            "L4": (14, 22),
            "T4": (48, 75),
            "OTHER": (25, 45),
        },
        "desc": "完整 20 步非蒸馏采样，支持宋玉 3D 原图锁脸，丝绸纹理与银丝刺绣细节更丰富，耗时约为 Turbo 版的 2.5 倍。",
    },
    "zimage_turbo": {
        "tab_title": "🚀 通义 Z-Image-Turbo（6B 闪电最快）",
        "label": "🚀 阿里通义 Z-Image-Turbo（6B 闪电纯文生图 · 全场最快秒出）",
        "short_name": "阿里通义 Z-Image-Turbo (6B 闪电文生图)",
        "supports_ref": False,
        "min_ram_gb": 8.0,
        "download_gb": 7.6,
        "load_eta_sec": (25, 55),
        "base_time": {
            "A100": (2, 4),
            "L4": (3, 6),
            "T4": (10, 18),
            "OTHER": (8, 16),
        },
        "desc": "速度极致之选：阿里通义 6B S3-DiT 架构，东方仙侠美女光影极佳；属纯文生图引擎（自动用文字描述还原宋玉特征，不读取参考图）。",
    },
}

LABEL_TO_ENGINE = {v["label"]: k for k, v in ENGINE_CATALOG.items()}

# 竖屏 (3:4) 与横屏 (4:3) 完全对称的 4 档分辨率选项（已移除方形画幅）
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

# 分辨率相对于标准档 (~1.0 MP) 的原生采样算力倍率（4K 档采用 1.5K 原生采样 + GPU RealESRGAN 超分重绘）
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

# 4K 档位对应的原生 DiT 采样尺寸与 GPU RealESRGAN 超分附加秒数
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

XIANXIA_GLOSSARY = [
    ("凡人修仙传", "Chinese xianxia 3D donghua CG animation style"),
    ("国漫3D建模", "high-end Chinese 3D donghua CG animation render"),
    ("国漫3D", "high-end Chinese 3D donghua CG render"),
    ("虚幻5引擎", "Unreal Engine 5 subsurface scattering and cinematic ray-traced lighting"),
    ("宋玉（落云宗白凤仙子）", "gorgeous young Chinese immortal fairy woman"),
    ("白凤仙子", "graceful Chinese immortal fairy woman"),
    ("宋玉", "gorgeous young Chinese immortal fairy woman"),
    ("白玉发冠", "white carved jade tiara crown on top of head"),
    ("白色小羽毛发饰", "two symmetrical small white feather hair ornaments near both ears"),
    ("白羽发饰", "two symmetrical small white feather hair ornaments near both ears"),
    ("抹胸", "sleeveless off-shoulder strapless silk moxiong bandeau top"),
    ("肚兜", "traditional Chinese silk halter dudou top with bare shoulders and back"),
    ("留仙裙", "flowing translucent layered fairy chiffon skirt"),
    ("披帛", "sheer gossamer silk ribbon shawl draped loosely over bare arms"),
    ("高开叉", "high side-slit"),
    ("水榭", "waterside carved wooden pavilion"),
]

PRESETS = {
    "宋玉 · 仙峰灵泉挂脖薄纱肚兜裙（推荐清凉款）": (
        "超高清大师级国漫3D建模渲染，虚幻5引擎柔和电影光影，"
        "宋玉穿着非常清凉轻薄的冰青色半透明真丝挂脖肚兜夏装（胸前点缀精致银丝白凤刺绣），"
        "露出白皙细腻的双肩、修长手臂与锁骨间的红绳白玉吊坠，纤细腰间系着深靛蓝色丝带，"
        "下身搭配若隐若现的浅青色半透明薄纱短款裹裙，微湿的黑色长直发披散肩头，"
        "慵懒斜倚在云雾缭绕的仙峰露天灵泉白玉池畔，清澈泉水漂浮粉色荷花瓣，水雾氤氲，眼神迷离温柔望向镜头"
    ),
    "宋玉 · 夏日竹林水榭露肩真丝抹胸裙": (
        "超高清大师级凡人修仙传国漫3D建模渲染，虚幻5引擎金色夕阳光影，"
        "宋玉穿着清凉的古风仙侠夏装：浅青色露肩真丝抹胸上衣，露出白皙双肩与精致锁骨，"
        "手臂轻挽半透明青白色薄纱披帛随微风飘起，深蓝色丝绸束腰勾勒曼妙腰臀曲线，"
        "下身是飘逸半透明浅青色高开叉薄纱长裙，修长双腿若隐若现，赤足优雅坐在竹林荷花水榭木栏杆上"
    ),
    "宋玉 · 闺房烛光轻纱吊带睡裙": (
        "超高清大师级国漫3D建模渲染，虚幻5引擎温暖烛光与月色交织，"
        "宋玉在古风仙门雕花木床软榻上侧卧回眸，身穿极薄的素白与浅青渐变真丝细吊带清凉纱衣，"
        "薄如蝉翼的轻纱贴合曼妙身姿，露出大片白皙香肩与修长小腿，红绳白玉坠垂在锁骨前，"
        "周围垂落半透明青色床幔，神情慵懒娇憨，仙气与妩媚并存"
    ),
}

_TRANSLATION_CACHE: dict[str, str] = {}


def contains_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def google_gtx_translate(text: str) -> str:
    q = urllib.parse.quote(text)
    url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl=en&dt=t&q={q}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return "".join(seg[0] for seg in data[0] if seg and seg[0])


def translate_zh_to_en(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if not contains_chinese(text):
        return text
    if text in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[text]

    working = text.replace("，", ", ").replace("；", ", ").replace("、", ", ").replace("：", ": ")
    for zh_term, en_term in XIANXIA_GLOSSARY:
        if zh_term in working:
            working = working.replace(zh_term, f" {en_term} ")

    if contains_chinese(working):
        try:
            en_text = google_gtx_translate(working)
        except Exception:
            en_text = working
    else:
        en_text = working

    en_text = re.sub(r"\s+", " ", en_text).strip(" ,")
    _TRANSLATION_CACHE[text] = en_text
    return en_text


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
    if "A100" in upper_gpu or "H100" in upper_gpu or "H200" in upper_gpu:
        gpu_tier = "A100"
    elif "L4" in upper_gpu or "4090" in upper_gpu or "3090" in upper_gpu or "6000" in upper_gpu:
        gpu_tier = "L4"
    elif "T4" in upper_gpu or "P100" in upper_gpu or "V100" in upper_gpu:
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
            print(f"[引擎安装] 正在下载预编译 CUDA 推理内核 ({cv}) ...")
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
            print(f"[引擎就绪] {first_line} ({cv})")
            return bin_path

    raise RuntimeError("无法启动 sd-server，请确认 Colab 已选择 GPU 运行时。")


class MultiModelBackend:
    def __init__(self, requested_engine: str = "auto", port: int = 1234):
        self.hw = detect_hardware()
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.sd_server_bin = ensure_sd_server_binary(self.hw["cuda_ver"])
        self.proc = None
        self.active_engine: str | None = None
        self.last_actual_sec: float | None = None
        self.requested_engine = requested_engine
        atexit.register(self.stop_server)

    def choose_initial_engine(self) -> str:
        if self.requested_engine in ENGINE_CATALOG:
            return self.requested_engine
        # 默认先秒开 10GB 的 Qwen-Image-2.1-Turbo（不到 1 分钟即可打开网页），进入网页后可随时一键热切 MiniMax-H3 / Z-Image-Turbo
        return "qwen_turbo"

    def estimate_seconds(self, engine_key: str, res_preset: str, has_ref: bool) -> tuple[int, int]:
        meta = ENGINE_CATALOG[engine_key]
        res_key = res_preset.split()[0].strip()
        mult = RES_MULTIPLIER.get(res_key, 1.0)
        is_4k = res_key in ("2880x3840", "3840x2880")
        up_min, up_max = FOUR_K_UPSCALE_SEC.get(self.hw["gpu_tier"], FOUR_K_UPSCALE_SEC["OTHER"]) if is_4k else (0, 0)

        # L4 (24GB) 跑 MiniMax-H3 时：32B 编码器在 CPU 耗时固定 (~43~68s)，仅 DiT+VAE 随画幅倍率缩放
        if engine_key == "minimax" and self.hw["gpu_tier"] == "L4":
            cpu_min, cpu_max = (43, 68) if has_ref else (28, 45)
            est_min = int(round(cpu_min + 12 * mult + up_min))
            est_max = int(round(cpu_max + 22 * mult + up_max))
            return est_min, est_max

        base_min, base_max = meta["base_time"].get(self.hw["gpu_tier"], meta["base_time"]["OTHER"])
        ref_factor = 1.22 if (has_ref and meta["supports_ref"]) else 1.0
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

    def format_status_banner(self, selected_engine: str, res_preset: str, has_ref: bool) -> str:
        meta = ENGINE_CATALOG[selected_engine]
        est_min, est_max = self.estimate_seconds(selected_engine, res_preset, has_ref)
        res_key = res_preset.split()[0].strip()
        orient = "竖屏 3:4" if int(res_key.split("x")[0]) < int(res_key.split("x")[1]) else "横屏 4:3"
        four_k_note = "（含 GPU RealESRGAN 4K 超分重绘）" if res_key in ("2880x3840", "3840x2880") else ""

        is_loaded = selected_engine == self.active_engine
        load_min, load_max = meta["load_eta_sec"]

        if is_loaded:
            load_badge = "✅ **当前已装载进显卡，点击生成可立即出图**"
        else:
            load_badge = f"🔄 **待切换**（首次切换约需 `{load_min}~{load_max} 秒` 下载/装载权重，切换后即常驻显存）"

        ram_warn = ""
        if selected_engine == "minimax" and self.hw["ram_gb"] < meta["min_ram_gb"]:
            ram_warn = (
                f"\n> ⚠️ **内存不足预警**：当前实例系统内存仅 `{self.hw['ram_gb']} GB`，而 33B 的 MiniMax-H3 需要 `>= 40 GB` 系统内存"
                f"（需在 Colab 选择 **L4** 或 **A100**，或给 T4 打开 **「高 RAM」**），否则切换会因内存不足失败；建议当前机器优先使用其余三个阿里通义模型！"
            )
        elif selected_engine == "zimage_turbo" and has_ref:
            ram_warn = "\n> 💡 **提示**：`Z-Image-Turbo` 为纯文生图闪电引擎，生图时会自动忽略参考图并通过文字特征绘制宋玉；如需 **1:1 锁死参考图五官**，请选 `Qwen-Image-2.1-Turbo` 或 `MiniMax-H3`。"

        actual_note = (
            f" ｜ 上一张实测耗时：**`{self.last_actual_sec} 秒`**"
            if (is_loaded and self.last_actual_sec is not None)
            else ""
        )

        return (
            f"### ⏱️ 实时算力与速度预估面板\n"
            f"- **当前云端显卡**：`{self.hw['gpu_name']}`（显存 `{self.hw['vram_gb']} GB` ｜ 系统内存 `{self.hw['ram_gb']} GB`）\n"
            f"- **所选模型状态**：`{meta['short_name']}` — {load_badge}\n"
            f"- **预计单张生图耗时（`{res_key}` {orient}）**：**约 `{est_min} ~ {est_max} 秒` / 张**{four_k_note}{actual_note}\n"
            f"- **模型特点**：{meta['desc']}{ram_warn}"
        )

    def download_models(self, engine: str, progress=None) -> dict[str, Path]:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if progress:
            progress(0.12, desc=f"正在检查/下载 {ENGINE_CATALOG[engine]['short_name']} 权重文件...")

        if engine == "minimax":
            dit = Path(
                hf_hub_download(
                    repo_id="unsloth/MiniMax-H3-Image-GGUF",
                    filename="minimax_h3_image_pruned-UD-Q4_K_XL.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            llm = Path(
                hf_hub_download(
                    repo_id="unsloth/MiniMax-H3-GGUF",
                    filename="qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            vae = Path(
                hf_hub_download(
                    repo_id="MiniMaxAI/MiniMax-H3-Image",
                    filename="vae/diffusion_pytorch_model.safetensors",
                    local_dir=str(MODELS_DIR),
                )
            )
            return {"dit": dit, "llm": llm, "vae": vae}

        elif engine == "zimage_turbo":
            dit = Path(
                hf_hub_download(
                    repo_id="jayn7/Z-Image-Turbo-GGUF",
                    filename="z_image_turbo-Q4_K_M.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            llm = Path(
                hf_hub_download(
                    repo_id="unsloth/Qwen3-4B-Instruct-2507-GGUF",
                    filename="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            vae = Path(
                hf_hub_download(
                    repo_id="Comfy-Org/z_image_turbo",
                    filename="split_files/vae/ae.safetensors",
                    local_dir=str(MODELS_DIR),
                )
            )
            return {"dit": dit, "llm": llm, "vae": vae}

        elif engine == "qwen_hq":
            dit = Path(
                hf_hub_download(
                    repo_id="unsloth/Qwen-Image-2.1-GGUF",
                    filename="qwen-image-2.1-Q5_K_M.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            llm = Path(
                hf_hub_download(
                    repo_id="unsloth/Qwen3-VL-8B-Instruct-GGUF",
                    filename="Qwen3-VL-8B-Instruct-UD-Q3_K_XL.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            mmproj = Path(
                hf_hub_download(
                    repo_id="unsloth/Qwen3-VL-8B-Instruct-GGUF",
                    filename="mmproj-F16.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            vae = Path(
                hf_hub_download(
                    repo_id="unsloth/Qwen-Image-2.1-FP8",
                    filename="vae/qwen_image_2.1_vae_bf16.safetensors",
                    local_dir=str(MODELS_DIR),
                )
            )
            return {"dit": dit, "llm": llm, "mmproj": mmproj, "vae": vae}

        else:  # qwen_turbo
            dit = Path(
                hf_hub_download(
                    repo_id="unsloth/Qwen-Image-2.1-Turbo-GGUF",
                    filename="qwen-image-2.1-turbo-Q4_K_M.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            llm = Path(
                hf_hub_download(
                    repo_id="unsloth/Qwen3-VL-8B-Instruct-GGUF",
                    filename="Qwen3-VL-8B-Instruct-UD-Q3_K_XL.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            mmproj = Path(
                hf_hub_download(
                    repo_id="unsloth/Qwen3-VL-8B-Instruct-GGUF",
                    filename="mmproj-F16.gguf",
                    local_dir=str(MODELS_DIR),
                )
            )
            vae = Path(
                hf_hub_download(
                    repo_id="unsloth/Qwen-Image-2.1-FP8",
                    filename="vae/qwen_image_2.1_vae_bf16.safetensors",
                    local_dir=str(MODELS_DIR),
                )
            )
            return {"dit": dit, "llm": llm, "mmproj": mmproj, "vae": vae}

    def stop_server(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except Exception:
                self.proc.kill()
            time.sleep(1.0)
        self.proc = None

    def start_engine(self, engine: str, progress=None):
        if engine == self.active_engine and self.proc is not None and self.proc.poll() is None:
            return

        meta = ENGINE_CATALOG[engine]
        if engine == "minimax" and self.hw["ram_gb"] < meta["min_ram_gb"]:
            raise RuntimeError(
                f"当前机器系统内存仅 {self.hw['ram_gb']} GB，不足以装载 34GB 的 MiniMax-H3（需 >= 40GB 内存，请在 Colab 开启「高 RAM」或切换 A100）。请改选阿里通义 Qwen-Image-2.1-Turbo 或 Z-Image-Turbo！"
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
            # A100 40GB/80GB/H100 (显存 >=38GB): 总权重 34.1GB 可上 GPU，用 --max-vram 预留 4GB 2K 解码缓冲区，避免 32B 编码器落到 CPU 慢跑 4 分钟！
            if self.hw["vram_gb"] >= 38.0:
                budget = int(self.hw["vram_gb"] - 4.0)
                cmd += ["--max-vram", str(budget)]
            elif self.hw["vram_gb"] >= 20.0:
                # L4 24GB: DiT 驻留 GPU，32B 文本编码器放 CPU
                cmd += ["--backend", "te=cpu"]
            else:
                cmd.append("--offload-to-cpu")

        elif engine == "zimage_turbo":
            cmd += [
                "--steps",
                "9",
                "--cfg-scale",
                "1.0",
                "--diffusion-fa",
            ]
            if self.hw["vram_gb"] < 10.0:
                cmd.append("--offload-to-cpu")

        elif engine == "qwen_hq":
            cmd += [
                "--llm_vision",
                str(paths["mmproj"]),
                "--steps",
                "20",
                "--cfg-scale",
                "1.0",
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
        log_file = open(log_path, "w", encoding="utf-8")
        print(f"[模型切换] 正在装载 {meta['short_name']} ...")
        self.proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)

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
        initial = self.choose_initial_engine()
        try:
            self.start_engine(initial)
        except Exception as exc:
            if initial != "qwen_turbo":
                print(f"[自动兜底] {initial} 初始化受限 ({exc})，自动切换为 阿里通义 Qwen-Image-2.1-Turbo ...")
                self.start_engine("qwen_turbo")
            else:
                raise

    def build_prompt(self, engine: str, zh_prompt: str, has_ref: bool) -> str:
        en_scene = translate_zh_to_en(zh_prompt)
        if engine == "minimax":
            if has_ref:
                return (
                    "Edit <Picture 1>. Strictly preserve the exact young Chinese woman's facial identity, "
                    "soft youthful oval face, dreamy pale ice-blue eyes, long straight black hair, "
                    "white carved jade tiara crown on top of her head, two symmetrical small white feather hair ornaments near both ears, "
                    "and white pearl drop earrings from <Picture 1>. "
                    "Render a full ultra-detailed 3D Chinese donghua CG animation portrait with lifelike skin texture and cinematic lighting "
                    "(no text, letters or numbers in the image): "
                    + en_scene
                )
            return (
                "Masterpiece ultra-detailed 3D Chinese donghua CG animation render, gorgeous young Chinese immortal fairy woman (Song Yu) "
                "with soft oval face, pale ice-blue eyes, long straight black hair, white carved jade tiara crown, "
                "and two small white feather hair ornaments near her ears (no text, letters or numbers in the image): "
                + en_scene
            )
        elif engine == "zimage_turbo":
            return (
                f"大师级超高清国漫3D建模渲染，虚幻5引擎电影级光影，绝美清冷东方修仙仙子（凡人修仙传宋玉），"
                f"柔和饱满鹅蛋脸，迷离慵懒的浅冰蓝色眼眸，黑色柔顺长直发，头顶精致白玉发冠，双耳旁对称点缀白色小羽毛发饰，白色珍珠耳坠，锁骨系细红绳白玉吊坠。"
                f"{zh_prompt}。({en_scene})"
            )
        else:  # qwen_turbo / qwen_hq
            if has_ref:
                return (
                    f"保持参考图人物的五官脸型、浅冰蓝色眼眸、黑色长直发、头顶白玉发冠及双耳旁白色小羽毛发饰完全不变，"
                    f"将其画面与服饰改为：{zh_prompt}。({en_scene})"
                )
            return f"{zh_prompt}。头戴白玉发冠，双耳旁对称白色小羽毛发饰，浅冰蓝眼眸，绝美国漫3D仙侠建模。({en_scene})"

    def switch_model_handler(self, engine_or_label: str, res_preset: str, ref_image: Image.Image | None, progress=gr.Progress()):
        target_engine = LABEL_TO_ENGINE.get(engine_or_label, engine_or_label)
        try:
            self.start_engine(target_engine, progress=progress)
            progress(1.0, desc="模型切换就绪！")
            return self.format_status_banner(target_engine, res_preset, ref_image is not None)
        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f"模型切换失败：{exc}")

    def generate(
        self,
        engine_or_label: str,
        zh_prompt: str,
        ref_image: Image.Image | None,
        resolution_preset: str,
        seed: int,
        progress=gr.Progress(),
    ):
        try:
            target_engine = LABEL_TO_ENGINE.get(engine_or_label, engine_or_label)
            if target_engine != self.active_engine:
                self.start_engine(target_engine, progress=progress)

            meta = ENGINE_CATALOG[target_engine]
            w_str, h_str = resolution_preset.split("x")
            out_w, out_h = int(w_str.strip()), int(h_str.strip().split()[0])
            is_4k = (out_w, out_h) in FOUR_K_BASE_MAP
            gen_w, gen_h = FOUR_K_BASE_MAP[(out_w, out_h)] if is_4k else (out_w, out_h)
            seed_val = int(seed) if seed is not None else -1

            use_ref = (ref_image is not None) and meta["supports_ref"]
            final_prompt = self.build_prompt(target_engine, zh_prompt, has_ref=use_ref)
            est_min, est_max = self.estimate_seconds(target_engine, resolution_preset, use_ref)

            payload: dict = {
                "prompt": final_prompt,
                "width": gen_w,
                "height": gen_h,
                "seed": seed_val,
                "output_format": "png",
            }

            if use_ref:
                buf = io.BytesIO()
                # 严格保持参考图自身宽高比（如 3:4 竖图在生成 4:3 横屏壁纸时绝不横向拉宽宋玉脸型），长边限制 <=1024
                orig_w, orig_h = ref_image.size
                scale = min(1.0, 1024.0 / float(max(orig_w, orig_h)))
                ref_w = max(256, (int(orig_w * scale) // 32) * 32)
                ref_h = max(256, (int(orig_h * scale) // 32) * 32)
                ref_rgb = ref_image.convert("RGB").resize((ref_w, ref_h), Image.LANCZOS)
                ref_rgb.save(buf, format="PNG")
                payload["ref_images"] = [base64.b64encode(buf.getvalue()).decode("ascii")]
                payload["image_preprocess"] = "target=ref,mode=none"
                payload["ref_image_args"] = "resize_before_vae=false"

            gen_start = time.time()
            progress(0.05, desc=f"已提交 GPU（预计总耗时 {est_min}~{est_max}s）...")
            req = urllib.request.Request(
                f"{self.base_url}/sdcpp/v1/img_gen",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                job_info = json.loads(resp.read().decode("utf-8"))
            job_id = job_info["id"]

            stage_names = {
                "queued": "排队中",
                "waiting": "等待显卡锁",
                "preparing": "准备画布",
                "conditioning": "正在编码中文提示词与参考图特征",
                "vae_encode": "正在提取宋玉 3D 参考图五官特征",
                "sampling": "正在 GPU 上极速采样",
                "vae_decode": "正在解码超清画面纹理",
                "encoding": "正在压缩输出图像",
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
                    updated_banner = self.format_status_banner(target_engine, resolution_preset, ref_image is not None)
                    return out_im, final_prompt, updated_banner
                elif status in ("failed", "cancelled"):
                    err_msg = (job.get("error") or {}).get("message", "未知后端错误")
                    raise RuntimeError(f"引擎生成失败: {err_msg}")

        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f"生图出错：{exc}")


def build_ui(backend: MultiModelBackend) -> gr.Blocks:
    preset_names = list(PRESETS.keys())
    default_ref = str(DEFAULT_REF_PATH) if DEFAULT_REF_PATH.exists() else None
    tab_order = ("qwen_turbo", "minimax", "qwen_hq", "zimage_turbo")
    initial_engine = backend.active_engine
    initial_res = RES_CHOICES[0]

    with gr.Blocks(title="国产四大旗舰模型 · 凡人修仙传宋玉生图台") as demo:
        gr.Markdown("# 凡人修仙传 · 宋玉 国产多模型自由切换生图工作台")
        selected_engine_state = gr.State(value=initial_engine)

        gr.Markdown("### 👇 点击下方【模型选项卡】即可随时切换不同大模型（自动联动刷新预计生图耗时）")
        tab_items = {}
        with gr.Tabs(selected=initial_engine):
            for eng_key in tab_order:
                meta = ENGINE_CATALOG[eng_key]
                lock_tag = "✅ 支持宋玉3D原图锁脸" if meta["supports_ref"] else "⚡ 纯文生图闪电引擎（不读参考图）"
                with gr.Tab(meta["tab_title"], id=eng_key) as t_item:
                    gr.Markdown(
                        f"**{meta['label']}** ｜ {lock_tag} ｜ 权重体积约 `{meta['download_gb']} GB`"
                    )
                    tab_items[eng_key] = t_item

        with gr.Row():
            with gr.Column(scale=5):
                status_banner = gr.Markdown(
                    value=backend.format_status_banner(
                        initial_engine, initial_res, default_ref is not None
                    )
                )
                switch_btn = gr.Button(
                    "🔄 立即预加载/切换至当前选项卡模型（也可直接点最下方「立即生成图片」自动切换）",
                    size="sm",
                )

                preset_dropdown = gr.Dropdown(
                    choices=preset_names,
                    value=preset_names[0],
                    label="✨ 中文造型预设（切换后可直接在下方修改）",
                )
                prompt_box = gr.Textbox(
                    value=PRESETS[preset_names[0]],
                    lines=5,
                    label="📝 中文画面描述（服饰、清凉度、动作、场景直接写中文）",
                )
                ref_img_box = gr.Image(
                    value=default_ref,
                    type="pil",
                    label="🖼️ 宋玉 3D 锁脸参考图（默认已内置！支持锁脸的模型会自动保持此图五官与发饰）",
                    height=260,
                )
                with gr.Row():
                    res_dropdown = gr.Dropdown(
                        choices=RES_CHOICES,
                        value=initial_res,
                        label="📐 画幅方向与分辨率（竖屏4档 + 横屏对称4档，最高支持 4K 超清放大）",
                    )
                    seed_input = gr.Number(value=-1, precision=0, label="🎲 随机种子 (-1 为每次随机)")

                run_btn = gr.Button("🚀 立即生成图片", variant="primary", size="lg")

                with gr.Accordion("查看发送给底层大模型的完整指令", open=False):
                    compiled_prompt_box = gr.Textbox(label="底层实际执行指令", lines=3, interactive=False)

            with gr.Column(scale=5):
                output_img = gr.Image(label="生成结果（进度条同步显示已用秒数与预计耗时）", type="pil")

        def make_on_tab_select(eng_key: str):
            def _on_select(r_preset: str, r_img):
                return eng_key, backend.format_status_banner(eng_key, r_preset, r_img is not None)

            return _on_select

        for eng_key, t_item in tab_items.items():
            t_item.select(
                make_on_tab_select(eng_key),
                inputs=[res_dropdown, ref_img_box],
                outputs=[selected_engine_state, status_banner],
            )

        def refresh_eta(eng_key: str, r_preset: str, r_img):
            return backend.format_status_banner(eng_key, r_preset, r_img is not None)

        # 切换分辨率或增删参考图时，立即联动刷新当前选项卡的预计耗时面板
        res_dropdown.change(refresh_eta, inputs=[selected_engine_state, res_dropdown, ref_img_box], outputs=[status_banner])
        ref_img_box.change(refresh_eta, inputs=[selected_engine_state, res_dropdown, ref_img_box], outputs=[status_banner])

        switch_btn.click(
            backend.switch_model_handler,
            inputs=[selected_engine_state, res_dropdown, ref_img_box],
            outputs=[status_banner],
        )
        preset_dropdown.change(lambda name: PRESETS[name], inputs=[preset_dropdown], outputs=[prompt_box])
        run_btn.click(
            backend.generate,
            inputs=[selected_engine_state, prompt_box, ref_img_box, res_dropdown, seed_input],
            outputs=[output_img, compiled_prompt_box, status_banner],
        )

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["auto", "qwen_turbo", "zimage_turbo", "qwen_hq", "minimax"], default="auto")
    parser.add_argument("--backend-port", type=int, default=1234)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", default=True)
    args = parser.parse_args()

    backend = MultiModelBackend(requested_engine=args.engine, port=args.backend_port)
    backend.initialize_default()
    ui = build_ui(backend)
    ui.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
