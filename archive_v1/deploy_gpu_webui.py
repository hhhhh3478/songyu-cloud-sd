#!/usr/bin/env python3
"""
云端生图模型自适应 GPU 部署脚本（针对《凡人修仙传·宋玉》定制 · 全中文提示词稳定版）
支持直接输入和修改中文提示词（底层结合古风仙侠词典 + 单次极速翻译接口转为 SDXL 高精度英文指令），
并在启动网页前自动预热显卡模型，杜绝首图超时与翻译报错。
"""

import argparse
import json
import os
import re
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

import gradio as gr
import torch
from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler

MODEL_CACHE_DIR = Path("./models")
LORA_DIR = MODEL_CACHE_DIR / "loras"

DEFAULT_BASE_MODEL = "SG161222/RealVisXL_V4.0"
FALLBACK_BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"

# 古风仙侠 & 宋玉角色专属术语映射表（优先替换为精准英文生图词）
XIANXIA_GLOSSARY = [
    ("凡人修仙传", "Chinese xianxia 3D donghua CG style"),
    ("国漫3D建模", "Chinese 3D donghua CG animation render"),
    ("国漫3D", "Chinese 3D donghua CG render"),
    ("虚幻5引擎", "Unreal Engine 5"),
    ("宋玉（落云宗白凤仙子）", "gorgeous young Chinese immortal fairy woman, soft youthful oval face"),
    ("白凤仙子", "graceful Chinese immortal fairy"),
    ("宋玉", "gorgeous young Chinese immortal fairy woman, soft youthful oval face"),
    ("白玉发冠", "white carved jade tiara crown on top of head"),
    ("白色小羽毛发饰", "symmetrical small white feather hair ornaments near both ears"),
    ("白羽发饰", "symmetrical small white feather hair ornaments near both ears"),
    ("抹胸", "sleeveless off-shoulder strapless silk moxiong bandeau top"),
    ("肚兜", "traditional Chinese silk halter dudou top with bare shoulders"),
    ("留仙裙", "flowing translucent layered fairy skirt"),
    ("披帛", "sheer gossamer silk ribbon shawl draped loosely over bare arms"),
    ("高开叉", "high side-slit"),
    ("水榭", "waterside carved wooden pavilion"),
]

PRESETS = {
    "宋玉 · 夏日清凉露肩薄纱裙（推荐）": {
        "prompt": (
            "大师级杰作，超高清8K画质，凡人修仙传，国漫3D建模，虚幻5引擎电影级光影，"
            "单人女子特写，宋玉（落云宗白凤仙子），清冷柔美的鹅蛋脸，迷离慵懒的浅冰蓝色眼眸，"
            "柔顺黑色长直发，头戴精致白玉发冠，双耳旁点缀白色小羽毛发饰，白色珍珠耳坠，"
            "细红绳白玉吊坠项链，穿着清凉的古风仙侠夏装，冰青色露肩真丝抹胸上衣，"
            "露出白皙双肩与精致锁骨，手臂轻挽半透明青白色薄纱披帛，深靛青色丝绸束腰勾勒纤细腰身，"
            "飘逸半透明浅青色高开叉薄纱长裙，赤足优雅坐在云雾缭绕的竹林荷花水榭栏杆上，夏日暖阳洒下柔和光斑"
        ),
        "negative_prompt": (
            "2D平面动漫，卡通简笔画，低分辨率，解剖结构错误，手部畸形，多余手指，缺失手指，"
            "画面裁剪，低画质，模糊，噪点，水印，文字，签名，现代服装，丑陋变形"
        ),
    },
    "宋玉 · 仙峰灵泉水雾清凉纱衣": {
        "prompt": (
            "大师级杰作，超高清8K画质，国漫3D建模，虚幻5引擎电影级柔和光影，"
            "单人女子，宋玉，清冷柔美的鹅蛋脸，迷离微醺的浅冰蓝色眼眸，微湿的黑色长直发披散肩头，"
            "头戴白玉发冠，双耳旁白色小羽毛发饰，珍珠耳坠，细红绳白玉吊坠贴于锁骨间，"
            "穿着极为清凉轻薄的浅青色半透明真丝吊带纱衣与短款薄纱裙，白皙细腻的肌肤与修长双腿若隐若现，"
            "斜倚在仙峰露天灵泉池畔的白玉石上，水面漂浮粉色花瓣，氤氲白色水雾，仙气缭绕，唯美写真"
        ),
        "negative_prompt": (
            "2D平面动漫，低分辨率，手部畸形，多余手指，身材比例失调，低画质，模糊，水印，文字，现代服装"
        ),
    },
    "宋玉 · 落云宗白凤仙子经典吹茶装": {
        "prompt": (
            "大师级杰作，超高清8K画质，凡人修仙传，国漫3D建模，虚幻5引擎光影，"
            "单人女子，宋玉，清冷优雅鹅蛋脸，浅冰蓝色眼眸，黑色长直发，白玉发冠，双耳旁白色小羽毛发饰，珍珠耳坠，"
            "身穿浅青色与素白色交叠的古风仙侠广袖长裙，佩戴温润玉佩，"
            "坐在古色古香的仙门阁楼窗边，双手轻捧青瓷茶盏轻轻吹茶，热气袅袅，窗外云海仙山"
        ),
        "negative_prompt": (
            "2D平面，低分辨率，手部畸形，茶杯变形，多余手指，低画质，模糊，水印，文字，现代元素"
        ),
    },
}

_TRANSLATION_CACHE: dict[str, str] = {}


def contains_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def google_gtx_translate(text: str) -> str:
    """使用免第三方依赖的 Google GTX 接口单次极速中译英（0.1秒级响应，永不抛语言代码异常）。"""
    q = urllib.parse.quote(text)
    url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl=en&dt=t&q={q}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return "".join(seg[0] for seg in data[0] if seg and seg[0])


def translate_prompt_to_english(text: str) -> str:
    """将用户输入的中文（或中英混排）提示词精准转换为 SDXL 英文指令。"""
    text = (text or "").strip()
    if not text:
        return ""
    if not contains_chinese(text):
        return text
    if text in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[text]

    working = text.replace("，", ", ").replace("；", ", ").replace("、", ", ")
    for zh_term, en_term in XIANXIA_GLOSSARY:
        if zh_term in working:
            working = working.replace(zh_term, f" {en_term} ")

    if contains_chinese(working):
        try:
            final_en = google_gtx_translate(working)
        except Exception as exc:
            print(f"[翻译降级警告] 在线翻译不可用 ({exc})，使用原词条继续生图")
            final_en = working
    else:
        final_en = working

    final_en = re.sub(r"\s*,\s*", ", ", final_en)
    final_en = re.sub(r"(,\s*){2,}", ", ", final_en).strip(" ,")
    _TRANSLATION_CACHE[text] = final_en
    return final_en


def detect_gpu_profile() -> dict:
    """检测当前环境的 GPU 型号与显存容量，自动生成最优部署档位。"""
    if not torch.cuda.is_available():
        return {
            "has_gpu": False,
            "device": "cpu",
            "gpu_name": "未检测到 NVIDIA GPU (当前为纯 CPU 虚拟机)",
            "vram_gb": 0.0,
            "tier": "CPU-Fallback",
            "dtype": torch.float32,
            "enable_cpu_offload": False,
            "enable_vae_slicing": True,
            "default_res": (768, 1024),
            "default_steps": 20,
        }

    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024**3), 1)
    gpu_name = props.name

    if vram_gb >= 20.0:
        tier = "High-VRAM (L4 / A100 满血常驻模式)"
        enable_cpu_offload = False
        enable_vae_slicing = True
        default_res = (1024, 1344)
        default_steps = 28
    elif vram_gb >= 14.0:
        tier = "Mid-VRAM (T4 16GB FP16 优化模式)"
        enable_cpu_offload = False
        enable_vae_slicing = True
        default_res = (896, 1152)
        default_steps = 26
    else:
        tier = "Low-VRAM (显存卸载省流模式)"
        enable_cpu_offload = True
        enable_vae_slicing = True
        default_res = (768, 1024)
        default_steps = 24

    return {
        "has_gpu": True,
        "device": "cuda",
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "tier": tier,
        "dtype": torch.float16,
        "enable_cpu_offload": enable_cpu_offload,
        "enable_vae_slicing": enable_vae_slicing,
        "default_res": default_res,
        "default_steps": default_steps,
    }


def download_optional_lora(lora_url: str, filename: str = "SongYu_IL_V3.safetensors") -> Path:
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    target = LORA_DIR / filename
    if not target.exists() and lora_url:
        print(f"[LoRA] 正在下载宋玉角色 LoRA 权重至 {target} ...")
        req = urllib.request.Request(lora_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(target, "wb") as out:
            out.write(resp.read())
        print("[LoRA] 下载完成！")
    return target


class CloudImageGenerator:
    def __init__(self, model_id: str, lora_path: str = ""):
        self.profile = detect_gpu_profile()
        self.model_id = model_id
        self.lora_path = lora_path
        self.pipe = None

    def _try_load_model(self, repo_id: str):
        if self.profile["dtype"] == torch.float16:
            try:
                return AutoPipelineForText2Image.from_pretrained(
                    repo_id,
                    torch_dtype=torch.float16,
                    variant="fp16",
                    use_safetensors=True,
                )
            except Exception:
                pass
        return AutoPipelineForText2Image.from_pretrained(
            repo_id,
            torch_dtype=self.profile["dtype"],
            use_safetensors=True,
        )

    def load_pipeline(self):
        if self.pipe is not None:
            return self.pipe

        print(f"[系统检测] GPU: {self.profile['gpu_name']} ({self.profile['vram_gb']} GB) -> 档位: {self.profile['tier']}")
        if not self.profile["has_gpu"]:
            raise RuntimeError(
                "当前环境未挂载 GPU！请在拥有 GPU 配额的环境（如 Google Colab L4/A100/T4）中执行。"
            )

        print(f"[模型加载] 正在下载并加载生图底座 {self.model_id} 至显卡显存，请稍候...")
        try:
            pipe = self._try_load_model(self.model_id)
        except Exception as exc:
            print(f"[回退] 加载 {self.model_id} 失败 ({exc})，切换至官方 SDXL 底座 {FALLBACK_BASE_MODEL}...")
            pipe = self._try_load_model(FALLBACK_BASE_MODEL)

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True
        )

        if self.lora_path and os.path.exists(self.lora_path):
            print(f"[LoRA] 正在挂载角色 LoRA: {self.lora_path}")
            pipe.load_lora_weights(self.lora_path)

        if self.profile["enable_vae_slicing"]:
            pipe.enable_vae_slicing()
            pipe.enable_vae_tiling()

        if self.profile["enable_cpu_offload"]:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.profile["device"])

        print("[模型就绪] 模型已成功常驻显卡显存，随时可极速出图！")
        self.pipe = pipe
        return self.pipe

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        lora_scale: float,
        seed: int,
    ):
        try:
            pipe = self.load_pipeline()
            en_prompt = translate_prompt_to_english(prompt)
            en_neg = translate_prompt_to_english(negative_prompt)
            print(f"[中文转换] {en_prompt[:160]}...")

            seed_val = int(seed) if seed is not None else -1
            generator = torch.Generator(device="cuda")
            if seed_val >= 0:
                generator.manual_seed(seed_val)
            else:
                generator.seed()
            kwargs = {
                "prompt": en_prompt,
                "negative_prompt": en_neg,
                "width": int(width),
                "height": int(height),
                "num_inference_steps": int(steps),
                "guidance_scale": float(cfg_scale),
                "generator": generator,
            }
            if self.lora_path and os.path.exists(self.lora_path):
                kwargs["cross_attention_kwargs"] = {"scale": float(lora_scale)}

            with torch.inference_mode():
                result = pipe(**kwargs)
            return result.images[0], en_prompt
        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f"生图出错：{exc}")


def build_ui(gen: CloudImageGenerator) -> gr.Blocks:
    prof = gen.profile
    default_w, default_h = prof["default_res"]
    preset_names = list(PRESETS.keys())
    first_preset = PRESETS[preset_names[0]]

    with gr.Blocks(title="凡人修仙传·宋玉 云端 GPU 中文生图工作台") as demo:
        gr.Markdown(
            f"""
            # 凡人修仙传 · 宋玉 云端自适应 GPU 生图工作台（中文稳定版）
            - **当前算力设备**: `{prof['gpu_name']}` | **显存**: `{prof['vram_gb']} GB` | **自动优化策略**: `{prof['tier']}`
            - **使用说明**: 直接用**中文**修改下方提示词即可（点击按钮约 6~10 秒即可出图）。
            """
        )

        with gr.Row():
            with gr.Column(scale=5):
                preset_dropdown = gr.Dropdown(
                    choices=preset_names,
                    value=preset_names[0],
                    label="角色造型中文预设（切换后可自由增删修改）",
                )
                prompt_box = gr.Textbox(
                    value=first_preset["prompt"],
                    lines=7,
                    label="正向提示词（直接写中文，用逗号分隔）",
                )
                neg_box = gr.Textbox(
                    value=first_preset["negative_prompt"],
                    lines=3,
                    label="反向提示词（不想出现的元素，支持中文）",
                )
                with gr.Row():
                    width_slider = gr.Slider(512, 1536, value=default_w, step=64, label="宽度 (Width)")
                    height_slider = gr.Slider(512, 1536, value=default_h, step=64, label="高度 (Height)")
                with gr.Row():
                    steps_slider = gr.Slider(15, 50, value=prof["default_steps"], step=1, label="采样步数 (Steps)")
                    cfg_slider = gr.Slider(3.0, 12.0, value=6.5, step=0.5, label="引导系数 (CFG)")
                with gr.Row():
                    lora_slider = gr.Slider(0.0, 1.2, value=0.85, step=0.05, label="宋玉 LoRA 权重")
                    seed_input = gr.Number(value=-1, precision=0, label="随机种子 (-1 为每次随机)")
                run_btn = gr.Button("立即生成图片", variant="primary")

                with gr.Accordion("查看底层自动转换后的英文指令（仅供调试参考）", open=False):
                    translated_preview = gr.Textbox(
                        label="实际送入 SDXL 模型的英文 Prompt",
                        lines=4,
                        interactive=False,
                    )

            with gr.Column(scale=5):
                output_img = gr.Image(label="生成结果", type="pil")

        def apply_preset(name: str):
            item = PRESETS[name]
            return item["prompt"], item["negative_prompt"]

        preset_dropdown.change(apply_preset, inputs=[preset_dropdown], outputs=[prompt_box, neg_box])
        run_btn.click(
            gen.generate,
            inputs=[
                prompt_box,
                neg_box,
                width_slider,
                height_slider,
                steps_slider,
                cfg_slider,
                lora_slider,
                seed_input,
            ],
            outputs=[output_img, translated_preview],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="启动自适应 GPU 云端中文生图服务")
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL, help="HuggingFace SDXL 模型 ID")
    parser.add_argument("--lora-path", default="", help="本地宋玉 LoRA (.safetensors) 文件路径")
    parser.add_argument("--lora-url", default="", help="可选：自动下载宋玉 LoRA 的直链地址")
    parser.add_argument("--port", type=int, default=7860, help="服务监听端口")
    parser.add_argument("--share", action="store_true", default=True, help="生成 Gradio 公网云端访问链接")
    parser.add_argument("--check-only", action="store_true", help="仅检测当前机器 GPU 档位并退出")
    args = parser.parse_args()

    profile = detect_gpu_profile()
    if args.check_only:
        print("=== 当前云端环境算力检测报告 ===")
        for k, v in profile.items():
            print(f"  {k}: {v}")
        return

    lora_path = args.lora_path
    if args.lora_url and not lora_path:
        lora_path = str(download_optional_lora(args.lora_url))

    generator = CloudImageGenerator(model_id=args.model, lora_path=lora_path)
    # 启动网页前先将模型预加载至 GPU，避免首次点击网页时因下载 6.5GB 模型导致公网隧道超时报错
    if profile["has_gpu"]:
        generator.load_pipeline()

    ui = build_ui(generator)
    ui.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
