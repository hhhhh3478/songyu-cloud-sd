# 海内外六大模型自由切换 · 云端 GPU 图生图 / 多图融合工作台

面向 **Google Colab (T4 16GB / L4 24GB / A100 40GB·80GB / G4 96GB)** 及通用 Linux CUDA 云端实例构建的**纯图生图（Image-to-Image / Multi-Image Reference Editing）**工作台。

底层基于预编译 CUDA 版 [`unslothai/stable-diffusion.cpp`](https://github.com/unslothai/stable-diffusion.cpp) (`sd-server`)，同时集成预编译 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama-server` CPU 零显存运行 **`Qwen3-4B-Instruct-2507`**) 作为**本地提示词润色小模型**。

---

## 核心特性

1. **多原图槽位输入 (`图1` ~ `图4`)**：
   - 支持同时上传 **1 ~ 4 张参考原图**，在下方提示词输入框中可直接通过 `图1`、`图2`、`图3`、`图4` 指定不同原图的人物、服装、道具、构图或场景融合关系。
2. **内置本地轻量大语言模型 (`Qwen3-4B-Instruct-2507`) 按期望字数优化提示词**：
   - 无预设固定模板，可自由拖动/输入期望优化字数（`30 ~ 400 字`），一键流式扩写专业图生图提示词并支持撤回原话；全程走 CPU 内存推理，**零 GPU 显存占用**。
3. **6 款海内外顶尖开源【图生图 / 多图编辑】大模型顶部选项卡热切换**（全部支持 1~4 张多图输入，无纯文生图模型）：

| 引擎 Key | 模型名称 | 出品团队 | 采样步数 | 最大原图数 | 权重规模与显存策略 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `qwen_turbo` *(默认)* | **Qwen-Image-2.1-Turbo** | 🇨🇳 阿里通义 | 8 步 | 4 张 | `~10.0 GB` (`>=14GB` 全驻显存) |
| `flux3_klein` | **FLUX.3 Image Klein** | 🇩🇪 黑森林实验室 | 16 步 | 4 张 | `~6.5 GB` (`>=12GB` 全驻显存，写实摄影光影顶级) |
| `fibo2_edit_turbo` | **Fibo 2.0 Edit Turbo** | 🌍 Bria AI | 4 步 | 4 张 | `~11.2 GB` (`INT8 convrot` + `Qwen3-VL-4B` 视觉双流，与 FLUX.3 共享编码器与 VAE) |
| `qwen_edit_2511` | **Qwen-Image-Edit-2511** | 🇨🇳 阿里通义 | 20 步 | 4 张 | `~17.9 GB` (`zero_cond_t=true` 防漂移；L4/A100 全驻显存，T4 自动切分) |
| `qwen_hq` | **Qwen-Image-2.1 标准精修版** | 🇨🇳 阿里通义 | 20 步 | 4 张 | `~11.2 GB` (与 2.1-Turbo 共享 `Qwen3-VL-8B` 与 VAE) |
| `minimax` | **MiniMax-H3-Image (33.1B)** | 🇨🇳 稀宇科技 | 6 步 | 4 张 | `~34.1 GB` (A100/G4 全 GPU 加速，L4 `te=cpu`，需系统内存 `>=40GB`) |

4. **对称竖屏 (`3:4`) 与横屏 (`4:3`) 四档画幅（最高 4K）**：
   - 竖屏：`864×1152` / `1152×1536` / `1536×2048` / `2880×3840 (4K)`
   - 横屏：`1152×864` / `1536×1152` / `2048×1536` / `3840×2880 (4K)`
   - 4K 档位采用 `1.5K` 原生甜点采样 + GPU 端 `RealESRGAN_x4plus` 超分重绘。

---

## 快速启动

```bash
pip install -r requirements.txt
python3 deploy_img2img_studio.py --engine auto --port 7868 --share
```
