# 多模型云端 GPU 图生图 / 多图融合工作台

面向 **Google Colab (T4 16GB / L4 24GB / A100 40GB·80GB / G4 96GB)** 及通用 Linux CUDA 云端实例构建的**纯图生图（Image-to-Image / Multi-Image Reference Editing）**工作台。

底层基于预编译 CUDA 版 [`unslothai/stable-diffusion.cpp`](https://github.com/unslothai/stable-diffusion.cpp) (`sd-server`)，同时集成预编译 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama-server` b12921 CUDA 版，`-ngl 99` GPU 推理，无 GPU 时回退 CPU 版) 作为**本地提示词优化模型**；显存不足时自动暂停、下次优化时懒加载重启。

---

## 核心特性

1. **多原图槽位输入 (`图1` ~ `图4`)**：
   - 支持同时上传 **1 ~ 4 张参考原图**，在下方提示词输入框中可直接通过 `图1`、`图2`、`图3`、`图4` 指定不同原图的人物、服装、道具、构图或场景融合关系。
2. **5 款本地 GGUF 提示词模型（Q4_K_M）按目标字数优化提示词**：
   - Qwen3-4B-Instruct-2507 / **Qwen3-8B（默认）** / GLM-4-9B-0414 / Qwen3-14B / Gemma-3-12B-it；关闭 Qwen3 思考模式。
   - 字数自动校验：少于目标 85% 自动扩写、超过 120% 自动精简（最多 2 轮），显示「目标 N 字 / 实际 M 字」。
   - 优化结果放在单独的可编辑框，非空时生成使用它，否则使用原始提示词。
   - 智能显存驻留：按「生图模型 + 分辨率开销 + 提示词模型」估算显存，T4/L4 或 MiniMax-H3 时自动暂停提示词模型；A100/G4 小模型时保持常驻。
3. **6 款开源【图生图 / 多图编辑】模型下拉切换**（全部支持 1~4 张多图输入，无纯文生图模型）：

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

5. **深色新界面**：顶部 GPU/显存/提示词模型状态栏；结果大图、原图对比滑块、PNG 下载、设为原图继续编辑、历史记录；手机端自动单栏。

---

## 快速启动

```bash
pip install -r requirements.txt
python3 deploy_img2img_studio.py --engine auto --port 7868 --share
```
