# 《凡人修仙传 · 宋玉》国产四大旗舰多模型云端 GPU 生图工作台 (`songyu-cloud-sd`)

面向 **Google Colab (T4 16GB / L4 24GB / A100 40GB·80GB / G4 96GB)** 及通用 Linux CUDA 云端实例定制的国产开源生图大模型一体化 WebUI 部署方案。

底层基于预编译 CUDA 版 [`unslothai/stable-diffusion.cpp`](https://github.com/unslothai/stable-diffusion.cpp) (`sd-server` HTTP 守护进程 + GGUF 量化推理)，前端采用 **Gradio** 构建全中文提示词输入、顶部横向 **【四大模型热切换选项卡】**、内置宋玉 3D 原图五官锁脸及动态显卡耗时估算面板。

---

## 核心文件结构

- `deploy_minimax_h3.py`：主程序（硬件探测、`sd-server` 生命周期与热切换管理、HuggingFace GGUF 权重按需拉取、中英仙侠术语翻译、动态耗时预估、Gradio 选项卡 UI）。
- `宋玉_多模型自由切换生图台.ipynb`：开箱即用的 Google Colab 笔记本（内嵌 `songyu_ref.jpg` 与完整启动流程）。
- `songyu_ref.jpg`：预置 `768×1024`（3:4）宋玉国漫 3D 建模参考图，用于多模态生图引擎锁死人物五官与白玉冠/白羽发饰。
- `requirements.txt`：Python 依赖（仅需 `huggingface_hub`、`gradio`、`pillow`）。
- `archive_v1/`：早期迭代版本归档（仅供历史参考，无需审阅）。

---

## 支持热切换的 4 款国产开源模型

| 引擎 Key | 模型名称 | 权重组合 (GGUF / Safetensors) | 采样步数 | 角色锁脸 (`ref_images`) | 显存/内存策略 (`MultiModelBackend.start_engine`) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `qwen_turbo` *(默认)* | **阿里通义 Qwen-Image-2.1-Turbo** | `qwen-image-2.1-turbo-Q4_K_M.gguf` + `Qwen3-VL-8B` (`UD-Q3_K_XL` + `mmproj-F16`) + BF16 VAE (~10.0 GB) | 8 步 | 支持 | `>=14GB` 全驻显存 (`--diffusion-fa`)；`<14GB` 启用 `--offload-to-cpu` |
| `minimax` | **MiniMax-H3-Image (33.1B)** | `minimax_h3_image_pruned-UD-Q4_K_XL.gguf` (13.6GB) + `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` (18.2GB) + 24层 ViT VAE (2.34GB) | 6 步 | 支持 | `>=38GB` (A100/G4/H100) 启用 `--max-vram (VRAM-4GB)` 全 GPU 加速；`20~38GB` (L4) 启用 `--backend te=cpu`；`<20GB` 启用 `--offload-to-cpu`（需系统 RAM `>=40GB`） |
| `qwen_hq` | **阿里通义 Qwen-Image-2.1 标准版** | `qwen-image-2.1-Q5_K_M.gguf` + `Qwen3-VL-8B` + BF16 VAE (~11.2 GB) | 20 步 | 支持 | `>=16GB` 全驻显存；`<16GB` 启用 `--max-vram 13.5` |
| `zimage_turbo` | **阿里通义 Z-Image-Turbo (6B)** | `z_image_turbo-Q4_K_M.gguf` + `Qwen3-4B-Instruct` (`Q4_K_M`) + `ae.safetensors` (~7.6 GB) | 9 步 | 纯文生图 | `>=10GB` 全驻显存 (`--diffusion-fa`) |

---

## 已实现的关键工程细节与可进一步优化点（供 Code Review 参考）

1. **对称竖屏 (`3:4`) / 横屏 (`4:3`) 四档分辨率与 GPU 4K 超分 (`MultiModelBackend.generate`)**：
   - 提供竖屏（`864×1152` / `1152×1536` / `1536×2048` / `2880×3840`）与横屏（`1152×864` / `1536×1152` / `2048×1536` / `3840×2880`）完全对称的四档画幅；
   - 选择 `4K` 档位时先以 `1.5K` 原生甜点分辨率采样（避免 DiT 超长序列 RoPE 肢体畸变与显存溢出），再通过 `sd-server` 内置的 `POST /sdcpp/v1/upscale` 调用 GPU 端 `RealESRGAN_x4plus` 分块超分重绘至精确 4K。
2. **参考图比例保持与防 2K 编码爆炸**：
   - 按参考图自身宽高比（长边限制 `<= 1024`）编码并传入 `image_preprocess="target=ref,mode=none"` 与 `ref_image_args="resize_before_vae=false"`，确保生成 `4:3` 横屏壁纸时不拉宽 `3:4` 竖版参考图人脸，同时避免 2K/4K 输出时视觉 Token 暴增。
3. **A100 40GB 显存预算控制与 H3 FlashAttention**：
   - `MiniMax-H3` 启用 `--diffusion-fa` 加速 DiT 与 24 层 ViT VAE 解码；在 `A100-40GB` 上通过 `--max-vram 36` 利用 `sd-server` 计算图切分全上 GPU，避免 `--offload-to-cpu` 将 32B 编码器踢回 CPU。
4. **潜在可继续打磨方向**：
   - 并发锁与多请求队列互斥（模型切换 `start_engine` 与 `generate` 之间的线程锁 `threading.Lock`）；
   - HuggingFace 下载加速（启用 `hf_transfer` 或并行 `snapshot_download` 缩短 `MiniMax-H3` 首次 34GB 拉取时间）；
   - 参考图 Base64 编码缓存（同一张 `songyu_ref.jpg` 重复生图时复用 PNG Base64 编码结果）；
   - `sd-server` 日志句柄生命周期管理与异常健康检查自动拉起。

---

## 快速启动

```bash
pip install -r requirements.txt
python3 deploy_minimax_h3.py --engine auto --port 7868 --share
```
