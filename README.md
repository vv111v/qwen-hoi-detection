# Qwen2.5-VL Human-Object Interaction Detection

基于 Qwen2.5-VL 的人-物交互关系检测实验项目，在 Locality-Aware Zero-Shot HOI Detection 代码基础上，探索将多模态大模型用于视觉关系推理、可控多标签预测和高效推理。

原始项目：Locality-Aware Zero-Shot Human-Object Interaction Detection（CVPR 2025）。本仓库保留原始许可证与致谢信息，并在此基础上整理个人实验代码与 Qwen2.5-VL 相关改造。

## 项目亮点

- **Qwen2.5-VL LoRA 微调**：使用 LoRA 与 Gradient Checkpointing，在 4 张 RTX 3090 上完成低成本适配。
- **确定性多标签输出**：将开放式文本生成改造为特征匹配任务，降低格式失控和幻觉问题。
- **可学习 Token 特征匹配**：在候选类别后拼接可学习 Token，单次前向后提取隐层特征，并与视觉特征计算相似度。
- **推理效率优化**：避免逐标签自回归生成，平均单图推理时延由 569ms 降至 91ms。
- **效果提升**：全局 mAP 从 34.97 提升至 41.50，格式错误率降至 0。

## 项目结构

```text
qwen-hoi-detection/
├── main.py              # 原始训练/评测入口
├── main_qwen.py         # Qwen2.5-VL 改造入口
├── engine.py            # 训练与评测逻辑
├── models/              # 模型结构
├── CLIP/                # CLIP 相关模块
├── detr/                # DETR 相关模块
├── hicodet/             # HICO-DET 数据处理代码
├── pocket/              # 依赖子模块
├── scripts/             # 训练与评测脚本
├── utils/               # 工具函数
├── requirements.txt
└── README.md
```

## 环境安装

```bash
conda create -n lain-qwen python=3.8.18
conda activate lain-qwen
conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install -r requirements.txt
cd pocket && pip install -e . && cd ..
```

## 数据与权重准备

本仓库不包含 HICO-DET 数据集、预训练权重、训练 checkpoint 或 wandb 日志。请按原始项目说明自行下载，并放置为如下结构：

```text
qwen-hoi-detection/
├── hicodet/
│   └── hico_20160224_det/
└── checkpoints/
    ├── pretrained_clip/
    └── pretrained_detr/
```

## 训练与评测

原始 zero-shot HOI 设置脚本位于 `scripts/`：

```bash
bash scripts/training/NF-UC.sh
bash scripts/eval/NF-UC.sh
```

Qwen2.5-VL 改造实验入口：

```bash
python main_qwen.py
```

具体参数请结合 `scripts/` 中的训练配置调整。

## 与原始工作的关系

本项目基于 Locality-Aware Zero-Shot Human-Object Interaction Detection、ADA-CM 和 UPT 等开源工作进行实验扩展。若使用本仓库，请同时遵守原始项目许可证与相关数据集许可要求。

## License

本仓库沿用原始项目许可证，详见 `LICENSE`。
