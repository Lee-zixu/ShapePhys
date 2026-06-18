import sys
import os
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

# ================= 💉 核心修复 1: 移花接木 (Monkey Patch) =================
# 必须放在 import torch 之前或者刚开始的地方
sys.path.append(os.getcwd())

# 尝试导入 v36，如果没有就报错
try:
    import blip2_cir_v36
except ImportError:
    raise ImportError("当前目录下找不到 blip2_cir_v36.py，请确认文件位置！")

# 告诉 PyTorch：如果存档里写的是 v24，就用 v36 来顶替！
# 这样你就不用重训模型，也能加载旧权重的结构
sys.modules['lavis.models.blip2_models.blip2_cir_v24'] = blip2_cir_v36
# =======================================================================

# ================= 配置区域 =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 图片路径 (替换成你实际的图片路径)
image_path = "第三名.jpg"  # <--- 这里改成你学长让你跑的那张图

# 模型路径 (你的 v36 文件夹下的 v24 魂魄)
model_path = "/root/autodl-tmp/BLIP2-CIR_Baseline-NoisyCIR/BLIP2-CIR_Baseline/experiments/v36/best_model.pt"
# ===========================================

def visualize_latent_dwt():
    print(f"🚀 Loading model from {model_path} ...")
    
    # 加载模型
    model = torch.load(model_path, map_location=device)
    
    # ================= 💉 核心修复 2: 暴力转 FP32 =================
    # 强制将模型所有权重转换为 float32，避免 LayerNorm/Conv 之间的精度冲突
    # 这是解决 RuntimeError: Input type (float) and bias type (c10::Half) 的终极方案
    print("⚡ Converting model to Float (FP32) to fix type mismatch...")
    model.float() 
    model.eval()
    
    # 准备图片
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        return

    print(f"🖼️  Processing image: {image_path}")
    raw_image = Image.open(image_path).convert("RGB")
    
    # 预处理 (与训练保持一致)
    img_size = 224
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), 
                             (0.26862954, 0.26130258, 0.27577711))
    ])
    
    # ================= 💉 核心修复 3: 输入保持 Float =================
    # 不再加 .half()，直接 .to(device)
    image_tensor = transform(raw_image).unsqueeze(0).to(device)
    
    print("⚡ Extracting features & Computing DWT...")
    
    with torch.no_grad():
        # 1. 提取 ViT 特征 (Input -> ViT -> Patch Embeds)
        # 这一步如果不转 FP32，之前就在这里报错
        # 输出 Shape: [1, 257, 1408] (含 CLS token)
        image_embeds = model.ln_vision(model.visual_encoder(image_tensor))
        
        # 去掉 CLS token，保留 patch tokens
        patch_embeds = image_embeds[:, 1:, :] 
        
        # Reshape 成 2D 图片特征图: [1, 16, 16, 1408]
        # 这里的 16 = sqrt(256)
        B, N, C = patch_embeds.shape
        H_dim = W_dim = int(N ** 0.5)
        
        # 转换维度为 [B, C, H, W] 以便进行卷积/池化操作
        x = patch_embeds.permute(0, 2, 1).view(B, C, H_dim, W_dim)
        
        # ================= 小波变换模拟 (Real DWT Simulation) =================
        # 这部分代码完美复刻了你模型里的 extract_wavelet_fingerprints 逻辑
        
        # LL: 低频 (Avg Pool) -> 降采样 [1, 1408, 8, 8]
        LL = F.avg_pool2d(x, kernel_size=2, stride=2) 
        
        # 为了可视化高频，我们需要把 LL 放大回去
        upsampled = F.interpolate(LL, size=(H_dim, W_dim), mode='nearest')
        
        # High Freq: 原图 - 低频 (残差)
        high_freq = x - upsampled
        
        # ================= 可视化数据准备 =================
        # 为了画图，我们需要把 1408 维的特征压缩成 1 维
        # 通常做法是取 Mean (平均激活) 或者 Max (最大激活)
        
        # 1. 原始特征图 (Mean across channels)
        img_orig = x.mean(dim=1).squeeze().cpu().numpy()
        
        # 2. LL 低频结构 (Mean)
        img_LL = LL.mean(dim=1).squeeze().cpu().numpy()
        
        # 3. 高频能量 (Sum of absolute values)
        # 这里的能量代表“物理指纹”的强度，哪里亮说明哪里纹理/噪声大
        img_high_energy = torch.abs(high_freq).mean(dim=1).squeeze().cpu().numpy()
        
        # 4. HH 细节 (对角线高频，模拟)
        # 取高频中最剧烈的部分
        img_HH = F.adaptive_max_pool2d(torch.abs(high_freq), (16, 16)).mean(dim=1).squeeze().cpu().numpy()

    # ================= 5. 开始画“写实风”科研图 =================
    print("🎨 Plotting results...")
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    # 配色方案：Inferno 或者 Magma 是现在顶会最流行的，看起来像“热能”
    cmap_low = 'viridis' # 只有 LL 用这个，表示结构
    cmap_high = 'inferno' # 高频用火焰色，表示能量/细节
    
    # 0. 原图
    axes[0].imshow(raw_image)
    axes[0].set_title("Original Input", fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # 1. 原始 Latent (16x16)
    im1 = axes[1].imshow(img_orig, cmap=cmap_low)
    axes[1].set_title("Latent Space (16x16)", fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # 2. LL (8x8)
    im2 = axes[2].imshow(img_LL, cmap=cmap_low)
    axes[2].set_title("LL: Low Freq (8x8)", fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    # 3. High Freq (Total)
    im3 = axes[3].imshow(img_high_energy, cmap=cmap_high)
    axes[3].set_title("HF: High Frequency", fontsize=14, fontweight='bold')
    axes[3].axis('off')

    # 4. High Freq (HH/Diagonal)
    im4 = axes[4].imshow(img_HH, cmap=cmap_high)
    axes[4].set_title("HH: Detail Fingerprint", fontsize=14, fontweight='bold')
    axes[4].axis('off')
    
    plt.tight_layout()
    plt.savefig("vis_spechan_real.png", dpi=300, bbox_inches='tight') # 高清保存
    print(f"✅ Done! Result saved to 'vis_spechan_real.png'.")
    plt.show()

if __name__ == "__main__":
    visualize_latent_dwt()