# 工作报告 2025.8.3 - 王昊金

**作者：** 王昊金  
**日期：** 2025 年 8 月  

## 工作内容
实现由法向量生成深度图的任务中，由于传统数学方法精度低，易产生畸变，因此采用 AFM 数据训练 AI 模型进行重建，最终实现稳定重构。

## 日志
通过多次实验迭代，优化损失函数和训练策略。关键进展如下：

- **版本 11**：使用 L1 Loss、Consistency Loss、MSE Loss、TV Loss，发现 TV Loss 后期负面影响较大，调整为后期仅保留 L1 Loss 和 Consistency Loss。
- **版本 12**：仅用 Consistency Loss，效果较好，但深度关系和异常点处理欠佳。
- **版本 13-14**：单独使用 L1 Loss 或 MSE Loss，效果不佳，Loss 震荡且泛化性差，归因于深度图无法归一化。
- **版本 15-18**：尝试加入少量 L1 Loss、SSIM、Scale-Invariant Depth Loss 和 TV Loss，效果均不理想，平滑或负优化问题明显。
- **版本 19**：在大数据集上训练，形状正确但梯度略差，考虑放大深度值。
- **版本 20**：先用 Consistency Loss 训练至稳定，后加入少量 L1 Loss 强化空间约束，效果最佳，实现稳定重构。

## 代码
模型基于 ResUNet，加入 CBAM 注意机制。训练代码如下：

```python
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F
from torchvision.transforms.functional import rotate, affine, resize, crop
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
version = 20
current_epoch = 0

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super(CBAM, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).squeeze(-1).squeeze(-1))
        max_out = self.fc(self.max_pool(x).squeeze(-1).squeeze(-1))
        channel_att = self.sigmoid(avg_out + max_out).unsqueeze(-1).unsqueeze(-1)
        x = x * channel_att

        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial = torch.max(x, dim=1, keepdim=True)[0]
        spatial_att = self.sigmoid(self.conv(torch.cat([avg_spatial, max_spatial], dim=1)))
        x = x * spatial_att
        return x

class ResUNet(nn.Module):
    def __init__(self, init_weights=True):
        super(ResUNet, self).__init__()

        self.conv1 = self._res_block(3, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = self._res_block(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = self._res_block(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.conv4 = self._res_block(128, 256)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = self._res_block(256, 512)  

        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up1 = self._res_block(512 + 256, 256)
        self.att1 = CBAM(256) 

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up2 = self._res_block(256 + 128, 128)
        self.att2 = CBAM(128)

        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up3 = self._res_block(128 + 64, 64)
        self.att3 = CBAM(64)

        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up4 = self._res_block(64 + 32, 32)
        self.att4 = CBAM(32)

        self.output = nn.Conv2d(32, 1, kernel_size=1)

        if init_weights:
            self._initialize_weights()

    def _res_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        c1 = self.conv1(x)
        p1 = self.pool1(c1)

        c2 = self.conv2(p1)
        p2 = self.pool2(c2)

        c3 = self.conv3(p2)
        p3 = self.pool3(c3)

        c4 = self.conv4(p3)
        p4 = self.pool4(c4)

        bottleneck = self.bottleneck(p4)

        u1 = self.up1(bottleneck)
        u1 = torch.cat([u1, c4], dim=1)
        c5 = self.conv_up1(u1)
        c5 = self.att1(c5) 

        u2 = self.up2(c5)
        u2 = torch.cat([u2, c3], dim=1)
        c6 = self.conv_up2(u2)
        c6 = self.att2(c6)

        u3 = self.up3(c6)
        u3 = torch.cat([u3, c2], dim=1)
        c7 = self.conv_up3(u3)
        c7 = self.att3(c7)

        u4 = self.up4(c7)
        u4 = torch.cat([u4, c1], dim=1)
        c8 = self.conv_up4(u4)
        c8 = self.att4(c8)

        output = self.output(c8)
        return output

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

def si_loss(pred, gt, eps=1e-6, lambda_val=1.0):
    # pred/gt: (B,1,H,W) -> flatten to (B*H*W)
    log_pred = torch.log(torch.abs(pred) + eps).view(pred.size(0), -1) 
    log_gt = torch.log(torch.abs(gt) + eps).view(gt.size(0), -1)
    diff = log_pred - log_gt
    term1 = torch.mean(diff ** 2, dim=1)  # per batch mean
    term2 = lambda_val * (torch.mean(diff, dim=1) ** 2)
    loss = torch.mean(term1 - term2)  # average over batch
    return loss

def compute_normal_map_from_depth(depth_tensor):
    sobel_kernel_x = torch.tensor(
        [[[[ -1, 0, 1],
           [ -2, 0, 2],
           [ -1, 0, 1]]]], dtype=torch.float32).to(depth_tensor.device) 
    sobel_kernel_y = torch.tensor(
        [[[[ -1, -2, -1],
           [  0,  0,  0],
           [  1,  2,  1]]]], dtype=torch.float32).to(depth_tensor.device)  

    depth_4d = depth_tensor.unsqueeze(0).unsqueeze(0)
    depth_4d = F.pad(depth_4d, (1, 1, 1, 1), mode='replicate')
    gx = F.conv2d(depth_4d, sobel_kernel_x)
    gy = F.conv2d(depth_4d, sobel_kernel_y)

    gx = gx.squeeze(0).squeeze(0)
    gy = gy.squeeze(0).squeeze(0)

    ones = torch.ones_like(gx)
    normal_map = torch.stack([-gx, -gy, ones], dim=0)
    normal_map = F.normalize(normal_map, p=2, dim=0)
    return normal_map

def gradient_sobel(y):
    sobel_kernel_x = torch.tensor(
        [[[[ -1, 0, 1],
           [ -2, 0, 2],
           [ -1, 0, 1]]]], dtype=torch.float32).to(y.device)
    sobel_kernel_y = torch.tensor(
        [[[[ -1, -2, -1],
           [  0,  0,  0],
           [  1,  2,  1]]]], dtype=torch.float32).to(y.device)

    y_4d = y.unsqueeze(1)  # (B, 1, H, W)
    y_4d = F.pad(y_4d, (1, 1, 1, 1), mode='replicate')
    gx = F.conv2d(y_4d, sobel_kernel_x)
    gy = F.conv2d(y_4d, sobel_kernel_y)

    gx = gx.squeeze(1)
    gy = gy.squeeze(1)
    return gx, gy

class DepthToNormalDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.file_list = sorted([f for f in os.listdir(data_dir) if f.endswith('.npy')])
        self.rotation_angles = [0, 90, 180, 270]
        self.affine_transform = transforms.RandomAffine(degrees=0, scale=(0.9, 1.1), shear=(-5, 5))  

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = os.path.join(self.data_dir, self.file_list[idx])
        depth_np = np.load(file_path).astype(np.float32)
        ##########################################################################################
        ##########################################################################################
        ##########################################################################################
        ##########################################################################################
        ##########################################################################################
        ##########################################################################################
        ##########################################################################################

        depth_tensor = torch.from_numpy(depth_np)
        if torch.rand(1) < 0.5:
            depth_tensor = torch.flip(depth_tensor, [0])  
        if torch.rand(1) < 0.5:
            depth_tensor = torch.flip(depth_tensor, [1]) 
        angle = self.rotation_angles[torch.randint(0, len(self.rotation_angles), (1,)).item()]
        depth_tensor = rotate(depth_tensor.unsqueeze(0), angle, fill=0, interpolation=transforms.InterpolationMode.BILINEAR).squeeze(0)

        depth_tensor = self.affine_transform(depth_tensor.unsqueeze(0)).squeeze(0)

        # if torch.rand(1) < 0.2:
        #     h, w = depth_tensor.shape
        #     crop_size = int(min(h, w) * 0.9)
        #     i = torch.randint(0, h - crop_size + 1, (1,)).item()
        #     j = torch.randint(0, w - crop_size + 1, (1,)).item()
        #     depth_tensor = crop(depth_tensor, i, j, crop_size, crop_size)
        #     depth_tensor = resize(depth_tensor.unsqueeze(0), (h, w), interpolation=transforms.InterpolationMode.BILINEAR).squeeze(0)

        h, w = depth_tensor.shape
        center_value = depth_tensor[h//2, w//2]
        depth_tensor = depth_tensor - center_value

        normal_map = compute_normal_map_from_depth(depth_tensor)

        depth_tensor = depth_tensor.unsqueeze(0)
        return normal_map, depth_tensor

def tv_loss(y):
    return torch.mean(torch.abs(y[:, :, :-1] - y[:, :, 1:])) + torch.mean(torch.abs(y[:, :-1, :] - y[:, 1:, :]))

def train_model(data_dir, batch_size=3, epochs=200, lr=1e-4, train_split=0.8, patience=400):
    global current_epoch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    dataset = DepthToNormalDataset(data_dir)
    train_size = int(len(dataset) * train_split)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = ResUNet().to(device)

    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5) 

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    early_stop_counter = 0

    log_file = f'epoch_log-{version}.txt'
    if os.path.exists(log_file):
        os.remove(log_file) 

    for epoch in tqdm(range(epochs)):
        current_epoch = epoch
        model.train()
        train_loss = 0.0
        train_l1 = 0.0
        train_cons = 0.0
        train_mse = 0.0
        train_tv = 0.0
        for normals, depths in train_loader:
            normals, depths = normals.to(device), depths.to(device)
            optimizer.zero_grad()
            outputs = model(normals)
            pred_normals = []
            for i in range(outputs.size(0)):
                pred_normal = compute_normal_map_from_depth(outputs[i].squeeze(0))
                pred_normals.append(pred_normal.unsqueeze(0))
            pred_normal = torch.cat(pred_normals, dim=0)  # (B,3,H,W)
            consistency_loss = F.l1_loss(pred_normal, normals, reduction='mean')
            l1_loss = criterion(outputs, depths)
            mse_loss = nn.MSELoss()(outputs, depths)
            tv = tv_loss(outputs.squeeze(1))
            # si = si_loss(outputs, depths)
            # if epoch < 60:
            #     loss = 0.6 * l1_loss + 0.35 * consistency_loss + 0.05 * mse_loss
            # else:
            #     loss = 0.8 * l1_loss + 0.2 * consistency_loss  
            if epoch < 100:
                loss = consistency_loss 
            else:
                loss = 0.85 * consistency_loss + 0.15 * l1_loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * normals.size(0)
            train_l1 += l1_loss.item() * normals.size(0)
            train_cons += consistency_loss.item() * normals.size(0)
            train_mse += mse_loss.item() * normals.size(0)
            train_tv += tv.item() * normals.size(0)

        train_loss /= len(train_loader.dataset)
        train_l1 /= len(train_loader.dataset)
        train_cons /= len(train_loader.dataset)
        train_mse /= len(train_loader.dataset)
        train_tv /= len(train_loader.dataset)
        train_losses.append(train_loss)
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}")

        model.eval()
        val_loss = 0.0
        val_l1 = 0.0
        val_cons = 0.0
        val_mse = 0.0
        val_tv = 0.0
        with torch.no_grad():
            for normals, depths in val_loader:
                normals, depths = normals.to(device), depths.to(device)
                outputs = model(normals)
                pred_normals = []
                for i in range(outputs.size(0)):
                    pred_normal = compute_normal_map_from_depth(outputs[i].squeeze(0))
                    pred_normals.append(pred_normal.unsqueeze(0))
                pred_normal = torch.cat(pred_normals, dim=0)  # (B,3,H,W)
                consistency_loss = F.l1_loss(pred_normal, normals, reduction='mean') 
                l1_loss = criterion(outputs, depths)
                mse_loss = nn.MSELoss()(outputs, depths)
                tv = tv_loss(outputs.squeeze(1))
                # si = si_loss(outputs, depths)
                # if epoch < 60:
                #     loss = 0.6 * l1_loss + 0.35 * consistency_loss + 0.05 * mse_loss
                # else:
                #     loss = 0.8 * l1_loss + 0.2 * consistency_loss
                if epoch < 100:
                    loss = consistency_loss 
                else:
                    loss = 0.85 * consistency_loss + 0.15 * l1_loss
                val_loss += loss.item() * normals.size(0)
                val_l1 += l1_loss.item() * normals.size(0)
                val_cons += consistency_loss.item() * normals.size(0)
                val_mse += mse_loss.item() * normals.size(0)
                val_tv += tv.item() * normals.size(0)

        val_loss /= len(val_loader.dataset)
        val_l1 /= len(val_loader.dataset)
        val_cons /= len(val_loader.dataset)
        val_mse /= len(val_loader.dataset)
        val_tv /= len(val_loader.dataset)
        val_losses.append(val_loss)
        print(f"Epoch [{epoch+1}/{epochs}], Val Loss: {val_loss:.4f}")

        with open(log_file, 'a') as f:
            f.write(f"Epoch [{epoch+1}/{epochs}], "
                    f"Train L1: {train_l1:.4f}, Train Cons: {train_cons:.4f}, Train MSE: {train_mse:.4f}, Train TV: {train_tv:.4f}, "
                    f"Val L1: {val_l1:.4f}, Val Cons: {val_cons:.4f}, Val MSE: {val_mse:.4f}, Val TV: {val_tv:.4f}\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), f'best_model-{version}.pth')
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print("Early stopping triggered")
                break

    torch.save(model.state_dict(), f'resunet_depth_model-{version}.pth')
    print(f"Training completed. Model saved as 'resunet_depth_model-{version}.pth'")

    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss', color='blue')
    plt.plot(range(1, len(val_losses) + 1), val_losses, label='Val Loss', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'loss_curve-{version}.png')
    plt.close()
    print(f"Loss curve saved as 'loss_curve-{version}.png'")

    with torch.no_grad():
        for normals, depths in val_loader:
            normals, depths = normals.to(device), depths.to(device)
            outputs = model(normals)
            normal_sample = normals[0].cpu()  # (3, H, W)
            gt_depth = depths[0].cpu().squeeze(0)
            pred_depth = outputs[0].cpu().squeeze(0)
            break

    normal_rgb = ((normal_sample.permute(1, 2, 0).numpy() + 1) / 2 * 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(normal_rgb)
    axes[0].set_title('Input Normal Map')
    axes[0].axis('off')

    axes[1].imshow(gt_depth.numpy(), cmap='viridis')
    axes[1].set_title('Ground Truth Depth')
    axes[1].axis('off')

    axes[2].imshow(pred_depth.numpy(), cmap='viridis')
    axes[2].set_title('Predicted Depth')
    axes[2].axis('off')

    plt.savefig(f'prediction_visualization-{version}.png')
    plt.close()
    print(f"Prediction visualization saved as 'prediction_visualization-{version}.png'")

if __name__ == "__main__":
    data_dir = '../AFM_large'
    train_model(data_dir)
```

测试代码如下：

```python
import os
import numpy as np
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.transforms.functional import rotate  

# class ResUNet(nn.Module):
#     def __init__(self, init_weights=True):
#         super(ResUNet, self).__init__()

#         # Encoder with Residual Blocks
#         self.conv1 = self._res_block(3, 32)  
#         self.pool1 = nn.MaxPool2d(2)

#         self.conv2 = self._res_block(32, 64)
#         self.pool2 = nn.MaxPool2d(2)

#         self.conv3 = self._res_block(64, 128)
#         self.pool3 = nn.MaxPool2d(2)

#         self.conv4 = self._res_block(128, 256)
#         self.pool4 = nn.MaxPool2d(2)

#         self.bottleneck = self._res_block(256, 512)  # Bottleneck

#         self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
#         self.conv_up1 = self._res_block(512 + 256, 256)

#         self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
#         self.conv_up2 = self._res_block(256 + 128, 128)

#         self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
#         self.conv_up3 = self._res_block(128 + 64, 64)

#         self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
#         self.conv_up4 = self._res_block(64 + 32, 32)

#         self.output = nn.Conv2d(32, 1, kernel_size=1)

#         if init_weights:
#             self._initialize_weights()

#     def _res_block(self, in_channels, out_channels):
#         return nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
#             nn.BatchNorm2d(out_channels),  
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.1),  
#             nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
#             nn.BatchNorm2d(out_channels),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.1)
#         )

#     def forward(self, x):
#         c1 = self.conv1(x)
#         p1 = self.pool1(c1)

#         c2 = self.conv2(p1)
#         p2 = self.pool2(c2)

#         c3 = self.conv3(p2)
#         p3 = self.pool3(c3)

#         c4 = self.conv4(p3)
#         p4 = self.pool4(c4)

#         bottleneck = self.bottleneck(p4)

#         u1 = self.up1(bottleneck)
#         u1 = torch.cat([u1, c4], dim=1)
#         c5 = self.conv_up1(u1)

#         u2 = self.up2(c5)
#         u2 = torch.cat([u2, c3], dim=1)
#         c6 = self.conv_up2(u2)

#         u3 = self.up3(c6)
#         u3 = torch.cat([u3, c2], dim=1)
#         c7 = self.conv_up3(u3)

#         u4 = self.up4(c7)
#         u4 = torch.cat([u4, c1], dim=1)
#         c8 = self.conv_up4(u4)

#         output = self.output(c8)
#         return output

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.xavier_uniform_(m.weight)
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super(CBAM, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).squeeze(-1).squeeze(-1))
        max_out = self.fc(self.max_pool(x).squeeze(-1).squeeze(-1))
        channel_att = self.sigmoid(avg_out + max_out).unsqueeze(-1).unsqueeze(-1)
        x = x * channel_att

        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial = torch.max(x, dim=1, keepdim=True)[0]
        spatial_att = self.sigmoid(self.conv(torch.cat([avg_spatial, max_spatial], dim=1)))
        x = x * spatial_att
        return x

class ResUNet(nn.Module):
    def __init__(self, init_weights=True):
        super(ResUNet, self).__init__()

        self.conv1 = self._res_block(3, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = self._res_block(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = self._res_block(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.conv4 = self._res_block(128, 256)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = self._res_block(256, 512)  

        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up1 = self._res_block(512 + 256, 256)
        self.att1 = CBAM(256) 

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up2 = self._res_block(256 + 128, 128)
        self.att2 = CBAM(128)

        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up3 = self._res_block(128 + 64, 64)
        self.att3 = CBAM(64)

        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up4 = self._res_block(64 + 32, 32)
        self.att4 = CBAM(32)

        self.output = nn.Conv2d(32, 1, kernel_size=1)

        if init_weights:
            self._initialize_weights()

    def _res_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        c1 = self.conv1(x)
        p1 = self.pool1(c1)

        c2 = self.conv2(p1)
        p2 = self.pool2(c2)

        c3 = self.conv3(p2)
        p3 = self.pool3(c3)

        c4 = self.conv4(p3)
        p4 = self.pool4(c4)

        bottleneck = self.bottleneck(p4)

        u1 = self.up1(bottleneck)
        u1 = torch.cat([u1, c4], dim=1)
        c5 = self.conv_up1(u1)
        c5 = self.att1(c5) 

        u2 = self.up2(c5)
        u2 = torch.cat([u2, c3], dim=1)
        c6 = self.conv_up2(u2)
        c6 = self.att2(c6)

        u3 = self.up3(c6)
        u3 = torch.cat([u3, c2], dim=1)
        c7 = self.conv_up3(u3)
        c7 = self.att3(c7)

        u4 = self.up4(c7)
        u4 = torch.cat([u4, c1], dim=1)
        c8 = self.conv_up4(u4)
        c8 = self.att4(c8)

        output = self.output(c8)
        return output

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

def compute_normal_map_from_depth(depth_tensor):  
    sobel_kernel_x = torch.tensor(
        [[[[ -1, 0, 1],
           [ -2, 0, 2],
           [ -1, 0, 1]]]], dtype=torch.float32).to(depth_tensor.device)
    sobel_kernel_y = torch.tensor(
        [[[[ -1, -2, -1],
           [  0,  0,  0],
           [  1,  2,  1]]]], dtype=torch.float32).to(depth_tensor.device)

    depth_4d = depth_tensor.unsqueeze(0).unsqueeze(0)
    depth_4d = F.pad(depth_4d, (1, 1, 1, 1), mode='replicate')
    gx = F.conv2d(depth_4d, sobel_kernel_x)
    gy = F.conv2d(depth_4d, sobel_kernel_y)

    gx = gx.squeeze(0).squeeze(0)  
    gy = gy.squeeze(0).squeeze(0)

    ones = torch.ones_like(gx)
    normal_map = torch.stack([-gx, -gy, ones], dim=0)
    normal_map = F.normalize(normal_map, p=2, dim=0)  
    return normal_map

# 测试函数
def test_model(npy_file_path, model_path='best_model-13.pth'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = ResUNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    normal_map = np.load(npy_file_path).astype(np.float32)
    normal_map = torch.from_numpy(normal_map).to(device)
    normal_map = F.normalize(normal_map, p=2, dim=0)  
    input_normal = normal_map.unsqueeze(0)  # (1, 3, H, W)
    with torch.no_grad():
        pred_depth = model(input_normal).squeeze(0).squeeze(0)  # (H, W)
    normal_rgb = ((normal_map.permute(1, 2, 0).cpu().numpy() + 1) / 2 * 255).astype(np.uint8)
    pred_depth_np = pred_depth.cpu().numpy() 

    pred_depth_tensor = torch.from_numpy(pred_depth_np).to(device)
    pred_normal_map = compute_normal_map_from_depth(pred_depth_tensor)
    pred_normal_rgb = ((pred_normal_map.permute(1, 2, 0).cpu().numpy() + 1) / 2 * 255).astype(np.uint8)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(normal_rgb)
    axes[0].set_title('Input Normal Map')
    axes[0].axis('off')

    axes[1].imshow(pred_normal_rgb)
    axes[1].set_title('Predicted Normal Map')
    axes[1].axis('off')

    axes[2].imshow(pred_depth_np, cmap='viridis')
    axes[2].set_title('Predicted Depth')
    axes[2].axis('off')

    
    plt.show()

    with open('test.xyz', 'w') as f:
        for i in range(pred_depth_np.shape[0]):
            for j in range(pred_depth_np.shape[1]):
                f.write(f"{j} {i} {pred_depth_np[i, j] }\n")


if __name__ == "__main__":
    num = random.randint(1, 995)
    version = 19
    # for i in range(num,num+5):
    #     npy_file_path = f'../AFM_large/{i}.npy'
    #     test_model(npy_file_path,model_path=f'best_model-{version}.pth')
    # npy_file_path = f'../AFM_large/{num}.npy'
    npy_file_path = '../final_normal_map_4ch.npy'
    test_model(npy_file_path, model_path=f'best_model-{version}.pth')
```

## 结果与分析
模型在验证集上取得较低 Loss，Loss 曲线如下：

![训练和验证 Loss 曲线](../loss_curve-19.png)

预测结果如下：

![输入法向量图与预测深度图](../prediction_visualization-19.png)

## 结论
通过优化损失函数和训练策略，成功实现从法向量到三维结构的精确重建。未来可进一步优化数据增强和损失函数，提升模型泛化能力。