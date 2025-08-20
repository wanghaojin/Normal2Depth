# 工作报告 2025.8.3 - 王昊金

**作者：** 王昊金  
**日期：** 2025 年 8 月 16 日

## 工作内容

### 三维重构

* 优化normalmap2depthmap，新的训练策略下模型更快收敛，准确率更高,结果如下：

![训练和验证 Loss 曲线](../test21.png)

* 修改论文，润色，绘图

### EBSD校准

* 实现菊池线图像到球面的映射

![训练和验证 Loss 曲线](data/top_view_custom_1.png)

![训练和验证 Loss 曲线](data/top_view_custom_2.png)

![训练和验证 Loss 曲线](data/top_view_custom_3.png)

![训练和验证 Loss 曲线](data/top_view_custom_4.png)

![训练和验证 Loss 曲线](data/top_view_custom_5.png)

![训练和验证 Loss 曲线](data/top_view_custom_6.png)

* 实现菊池线图像的初步拟合校准

![训练和验证 Loss 曲线](data/top_view_merged.png)

### 计算机视觉方向尝试

* 实现Canny图像边缘检测，在EBSD菊池线上取得不错效果，未来准备基于此成果用于深度学习损失函数设计

![训练和验证 Loss 曲线](data/canny.png)

* 实现Harris角点检测，并提取EBSD菊池线的特征信息

![训练和验证 Loss 曲线](data/harris.png)

## 代码

###三维重构

* 模型训练代码如下：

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

def train_model(data_dir, batch_size=2, epochs=400, lr=1e-4, train_split=0.8, patience=400):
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
                loss = consistency_loss + 0.05 * l1_loss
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
### EBSD

* sphere_projector.py:用于实现球面投影

```python
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from scipy.interpolate import griddata

class SphereProjector:
    def __init__(self, image_path, wd=15, image_size=470, circle_radius=16, res=2500):
        self.image_path = image_path
        self.wd = wd
        self.R = -0.14 * wd + 21.08
        if self.R <= 0:
            raise ValueError("R must be positive. Adjust WD.")
        self.image_size = image_size
        self.circle_radius = circle_radius
        self.res = res

        self.img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if self.img is None:
            raise ValueError("无法加载图片，请检查路径。")
        if self.img.shape[0] != self.image_size or self.img.shape[1] != self.image_size:
            raise ValueError(f"图片尺寸必须为 {self.image_size}x{self.image_size}，请检查图片。")
        if self.img.dtype == np.uint8:
            self.img = self.img.astype(np.float32) / 255.0
        elif self.img.max() > 1.0:
            self.img = self.img / 255.0

        x_img = np.linspace(-circle_radius, circle_radius, image_size)
        y_img = np.linspace(-circle_radius, circle_radius, image_size)
        X_img, Y_img = np.meshgrid(x_img, y_img)
        mask = np.sqrt(X_img**2 + Y_img**2) > circle_radius
        self.img[mask] = 1.0  # 白色

    def _compute_tangent_center(self):

        k = 2.47 / 2.5
        b = 10.64 - 15 * k
        f_wd = k * self.wd + b
        center_x = (self.image_size - 1) / 2.0
        center_y = (self.image_size - 1) / 2.0 * (f_wd / self.circle_radius)
        return center_x, center_y

    def project_to_sphere(self, center_x=None, center_y=None, output_npy='proj_colors.npy', phi_deg: float = 0.0, return_coverage: bool = False):

        tangent_cx, tangent_cy = self._compute_tangent_center()

        theta = np.linspace(0, np.pi, self.res)
        phi = np.linspace(0, 2*np.pi, self.res)
        THETA, PHI = np.meshgrid(theta, phi)

        X = self.R * np.sin(THETA) * np.cos(PHI)
        Y = self.R * np.sin(THETA) * np.sin(PHI)
        Z = self.R * np.cos(THETA)


        max_theta = 2 * np.arctan(self.circle_radius / (2 * self.R))
        mask_theta = THETA < max_theta
        proj_radius = 2 * self.R * np.tan(THETA / 2)

        phi_offset = np.deg2rad(phi_deg)
        PHI_eff = (PHI - phi_offset) % (2 * np.pi)
        u = proj_radius * np.cos(PHI_eff)
        v = proj_radius * np.sin(PHI_eff)
        px_per_unit = (self.image_size - 1) / (2.0 * self.circle_radius)
        img_u = tangent_cx + u * px_per_unit
        img_v = tangent_cy + v * px_per_unit

        inside_img = (img_u >= 0) & (img_u <= (self.image_size - 1)) & (img_v >= 0) & (img_v <= (self.image_size - 1))
        within_circle = (u * u + v * v) <= (self.circle_radius * self.circle_radius)
        mask_uv = inside_img & within_circle & mask_theta

        colors = np.ones((self.res, self.res, 3)) * [1.0, 1.0, 1.0]

        valid_idx = np.where(mask_uv)
        coords = np.array([img_v[valid_idx], img_u[valid_idx]])
        gray_values = map_coordinates(self.img, coords, order=1, mode='constant', cval=1.0)
        colors[valid_idx[0], valid_idx[1]] = np.stack([gray_values] * 3, axis=-1)
        X_rot, Y_rot, Z_rot = X, Y, Z
        THETA_rot, PHI_rot = THETA, PHI
        proj_x = np.linspace(-self.R, self.R, self.res)
        proj_y = np.linspace(-self.R, self.R, self.res)
        PROJ_X, PROJ_Y = np.meshgrid(proj_x, proj_y)
        proj_r = np.sqrt(PROJ_X**2 + PROJ_Y**2)
        proj_mask = proj_r <= self.R

        theta_proj = np.zeros_like(proj_r)
        theta_proj[proj_mask] = np.arcsin(proj_r[proj_mask] / self.R)
        phi_proj = np.arctan2(PROJ_Y, PROJ_X) % (2 * np.pi)

        points = np.column_stack((THETA_rot.flatten(), PHI_rot.flatten()))
        values = colors.reshape(-1, 3)

        proj_colors = np.ones((self.res, self.res, 3)) * [1, 1, 1] 
        coverage_mask_2d = np.zeros((self.res, self.res), dtype=bool)
        cap_mask = proj_mask & (theta_proj <= max_theta)
        valid_x, valid_y = np.where(cap_mask)
        valid_theta = theta_proj[valid_x, valid_y]
        valid_phi = phi_proj[valid_x, valid_y]
        valid_points = np.column_stack((valid_theta, valid_phi))

        interp_colors = np.zeros((len(valid_x), 3))
        for i in range(3):
            interp_colors[:, i] = griddata(points, values[:, i], valid_points, method='nearest', fill_value=1.0)

        z_interp = griddata(points, Z_rot.flatten(), valid_points, method='nearest')
        visible_mask = z_interp > 0
        proj_colors[valid_x[visible_mask], valid_y[visible_mask]] = interp_colors[visible_mask]
        coverage_mask_2d[valid_x[visible_mask], valid_y[visible_mask]] = True

        if output_npy:
            np.save(output_npy, proj_colors)

        if return_coverage:
            return proj_colors, coverage_mask_2d
        return proj_colors

    def project_gray_and_mask(self, phi_deg: float = 0.0):
        proj_colors, coverage = self.project_to_sphere(
            output_npy='', phi_deg=phi_deg, return_coverage=True
        )
        proj_gray = proj_colors[:, :, 0].astype(float)
        return proj_gray, coverage
```

* main.py:调用sphere_projector.py中的工具实现投影

```python
import os
import cv2
import numpy as np

from sphere_projector import SphereProjector


def project_and_save(image_path: str, wd: float = 15, circle_radius: float = 16, res: int = 2500):
    img0 = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img0 is None:
        raise ValueError(f'无法加载图片: {image_path}')
    height, width = img0.shape

    projector = SphereProjector(
        image_path=image_path,
        wd=wd,
        image_size=width,
        circle_radius=circle_radius,
        res=res,
    )

    proj_colors = projector.project_to_sphere(output_npy='')
    proj_rgb = (proj_colors * 255.0).clip(0, 255).astype(np.uint8)
    proj_gray = cv2.cvtColor(proj_rgb, cv2.COLOR_RGB2GRAY)

    # 输出到仓库根目录，文件名带编号
    base = os.path.splitext(os.path.basename(image_path))[0]
    out_top = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', f'top_view_custom_{base}.png'))
    cv2.imwrite(out_top, proj_gray)

    # 标注相切点
    cx, cy = projector._compute_tangent_center()
    marked = cv2.cvtColor(img0, cv2.COLOR_GRAY2BGR)
    cv2.circle(marked, (int(round(cx)), int(round(cy))), 10, (0, 0, 255), -1)
    out_mark = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', f'marked_image_{base}.png'))
    cv2.imwrite(out_mark, marked)


def main():
    script_dir = os.path.dirname(__file__)
    data_dir = os.path.join(script_dir, 'data')

    # 仅执行“计算相切点并投影”的流程，不做匹配与合并
    for num in range(1, 7):
        image_path = os.path.join(data_dir, f'{num}.bmp')
        if not os.path.exists(image_path):
            print(f'跳过：未找到 {image_path}')
            continue
        project_and_save(image_path)
    print('完成：单张图相切点标注与球面投影已输出到仓库根目录。')


if __name__ == '__main__':
    main()
```

### 计算机视觉方向尝试

* utils.py:实现harris、canny检测的工具

```python
import matplotlib.pyplot as plt
import numpy as np
import cv2
import seaborn as sns

class conv_2d():
    def __init__(self, image,kernel):
        self.img = image
        self.k = kernel

    def plot(self):
        plt.imshow(self.img[:,:,::-1])
        plt.axis('off')
        plt.title('Input')
        plt.show()

        fig = plt.figure(figsize=(2, 1.5))
        sns.heatmap(self.k)
        plt.axis('off')
        plt.title('Kernel')
        plt.show()
    
    def convolution(self,data,k):
        return cv2.filter2D(data, -1, k)
    
    def plot_conv(self):
        img_new = self.convolution(self.img, self.k)
        plt.figure()
        plt.imshow(img_new[:,:,::-1])
        plt.axis('off')
        plt.title('Output')
        plt.show()

def plot_image(image,name,cmap = 'gray'):
    #如果是彩色图像
    if len(image.shape) == 3 and image.shape[2] == 3:
        plt.figure()
        plt.imshow(image[:,:,::-1])
        plt.axis('off')
        plt.title(name)
        plt.show()
    else:
        plt.imshow(image, cmap=cmap)
        plt.axis('off')
        plt.title(name)
        plt.show()


def CCORR(img,temp,normalize = True):
    w, h = temp.shape[::-1]
    W, H = img.shape[::-1]
    res = np.zeros((W - w + 1, H - h + 1))
    temp = np.array(temp, dtype=np.float32)
    img = np.array(img, dtype=np.float32)
    t = np.sqrt(np.sum(temp ** 2))
    for i in range(W - w + 1):
        for j in range(H - h + 1):
            sub_img = img[j:j + h, i:i + w] 
            res[i, j] = np.sum(temp * sub_img)
            if normalize:
                res[i, j] = res[i, j] / t / np.sqrt(np.sum(sub_img ** 2))

    return res

class temp_match_single():
    def __init__(self, image, temp):
        self.img = image
        self.temp = temp
    
    def match(self):
        img = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        temp = cv2.cvtColor(self.temp, cv2.COLOR_BGR2GRAY)
        w,h = temp.shape[::-1]

        res = CCORR(img, temp)
        loc = np.where(res == np.max(res))
        top_left = (loc[1][0], loc[0][0])
        bottom_right = (top_left[0] + w, top_left[1] + h)
        cv2.rectangle(self.img, top_left, bottom_right, (255, 255, 255), 1)
        plot_image(self.img, 'Matched Image')

def gaussian_kernel(size, sigma=1):
    """Generates a Gaussian kernel."""
    kernel = cv2.getGaussianKernel(size, sigma)
    return np.outer(kernel, kernel)

def partial_x(img):
    try:
        Hi, Wi = img.shape
    except ValueError:
        print(img.shape)
    out = np.zeros((Hi,Wi))
    k = np.array([[0,0,0],[0.5,0,-0.5],[0,0,0]])
    out = cv2.filter2D(img, -1, k)
    return out

def partial_y(img):
    Hi, Wi = img.shape
    out = np.zeros((Hi,Wi))
    k = np.array([[0,0.5,0],[0,0,0],[0,-0.5,0]])
    out = cv2.filter2D(img, -1, k)
    return out

def gradient(img):
    G = np.zeros(img.shape)
    theta = np.zeros(img.shape)
    dx = partial_x(img)
    dy = partial_y(img)
    G = np.sqrt(dx**2 + dy**2)
    theta = np.rad2deg(np.arctan2(dy, dx))
    theta %= 360
    return G,theta

def non_maximum_suppression(G, theta):
    H, W = G.shape
    theta = np.floor((theta + 22.5 ) / 45) * 45
    theta %= 360
    out = G.copy()

    for i in range(1, H - 1):
        for j in range(1, W - 1):
            angle = theta[i, j]
            if angle == 0 or angle == 180:
                ma = max(G[i, j - 1], G[i, j + 1])
            elif angle == 45 or angle == 45 + 180:
                ma = max(G[i - 1, j - 1], G[i + 1, j + 1])
            elif angle == 90 or angle == 90 + 180:
                ma = max(G[i - 1, j], G[i + 1, j])
            elif angle == 135 or angle == 135 + 180:
                ma = max(G[i - 1, j + 1], G[i + 1, j - 1])
            else:
                print(angle)
                raise
            if G[i, j] < ma:
                out[i, j] = 0
    return out

def double_thresholding(img, high, low):
    strong_edges = np.zeros(img.shape)
    weak_edges = np.zeros(img.shape)
    a, b = img.shape
    for i in range(a):
        for j in range(b):
            if img[i, j] >= high:
                strong_edges[i, j] = 1
            elif img[i, j] >= low and img[i, j] < high:
                weak_edges[i, j] = 1
    return strong_edges, weak_edges

def get_neighbors(x, y, H, W):
    neighbors = []
    for i in (x-1, x, x+1):
        for j in (y-1, y, y+1):
            if i >= 0 and i < H and j >= 0 and j < W:
                if i == x and j == y:
                    continue
                neighbors.append((i, j))
    return neighbors

def link_edges(strong_edges, weak_edges):
    H, W = strong_edges.shape
    indices = np.stack(np.nonzero(strong_edges)).T
    edges = np.zeros((H,W),dtype = np.bool_)
    weak_edges = np.copy(weak_edges)
    edges = np.copy(strong_edges)
    q = [(i,j) for i in range(H) for j in range(W) if strong_edges[i,j]]
    while q:
        i, j = q.pop()
        for a,b in get_neighbors(i, j, H, W):
            if weak_edges[a, b]:
                weak_edges[a,b] = 0
                edges[a, b] = 1
                q.append((a, b))
    return edges

def canny(img, kernel_size=5, sigma=1.5, high = 6, low = 3):
    kernel = gaussian_kernel(kernel_size, sigma)
    smoothed = cv2.filter2D(img, -1, kernel)
    G, theta = gradient(smoothed)
    nms = non_maximum_suppression(G, theta)
    strong_edges, weak_edges = double_thresholding(nms, high, low)
    edges = link_edges(strong_edges, weak_edges)
    return edges


def responseFunc(M):
    k = 0.04
    det = np.linalg.det(M)
    trace = np.trace(M)
    R = det - k * (trace ** 2)
    return R

def harris_corners(src, NMS = False):
    h, w = src.shape[:2]
    if len(src.shape) == 3:
        gray_image = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    cornerPoint = np.zeros_like(gray_image, dtype=np.float32)
    grad = np.zeros((h, w, 2), dtype=np.float32)
    grad[:, :, 0] = cv2.Sobel(gray_image, cv2.CV_16S, 1, 0)
    grad[:, :, 1] = cv2.Sobel(gray_image, cv2.CV_16S, 0, 1)

    Ixx = grad[:, :, 0] * grad[:, :, 0]
    Ixy = grad[:, :, 0] * grad[:, :, 1]
    Iyy = grad[:, :, 1] * grad[:, :, 1]

    Ixx = cv2.GaussianBlur(Ixx, (3, 3), sigmaX=2)
    Ixy = cv2.GaussianBlur(Ixy, (3, 3), sigmaX=2)
    Iyy = cv2.GaussianBlur(Iyy, (3, 3), sigmaX=2)\
    
    for i in range(gray_image.shape[0]):
        for j in range(gray_image.shape[1]):
            structure_matrix = np.array([[Ixx[i, j], Ixy[i, j]], [Ixy[i, j], Iyy[i, j]]])
            R = responseFunc(structure_matrix)
            cornerPoint[i, j] = R
    corners = np.zeros_like(gray_image, dtype=np.float32)
    max_value = np.max(cornerPoint)
    threshhold = 0.01
    for i in range(h):
        for j in range(w):
            if NMS:
                if cornerPoint[i][j] > threshhold * max_value and cornerPoint[i][j] == np.max(cornerPoint[max(0, i - 1):min(i+1, h-1), max(0, j - 1):min(j+1, w-1)]):
                    corners[i][j] = 255
            else:
                if cornerPoint[i][j] > threshhold * max_value:
                    corners[i][j] = 255
    return corners
```

* main.py:调用工具实现目的

```python
from utils import *
for num in [2,3]:
    img = cv2.imread(f'{num}.bmp',cv2.IMREAD_GRAYSCALE)
    plot_image(img, 'Original Image')

    canny_img = canny(img,kernel_size=13,sigma = 5,high = 7,low = 5)
    print(canny_img.shape)
    plot_image(canny_img, 'Canny Edge Detection')
    canny_img = (canny_img * 255).astype(np.uint8)
    canny_img = cv2.cvtColor(canny_img, cv2.COLOR_GRAY2BGR)
    response = harris_corners(canny_img)
    canny_img[response == 255] = [0,0,255]
    plot_image(canny_img, 'Harris Corners')
```
