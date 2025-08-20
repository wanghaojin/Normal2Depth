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
version = 21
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

def compute_normal_map_from_depth(depth_tensor):
    scharr_kernel_x = torch.tensor(
        [[[[ -3, 0, 3],
           [-10, 0,10],
           [ -3, 0, 3]]]], dtype=torch.float32).to(depth_tensor.device) / 32 
    scharr_kernel_y = torch.tensor(
        [[[[ -3,-10, -3],
           [  0,  0,  0],
           [  3, 10,  3]]]], dtype=torch.float32).to(depth_tensor.device) / 32

    depth_4d = depth_tensor.unsqueeze(0).unsqueeze(0)
    depth_4d = F.pad(depth_4d, (1, 1, 1, 1), mode='replicate')
    gx = F.conv2d(depth_4d, scharr_kernel_x).squeeze()
    gy = F.conv2d(depth_4d, scharr_kernel_y).squeeze()

    ones = torch.ones_like(gx)
    normal_map = torch.stack([-gx, -gy, ones], dim=0)
    normal_map = F.normalize(normal_map, p=2, dim=0)
    return normal_map

# def compute_normal_map_from_depth(depth_tensor):  
#     sobel_kernel_x = torch.tensor(
#         [[[[ -1, 0, 1],
#            [ -2, 0, 2],
#            [ -1, 0, 1]]]], dtype=torch.float32).to(depth_tensor.device)
#     sobel_kernel_y = torch.tensor(
#         [[[[ -1, -2, -1],
#            [  0,  0,  0],
#            [  1,  2,  1]]]], dtype=torch.float32).to(depth_tensor.device)

#     depth_4d = depth_tensor.unsqueeze(0).unsqueeze(0)
#     depth_4d = F.pad(depth_4d, (1, 1, 1, 1), mode='replicate')
#     gx = F.conv2d(depth_4d, sobel_kernel_x)
#     gy = F.conv2d(depth_4d, sobel_kernel_y)

#     gx = gx.squeeze(0).squeeze(0)  
#     gy = gy.squeeze(0).squeeze(0)

#     ones = torch.ones_like(gx)
#     normal_map = torch.stack([-gx, -gy, ones], dim=0)
#     normal_map = F.normalize(normal_map, p=2, dim=0)  
#     return normal_map

def compute_angular_error(pred_normals, gt_normals):
    dot = torch.sum(pred_normals * gt_normals, dim=1)  # (B,H,W)
    dot = torch.clamp(dot, -1.0, 1.0)
    angular_error = torch.acos(dot) * (180.0 / np.pi)  # degrees
    return torch.mean(angular_error)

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

def integrability_loss(depth):
    # depth: (B,1,H,W)
    gx, gy = gradient_sobel(depth.squeeze(1))  
    dgy_dx, _ = gradient_sobel(gy.unsqueeze(1).squeeze(1))
    _, dgx_dy = gradient_sobel(gx.unsqueeze(1).squeeze(1))
    curl = dgy_dx - dgx_dy
    return torch.mean(curl ** 2)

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
        depth_tensor = torch.from_numpy(depth_np)
        if torch.rand(1) < 0.5:
            depth_tensor = torch.flip(depth_tensor, [0])  
        if torch.rand(1) < 0.5:
            depth_tensor = torch.flip(depth_tensor, [1]) 
        angle = self.rotation_angles[torch.randint(0, len(self.rotation_angles), (1,)).item()]
        depth_tensor = rotate(depth_tensor.unsqueeze(0), angle, fill=0, interpolation=transforms.InterpolationMode.BILINEAR).squeeze(0)

        depth_tensor = self.affine_transform(depth_tensor.unsqueeze(0)).squeeze(0)

        h, w = depth_tensor.shape
        center_value = depth_tensor[h//2, w//2]
        depth_tensor = depth_tensor - center_value

        normal_map = compute_normal_map_from_depth(depth_tensor)

        if torch.rand(1) < 0.3:
            noise = torch.randn_like(normal_map) * 0.005  
            normal_map = F.normalize(normal_map + noise, p=2, dim=0)

        depth_tensor = depth_tensor.unsqueeze(0)
        return normal_map, depth_tensor

def train_model(data_dir, batch_size=2, epochs=400, lr=1e-4, train_split=0.8, patience=50):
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

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    train_losses = []
    val_losses = []
    best_val_angular = float('inf') 
    early_stop_counter = 0

    log_file = f'epoch_log-{version}.txt'
    if os.path.exists(log_file):
        os.remove(log_file) 

    for epoch in tqdm(range(epochs)):
        current_epoch = epoch
        model.train()
        train_loss = 0.0
        train_cons = 0.0
        train_integ = 0.0
        for normals, depths in train_loader:
            normals, depths = normals.to(device), depths.to(device)
            optimizer.zero_grad()
            outputs = model(normals)
            pred_normals = []
            for i in range(outputs.size(0)):
                pred_normal = compute_normal_map_from_depth(outputs[i].squeeze(0))
                pred_normals.append(pred_normal.unsqueeze(0))
            pred_normal = torch.cat(pred_normals, dim=0)  # (B,3,H,W)
            consistency_loss = nn.MSELoss()(pred_normal, normals)
            integ_loss = integrability_loss(outputs)
            if epoch < 100:
                loss = consistency_loss
            else:
                loss = consistency_loss + 0.1 * integ_loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * normals.size(0)
            train_cons += consistency_loss.item() * normals.size(0)
            train_integ += integ_loss.item() * normals.size(0)

        train_loss /= len(train_loader.dataset)
        train_cons /= len(train_loader.dataset)
        train_integ /= len(train_loader.dataset)
        train_losses.append(train_loss)
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}")

        model.eval()
        val_loss = 0.0
        val_cons = 0.0
        val_integ = 0.0
        val_angular = 0.0
        with torch.no_grad():
            for normals, depths in val_loader:
                normals, depths = normals.to(device), depths.to(device)
                outputs = model(normals)
                pred_normals = []
                for i in range(outputs.size(0)):
                    pred_normal = compute_normal_map_from_depth(outputs[i].squeeze(0))
                    pred_normals.append(pred_normal.unsqueeze(0))
                pred_normal = torch.cat(pred_normals, dim=0)  # (B,3,H,W)
                consistency_loss = nn.MSELoss()(pred_normal, normals)
                integ_loss = integrability_loss(outputs)
                angular_err = compute_angular_error(pred_normal, normals)
                if epoch < 100:
                    loss = consistency_loss
                else:
                    loss = consistency_loss + 0.1 * integ_loss
                val_loss += loss.item() * normals.size(0)
                val_cons += consistency_loss.item() * normals.size(0)
                val_integ += integ_loss.item() * normals.size(0)
                val_angular += angular_err.item() * normals.size(0)

        val_loss /= len(val_loader.dataset)
        val_cons /= len(val_loader.dataset)
        val_integ /= len(val_loader.dataset)
        val_angular /= len(val_loader.dataset)
        val_losses.append(val_loss)
        print(f"Epoch [{epoch+1}/{epochs}], Val Loss: {val_loss:.4f}, Val Angular Error: {val_angular:.4f}")

        with open(log_file, 'a') as f:
            f.write(f"Epoch [{epoch+1}/{epochs}], "
                    f"Train Cons: {train_cons:.4f}, Train Integ: {train_integ:.4f}, "
                    f"Val Cons: {val_cons:.4f}, Val Integ: {val_integ:.4f}, Val Angular: {val_angular:.4f}\n")

        if val_angular < best_val_angular:
            best_val_angular = val_angular
            early_stop_counter = 0
            torch.save(model.state_dict(), f'best_model-{version}.pth')
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print("Early stopping triggered")
                break

        scheduler.step()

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