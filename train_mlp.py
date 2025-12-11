"""
股票涨跌预测模型：纯MLP
输入：127个静态特征 + 1个动态特征(t-0) = 128维
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============== 配置 ==============
class Config:
    data_dir = '/mnt/sjy/datasets/djc'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 模型参数
    static_dim = 127
    input_dim = 128  # 127个静态特征 + 1个动态特征
    hidden_dims = [256, 128, 64]  # MLP隐藏层
    dropout = 0.3
    
    # 训练参数
    batch_size = 2048
    lr = 5e-4
    weight_decay = 1e-5
    epochs = 50
    patience = 15

config = Config()
print(f"Using device: {config.device}")


# ============== 数据加载 ==============
def load_data():
    print("Loading data...")
    train_df = pd.read_csv(os.path.join(config.data_dir, 'Train.csv'))
    val_df = pd.read_csv(os.path.join(config.data_dir, 'Validation.csv'))
    test_df = pd.read_csv(os.path.join(config.data_dir, 'Test.csv'))
    
    print(f"Train: {len(train_df):,} samples")
    print(f"Validation: {len(val_df):,} samples")
    print(f"Test: {len(test_df):,} samples")
    
    return train_df, val_df, test_df


# ============== 数据集 ==============
class StockDataset(Dataset):
    def __init__(self, df, has_label=True):
        self.has_label = has_label
        
        # 静态特征列
        static_cols = [f'feature{i}' for i in range(1, 128)]
        
        # 提取特征：只用当前时间点 t-0
        dynamic_data = df['t-0'].values  # (N,)
        static_data = df[static_cols].values  # (N, 127)
        
        # 处理缺失值
        dynamic_data = np.nan_to_num(dynamic_data, nan=0.0)
        static_data = np.nan_to_num(static_data, nan=0.0)
        
        # 拼接特征: (N, 128) = 127静态 + 1动态
        features = np.concatenate([static_data, dynamic_data.reshape(-1, 1)], axis=1)
        self.features = torch.tensor(features, dtype=torch.float32)
        
        # 标签
        if has_label:
            self.labels = torch.tensor(df['t+1'].values, dtype=torch.float32)
        
        self.stk_dates = df['Stk_date'].values
    
    def __len__(self):
        return len(self.stk_dates)
    
    def __getitem__(self, idx):
        if self.has_label:
            return self.features[idx], self.labels[idx]
        return self.features[idx]


# ============== MLP模型 ==============
class MLPModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 特征标准化（128维）
        self.input_norm = nn.BatchNorm1d(config.input_dim)
        
        # 构建MLP层
        layers = []
        in_dim = config.input_dim
        for hidden_dim in config.hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout)
            ])
            in_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(in_dim, 1))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        x: (B, 128) - 基础特征
        """
        x = self.input_norm(x)
        logits = self.mlp(x).squeeze(-1)
        return torch.sigmoid(logits)


# ============== 训练函数 ==============
def train_epoch(model, loader, optimizer, criterion, device, label_smoothing=0.1):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for features, labels in tqdm(loader, desc="Training", leave=False):
        features = features.to(device)
        labels = labels.to(device)
        
        # Label Smoothing
        smooth_labels = labels * (1 - label_smoothing) + 0.5 * label_smoothing
        
        optimizer.zero_grad()
        preds = model(features)
        loss = criterion(preds, smooth_labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item() * len(labels)
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    auc = roc_auc_score(all_labels, all_preds)
    return avg_loss, auc


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in tqdm(loader, desc="Evaluating", leave=False):
            features = features.to(device)
            labels = labels.to(device)
            
            preds = model(features)
            loss = criterion(preds, labels)
            
            total_loss += loss.item() * len(labels)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    auc = roc_auc_score(all_labels, all_preds)
    return avg_loss, auc


def predict(model, loader, dataset, device):
    model.eval()
    all_preds = []
    
    with torch.no_grad():
        for features in tqdm(loader, desc="Predicting"):
            features = features.to(device)
            preds = model(features)
            all_preds.extend(preds.cpu().numpy())
    
    return dataset.stk_dates, all_preds


# ============== 主函数 ==============
def main():
    # 加载数据
    train_df, val_df, test_df = load_data()
    
    # 创建数据集
    print("\nCreating datasets...")
    train_dataset = StockDataset(train_df, has_label=True)
    val_dataset = StockDataset(val_df, has_label=True)
    test_dataset = StockDataset(test_df, has_label=False)
    
    # DataLoader
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )
    
    # 创建模型
    print("\nCreating model...")
    model = MLPModel(config).to(config.device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 损失函数和优化器
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, min_lr=1e-6
    )
    
    # 训练
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50)
    
    best_val_auc = 0
    patience_counter = 0
    
    for epoch in range(config.epochs):
        train_loss, train_auc = train_epoch(
            model, train_loader, optimizer, criterion, config.device
        )
        val_loss, val_auc = evaluate(model, val_loader, criterion, config.device)
        scheduler.step(val_auc)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:02d}/{config.epochs} | "
              f"Train Loss: {train_loss:.4f}, AUC: {train_auc:.4f} | "
              f"Val Loss: {val_loss:.4f}, AUC: {val_auc:.4f} | "
              f"LR: {current_lr:.2e}")
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_auc': val_auc,
            }, 'best_model_mlp.pt')
            print(f"  -> New best model saved! (AUC: {val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # 加载最佳模型
    print("\n" + "="*50)
    print("Loading best model for prediction...")
    checkpoint = torch.load('best_model_mlp.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best validation AUC: {checkpoint['val_auc']:.4f}")
    
    # 生成预测
    print("\nGenerating predictions...")
    stk_dates, predictions = predict(model, test_loader, test_dataset, config.device)
    
    # 保存结果
    submission = pd.DataFrame({
        'Stk_date': stk_dates,
        '涨跌t+1': predictions
    })
    submission.to_csv('submission_mlp.csv', index=False)
    print(f"\nSubmission saved to submission_mlp.csv ({len(submission)} rows)")
    print(f"Prediction range: [{min(predictions):.4f}, {max(predictions):.4f}]")
    
    print("\n" + "="*50)
    print("Done!")
    print("="*50)


if __name__ == '__main__':
    main()
