"""
股票涨跌预测模型：LSTM + 行业嵌入版本
架构：
1. 每个时间点的输入 = 静态特征(127维) + 动态特征(1维) = 128维
2. LSTM处理5个时间步序列
3. 行业嵌入：同行业股票共享嵌入向量
4. 输出：涨跌概率
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    seq_len = 5  # t-4 到 t-0
    static_dim = 127  # feature1-127
    input_dim = 128  # 静态特征(127) + 动态特征(1)
    lstm_hidden = 128
    lstm_layers = 2
    industry_dim = 32  # 行业嵌入维度（减小）
    dropout = 0.4
    
    # 训练参数
    batch_size = 1024
    lr = 3e-4
    weight_decay = 1e-5
    epochs = 50
    patience = 15  # early stopping

config = Config()
print(f"Using device: {config.device}")


# ============== 辅助函数 ==============
def extract_stock_id(stk_date):
    """从Stk_date提取股票ID"""
    return stk_date.split('_')[0]


# ============== 数据加载 ==============
def load_data():
    """加载所有数据集"""
    print("Loading data...")
    train_df = pd.read_csv(os.path.join(config.data_dir, 'Train.csv'))
    val_df = pd.read_csv(os.path.join(config.data_dir, 'Validation.csv'))
    test_df = pd.read_csv(os.path.join(config.data_dir, 'Test.csv'))
    relation_df = pd.read_csv(os.path.join(config.data_dir, 'Relation.csv'))
    
    print(f"Train: {len(train_df):,} samples")
    print(f"Validation: {len(val_df):,} samples")
    print(f"Test: {len(test_df):,} samples")
    print(f"Relations: {len(relation_df):,} edges")
    
    return train_df, val_df, test_df, relation_df


def build_industry_mapping(relation_df, all_stocks):
    """
    基于'同行关系'构建行业映射
    使用Union-Find将同行业股票聚类
    """
    # 提取同行关系（列名：Stk_enc1, Stk_enc2, relation）
    industry_relations = relation_df[relation_df['relation'] == '同行关系']
    
    # Union-Find
    parent = {s: s for s in all_stocks}
    
    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    
    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py
    
    # 合并同行业股票
    for _, row in industry_relations.iterrows():
        s1, s2 = row['Stk_enc1'], row['Stk_enc2']
        if s1 in parent and s2 in parent:
            union(s1, s2)
    
    # 将根节点映射为行业ID
    roots = set(find(s) for s in all_stocks)
    root_to_industry = {r: i for i, r in enumerate(sorted(roots))}
    
    # 构建股票到行业的映射
    stock_to_industry = {s: root_to_industry[find(s)] for s in all_stocks}
    num_industries = len(roots)
    
    return stock_to_industry, num_industries


# ============== 数据集类 ==============
class StockDataset(Dataset):
    def __init__(self, df, stock_to_industry, has_label=True):
        self.has_label = has_label
        
        # 时序特征列
        seq_cols = ['t-4', 't-3', 't-2', 't-1', 't-0']
        # 静态特征列
        static_cols = [f'feature{i}' for i in range(1, 128)]
        
        # 提取特征
        seq_data = df[seq_cols].values  # (N, 5)
        static_data = df[static_cols].values  # (N, 127)
        
        # 处理缺失值
        seq_data = np.nan_to_num(seq_data, nan=0.0)
        static_data = np.nan_to_num(static_data, nan=0.0)
        
        # 构建每个时间点的特征：静态特征 + 动态特征
        # 输入形状: (N, 5, 128) - 每个时间点128维特征
        N = len(df)
        self.features = np.zeros((N, 5, 128), dtype=np.float32)
        
        for t in range(5):
            # 静态特征(127维) + 动态特征(1维)
            self.features[:, t, :127] = static_data
            self.features[:, t, 127] = seq_data[:, t]
        
        self.features = torch.tensor(self.features, dtype=torch.float32)
        
        # 提取行业索引
        stock_ids = df['Stk_date'].apply(extract_stock_id).values
        self.industry_idx = torch.tensor(
            [stock_to_industry.get(s, 0) for s in stock_ids], 
            dtype=torch.long
        )
        
        # 标签
        if has_label:
            self.labels = torch.tensor(df['t+1'].values, dtype=torch.float32)
        
        # 存储stk_date
        self.stk_dates = df['Stk_date'].values
    
    def __len__(self):
        return len(self.stk_dates)
    
    def __getitem__(self, idx):
        item = {
            'features': self.features[idx],
            'industry_idx': self.industry_idx[idx]
        }
        if self.has_label:
            item['label'] = self.labels[idx]
        return item


def collate_fn(batch):
    """自定义batch整理函数"""
    result = {
        'features': torch.stack([b['features'] for b in batch]),
        'industry_idx': torch.stack([b['industry_idx'] for b in batch]),
    }
    if 'label' in batch[0]:
        result['label'] = torch.stack([b['label'] for b in batch])
    return result


# ============== LSTM + 行业嵌入模型 ==============
class LSTMModel(nn.Module):
    def __init__(self, config, num_industries):
        super().__init__()
        self.config = config
        
        # 特征标准化层
        self.feature_norm = nn.BatchNorm1d(config.input_dim)
        
        # 行业嵌入层
        self.industry_embedding = nn.Embedding(num_industries, config.industry_dim)
        
        # 输入投影层
        self.input_proj = nn.Sequential(
            nn.Linear(config.input_dim, config.lstm_hidden),
            nn.LayerNorm(config.lstm_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout)
        )
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=config.lstm_hidden,
            hidden_size=config.lstm_hidden,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=config.dropout if config.lstm_layers > 1 else 0,
            bidirectional=True
        )
        lstm_out_dim = config.lstm_hidden * 2  # 双向
        
        # 残差投影（将输入维度映射到LSTM输出维度）
        self.residual_proj = nn.Linear(config.lstm_hidden, lstm_out_dim)
        
        # 时序注意力层
        self.attention = nn.Sequential(
            nn.Linear(lstm_out_dim, config.lstm_hidden),
            nn.Tanh(),
            nn.Linear(config.lstm_hidden, 1)
        )
        
        # 输出层（融合LSTM输出和行业嵌入）
        fusion_dim = lstm_out_dim + config.industry_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, config.lstm_hidden),
            nn.LayerNorm(config.lstm_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.lstm_hidden, config.lstm_hidden // 2),
            nn.LayerNorm(config.lstm_hidden // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.lstm_hidden // 2, 1)
        )
    
    def forward(self, features, industry_idx):
        """
        Args:
            features: (B, 5, 128) - 每个时间点的特征
            industry_idx: (B,) - 行业索引
        """
        B, T, D = features.shape
        
        # 特征标准化 (需要reshape为 B*T, D)
        features_flat = features.view(B * T, D)
        features_norm = self.feature_norm(features_flat)
        features_norm = features_norm.view(B, T, D)
        
        # 输入投影
        x = self.input_proj(features_norm)  # (B, 5, lstm_hidden)
        
        # LSTM编码
        lstm_out, _ = self.lstm(x)  # (B, 5, lstm_hidden*2)
        
        # 残差连接
        residual = self.residual_proj(x)  # (B, 5, lstm_out_dim)
        lstm_out = lstm_out + residual
        
        # 注意力加权
        attn_weights = self.attention(lstm_out)  # (B, 5, 1)
        attn_weights = F.softmax(attn_weights, dim=1)  # (B, 5, 1)
        
        # 加权求和
        context = torch.sum(lstm_out * attn_weights, dim=1)  # (B, lstm_hidden*2)
        
        # 获取行业嵌入
        industry_emb = self.industry_embedding(industry_idx)  # (B, industry_dim)
        
        # 融合LSTM输出和行业嵌入
        fused = torch.cat([context, industry_emb], dim=-1)  # (B, lstm_out_dim + industry_dim)
        
        # 分类
        logits = self.classifier(fused).squeeze(-1)  # (B,)
        
        return torch.sigmoid(logits)


# ============== 训练函数 ==============
def train_epoch(model, loader, optimizer, criterion, device, label_smoothing=0.1):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(loader, desc="Training", leave=False):
        features = batch['features'].to(device)
        industry_idx = batch['industry_idx'].to(device)
        labels = batch['label'].to(device)
        
        # Label Smoothing: 将标签从 {0, 1} 平滑到 {0.05, 0.95}
        smooth_labels = labels * (1 - label_smoothing) + 0.5 * label_smoothing
        
        optimizer.zero_grad()
        preds = model(features, industry_idx)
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
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            features = batch['features'].to(device)
            industry_idx = batch['industry_idx'].to(device)
            labels = batch['label'].to(device)
            
            preds = model(features, industry_idx)
            loss = criterion(preds, labels)
            
            total_loss += loss.item() * len(labels)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    auc = roc_auc_score(all_labels, all_preds)
    return avg_loss, auc, all_preds


def predict(model, loader, dataset, device):
    model.eval()
    all_preds = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting"):
            features = batch['features'].to(device)
            industry_idx = batch['industry_idx'].to(device)
            preds = model(features, industry_idx)
            all_preds.extend(preds.cpu().numpy())
    
    return dataset.stk_dates, all_preds


# ============== 主函数 ==============
def main():
    # 加载数据
    train_df, val_df, test_df, relation_df = load_data()
    
    # 获取所有唯一股票
    all_stocks = set()
    for df in [train_df, val_df, test_df]:
        stocks = df['Stk_date'].apply(extract_stock_id).unique()
        all_stocks.update(stocks)
    all_stocks = sorted(list(all_stocks))
    print(f"Total unique stocks: {len(all_stocks)}")
    
    # 构建行业映射
    print("\nBuilding industry mapping...")
    stock_to_industry, num_industries = build_industry_mapping(relation_df, all_stocks)
    print(f"Number of industries: {num_industries}")
    
    # 创建数据集
    print("\nCreating datasets...")
    train_dataset = StockDataset(train_df, stock_to_industry, has_label=True)
    val_dataset = StockDataset(val_df, stock_to_industry, has_label=True)
    test_dataset = StockDataset(test_df, stock_to_industry, has_label=False)
    
    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    # 创建模型
    print("Creating model...")
    model = LSTMModel(config, num_industries).to(config.device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 损失函数和优化器
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config.lr, 
        weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,  # 增大patience，让模型有更多时间学习
        min_lr=1e-6
    )
    
    # 训练
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50)
    
    best_val_auc = 0
    patience_counter = 0
    
    for epoch in range(config.epochs):
        train_loss, train_auc = train_epoch(model, train_loader, optimizer, criterion, config.device)
        val_loss, val_auc, _ = evaluate(model, val_loader, criterion, config.device)
        scheduler.step(val_auc)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:02d}/{config.epochs} | "
              f"Train Loss: {train_loss:.4f}, AUC: {train_auc:.4f} | "
              f"Val Loss: {val_loss:.4f}, AUC: {val_auc:.4f} | "
              f"LR: {current_lr:.2e}")
        
        # Early stopping
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
            }, 'best_model_lstm.pt')
            print(f"  -> New best model saved! (AUC: {val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # 加载最佳模型
    print("\n" + "="*50)
    print("Loading best model for prediction...")
    checkpoint = torch.load('best_model_lstm.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best validation AUC: {checkpoint['val_auc']:.4f}")
    
    # 生成测试集预测
    print("\nGenerating predictions on test set...")
    stk_dates, predictions = predict(model, test_loader, test_dataset, config.device)
    
    # 生成提交文件
    submission = pd.DataFrame({
        'Stk_date': stk_dates,
        '涨跌t+1': predictions
    })
    submission.to_csv('submission_lstm.csv', index=False)
    print(f"\nSubmission saved to submission_lstm.csv ({len(submission)} rows)")
    print(f"Prediction range: [{min(predictions):.4f}, {max(predictions):.4f}]")
    print(f"Mean prediction: {np.mean(predictions):.4f}")
    
    print("\n" + "="*50)
    print("Done!")
    print("="*50)


if __name__ == '__main__':
    main()
