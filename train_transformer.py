"""
股票涨跌预测模型：Transformer + Cross-Attention版本
架构：
1. 时序Transformer：处理5个时间步的特征
2. Cross-Attention：建模股票之间的关系（同行关系、共同分析师、共同股东）
3. 输出：涨跌概率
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
from collections import defaultdict
import pickle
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
    hidden_dim = 128
    num_heads = 4
    num_layers = 2
    dropout = 0.3
    max_neighbors = 10  # Cross-Attention时最多考虑的邻居数
    
    # 训练参数
    batch_size = 512  # 因为需要采样邻居，batch稍小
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

def extract_date(stk_date):
    """从Stk_date提取日期"""
    return stk_date.split('_')[1]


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


def build_stock_neighbors(relation_df, cache_path=None):
    """
    构建股票邻居字典（基于三种关系：同行关系、共同分析师、共同股东）
    支持缓存，避免重复构建
    返回: {stock_id: [neighbor_ids]}
    """
    if cache_path is None:
        cache_path = os.path.join(config.data_dir, 'stock_neighbors_cache.pkl')
    
    # 尝试加载缓存
    if os.path.exists(cache_path):
        print(f"Loading neighbors from cache: {cache_path}")
        with open(cache_path, 'rb') as f:
            neighbors = pickle.load(f)
        print(f"Loaded {len(neighbors)} stocks with neighbors")
        return neighbors
    
    # 构建邻居关系
    neighbors = defaultdict(set)
    
    # 统计关系类型
    relation_types = relation_df['relation'].value_counts()
    print(f"Relation types:\n{relation_types}")
    
    # 使用所有关系类型
    for _, row in tqdm(relation_df.iterrows(), desc="Building neighbors", total=len(relation_df)):
        s1, s2 = row['Stk_enc1'], row['Stk_enc2']
        neighbors[s1].add(s2)
        neighbors[s2].add(s1)
    
    # 转换为列表
    neighbors = {k: list(v) for k, v in neighbors.items()}
    
    # 保存缓存
    print(f"Saving neighbors to cache: {cache_path}")
    with open(cache_path, 'wb') as f:
        pickle.dump(neighbors, f)
    
    return neighbors


# ============== 数据集类 ==============
class StockDataset(Dataset):
    def __init__(self, df, has_label=True):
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
        N = len(df)
        self.features = np.zeros((N, 5, 128), dtype=np.float32)
        
        for t in range(5):
            self.features[:, t, :127] = static_data
            self.features[:, t, 127] = seq_data[:, t]
        
        self.features = torch.tensor(self.features, dtype=torch.float32)
        
        # 标签
        if has_label:
            self.labels = torch.tensor(df['t+1'].values, dtype=torch.float32)
        
        # 存储stk_date和stock_id
        self.stk_dates = df['Stk_date'].values
        self.stock_ids = df['Stk_date'].apply(extract_stock_id).values
    
    def __len__(self):
        return len(self.stk_dates)
    
    def __getitem__(self, idx):
        item = {
            'features': self.features[idx],
            'stock_id': self.stock_ids[idx],
            'idx': idx
        }
        if self.has_label:
            item['label'] = self.labels[idx]
        return item


class NeighborSampler:
    """
    邻居采样器：预计算邻居索引，加速训练
    """
    def __init__(self, dataset, stock_neighbors, max_neighbors):
        self.dataset = dataset
        self.stock_neighbors = stock_neighbors
        self.max_neighbors = max_neighbors
        self.features = dataset.features  # 直接引用特征张量
        
        # 构建stock_id到样本索引的映射
        self.stock_to_indices = defaultdict(list)
        for i, sid in enumerate(dataset.stock_ids):
            self.stock_to_indices[sid].append(i)
        
        # 预计算每个样本的邻居索引（加速训练）
        print("Precomputing neighbor indices...")
        N = len(dataset)
        self.neighbor_indices = torch.zeros(N, max_neighbors, dtype=torch.long)
        self.neighbor_mask = torch.ones(N, max_neighbors, dtype=torch.bool)  # True=无效
        
        for i, sid in enumerate(tqdm(dataset.stock_ids, desc="Building neighbor index")):
            neighbors = stock_neighbors.get(sid, [])
            if len(neighbors) == 0:
                continue
            
            # 收集有效邻居的样本索引
            valid_indices = []
            for nsid in neighbors:
                if nsid in self.stock_to_indices:
                    # 取该邻居股票的第一个样本索引
                    valid_indices.append(self.stock_to_indices[nsid][0])
                if len(valid_indices) >= max_neighbors:
                    break
            
            # 填充
            for j, idx in enumerate(valid_indices):
                self.neighbor_indices[i, j] = idx
                self.neighbor_mask[i, j] = False
    
    def sample_neighbors(self, stock_ids, batch_indices):
        """
        快速获取邻居特征（使用预计算的索引）
        """
        indices = torch.tensor(batch_indices, dtype=torch.long)
        
        # 直接索引获取邻居
        neighbor_idx = self.neighbor_indices[indices]  # (B, K)
        mask = self.neighbor_mask[indices]  # (B, K)
        
        # 批量获取邻居特征
        B, K = neighbor_idx.shape
        neighbor_idx_flat = neighbor_idx.view(-1)  # (B*K,)
        neighbor_features = self.features[neighbor_idx_flat]  # (B*K, 5, 128)
        neighbor_features = neighbor_features.view(B, K, 5, 128)
        
        return neighbor_features, mask


def collate_fn(batch):
    """自定义batch整理函数"""
    result = {
        'features': torch.stack([b['features'] for b in batch]),
        'stock_ids': [b['stock_id'] for b in batch],
        'indices': [b['idx'] for b in batch],
    }
    if 'label' in batch[0]:
        result['label'] = torch.stack([b['label'] for b in batch])
    return result


# ============== Transformer + Cross-Attention模型 ==============
class StockTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 特征标准化
        self.feature_norm = nn.BatchNorm1d(config.input_dim)
        
        # 位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, config.seq_len, config.hidden_dim) * 0.02)
        
        # 输入投影
        self.input_proj = nn.Linear(config.input_dim, config.hidden_dim)
        
        # 时序Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True
        )
        self.time_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        
        # Cross-Attention（当前股票关注邻居股票）
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True
        )
        self.cross_norm = nn.LayerNorm(config.hidden_dim)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1)
        )
    
    def encode_sequence(self, features):
        """
        编码时序特征
        features: (B, 5, 128)
        返回: (B, hidden_dim)
        """
        B, T, D = features.shape
        
        # 处理NaN
        features = torch.nan_to_num(features, nan=0.0)
        
        # 特征标准化
        features_flat = features.view(B * T, D)
        features_norm = self.feature_norm(features_flat)
        features_norm = features_norm.view(B, T, D)
        
        # 输入投影 + 位置编码
        x = self.input_proj(features_norm) + self.pos_embedding
        
        # Transformer编码
        x = self.time_encoder(x)  # (B, 5, hidden_dim)
        
        # 取最后时间点的表示
        return x[:, -1, :]  # (B, hidden_dim)
    
    def forward(self, features, neighbor_features=None, neighbor_mask=None):
        """
        Args:
            features: (B, 5, 128) - 当前股票特征
            neighbor_features: (B, K, 5, 128) - 邻居股票特征
            neighbor_mask: (B, K) - True表示无效邻居
        """
        B = features.shape[0]
        
        # 编码当前股票
        stock_emb = self.encode_sequence(features)  # (B, hidden_dim)
        
        # 如果有邻居，进行Cross-Attention
        if neighbor_features is not None and neighbor_mask is not None:
            K = neighbor_features.shape[1]
            
            # 检查是否有有效邻居（至少一个False）
            has_valid_neighbor = (~neighbor_mask).any(dim=1)  # (B,)
            
            if has_valid_neighbor.any():
                # 编码所有邻居
                neighbor_flat = neighbor_features.view(B * K, 5, 128)
                neighbor_emb = self.encode_sequence(neighbor_flat)  # (B*K, hidden_dim)
                neighbor_emb = neighbor_emb.view(B, K, -1)  # (B, K, hidden_dim)
                
                # 对于没有有效邻居的样本，设置一个假邻居（避免全mask导致NaN）
                # 将全True的行设为全False（使用自己的embedding作为邻居）
                safe_mask = neighbor_mask.clone()
                no_neighbor_rows = neighbor_mask.all(dim=1)
                if no_neighbor_rows.any():
                    safe_mask[no_neighbor_rows, 0] = False
                    # 用自己的embedding填充
                    neighbor_emb[no_neighbor_rows, 0] = stock_emb[no_neighbor_rows]
                
                # Cross-Attention: 当前股票(query)关注邻居(key, value)
                query = stock_emb.unsqueeze(1)  # (B, 1, hidden_dim)
                
                attn_out, _ = self.cross_attn(
                    query, neighbor_emb, neighbor_emb,
                    key_padding_mask=safe_mask
                )
                attn_out = attn_out.squeeze(1)  # (B, hidden_dim)
                
                # 残差连接
                stock_emb = self.cross_norm(stock_emb + attn_out)
        
        # 处理可能的NaN
        stock_emb = torch.nan_to_num(stock_emb, nan=0.0)
        
        # 分类
        logits = self.classifier(stock_emb).squeeze(-1)
        # clamp防止数值溢出
        probs = torch.sigmoid(logits)
        probs = torch.nan_to_num(probs, nan=0.5)  # NaN替换为0.5
        return probs.clamp(1e-7, 1 - 1e-7)


# ============== 训练函数 ==============
def train_epoch(model, loader, sampler, optimizer, criterion, device, label_smoothing=0.1):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(loader, desc="Training", leave=False):
        features = batch['features'].to(device)
        labels = batch['label'].to(device)
        stock_ids = batch['stock_ids']
        indices = batch['indices']
        
        # 采样邻居
        neighbor_features, neighbor_mask = sampler.sample_neighbors(stock_ids, indices)
        neighbor_features = neighbor_features.to(device)
        neighbor_mask = neighbor_mask.to(device)
        
        # Label Smoothing
        smooth_labels = labels * (1 - label_smoothing) + 0.5 * label_smoothing
        
        optimizer.zero_grad()
        preds = model(features, neighbor_features, neighbor_mask)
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


def evaluate(model, loader, sampler, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            stock_ids = batch['stock_ids']
            indices = batch['indices']
            
            # 采样邻居
            neighbor_features, neighbor_mask = sampler.sample_neighbors(stock_ids, indices)
            neighbor_features = neighbor_features.to(device)
            neighbor_mask = neighbor_mask.to(device)
            
            preds = model(features, neighbor_features, neighbor_mask)
            loss = criterion(preds, labels)
            
            total_loss += loss.item() * len(labels)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    auc = roc_auc_score(all_labels, all_preds)
    return avg_loss, auc, all_preds


def predict(model, loader, sampler, dataset, device):
    model.eval()
    all_preds = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting"):
            features = batch['features'].to(device)
            stock_ids = batch['stock_ids']
            indices = batch['indices']
            
            # 采样邻居
            neighbor_features, neighbor_mask = sampler.sample_neighbors(stock_ids, indices)
            neighbor_features = neighbor_features.to(device)
            neighbor_mask = neighbor_mask.to(device)
            
            preds = model(features, neighbor_features, neighbor_mask)
            all_preds.extend(preds.cpu().numpy())
    
    return dataset.stk_dates, all_preds


# ============== 主函数 ==============
def main():
    # 加载数据
    train_df, val_df, test_df, relation_df = load_data()
    
    # 构建邻居关系
    print("\nBuilding stock neighbors...")
    stock_neighbors = build_stock_neighbors(relation_df)
    num_stocks_with_neighbors = sum(1 for v in stock_neighbors.values() if len(v) > 0)
    print(f"Stocks with neighbors: {num_stocks_with_neighbors}")
    
    # 创建数据集
    print("\nCreating datasets...")
    train_dataset = StockDataset(train_df, has_label=True)
    val_dataset = StockDataset(val_df, has_label=True)
    test_dataset = StockDataset(test_df, has_label=False)
    
    # 创建邻居采样器
    train_sampler = NeighborSampler(train_dataset, stock_neighbors, config.max_neighbors)
    val_sampler = NeighborSampler(val_dataset, stock_neighbors, config.max_neighbors)
    test_sampler = NeighborSampler(test_dataset, stock_neighbors, config.max_neighbors)
    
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
    print("\nCreating model...")
    model = StockTransformer(config).to(config.device)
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
        patience=5,
        min_lr=1e-6
    )
    
    # 训练
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50)
    
    best_val_auc = 0
    patience_counter = 0
    
    for epoch in range(config.epochs):
        train_loss, train_auc = train_epoch(
            model, train_loader, train_sampler, optimizer, criterion, config.device
        )
        val_loss, val_auc, _ = evaluate(
            model, val_loader, val_sampler, criterion, config.device
        )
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
            }, 'best_model_transformer.pt')
            print(f"  -> New best model saved! (AUC: {val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # 加载最佳模型
    print("\n" + "="*50)
    print("Loading best model for prediction...")
    checkpoint = torch.load('best_model_transformer.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Best validation AUC: {checkpoint['val_auc']:.4f}")
    
    # 生成测试集预测
    print("\nGenerating predictions on test set...")
    stk_dates, predictions = predict(model, test_loader, test_sampler, test_dataset, config.device)
    
    # 生成提交文件
    submission = pd.DataFrame({
        'Stk_date': stk_dates,
        '涨跌t+1': predictions
    })
    submission.to_csv('submission_transformer.csv', index=False)
    print(f"\nSubmission saved to submission_transformer.csv ({len(submission)} rows)")
    print(f"Prediction range: [{min(predictions):.4f}, {max(predictions):.4f}]")
    print(f"Mean prediction: {np.mean(predictions):.4f}")
    
    print("\n" + "="*50)
    print("Done!")
    print("="*50)


if __name__ == '__main__':
    main()
