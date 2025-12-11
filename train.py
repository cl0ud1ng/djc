"""
股票涨跌预测模型：LSTM + 预计算GNN嵌入
架构：
1. 预计算：使用GNN在股票关系图上计算股票嵌入（只计算一次）
2. LSTM：处理t-4到t-0的时序涨跌特征
3. MLP：处理127维静态特征 + 预计算的股票GNN嵌入
4. 输出：涨跌概率
"""

import os
import pickle
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.nn import GCNConv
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
    lstm_hidden = 64
    lstm_layers = 2
    gnn_hidden = 128
    dropout = 0.3
    
    # 训练参数
    batch_size = 2048
    lr = 5e-4
    weight_decay = 1e-5
    epochs = 50
    patience = 10  # early stopping
    
    # 缓存控制
    use_cache = True  # 是否使用缓存

config = Config()
print(f"Using device: {config.device}")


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


def build_stock_graph(relation_df, all_stocks):
    """构建股票关系图"""
    print("Building stock graph...")
    
    # 股票ID到索引的映射
    stock_to_idx = {s: i for i, s in enumerate(all_stocks)}
    num_stocks = len(all_stocks)
    
    # 关系类型编码（动态获取，适配实际数据）
    unique_relations = relation_df['relation'].unique()
    relation_types = {rel: i for i, rel in enumerate(unique_relations)}
    print(f"Found relation types: {relation_types}")
    
    # 构建边
    edges = []
    edge_types = []
    
    for _, row in tqdm(relation_df.iterrows(), total=len(relation_df), desc="Processing relations"):
        s1, s2, rel = row['Stk_enc1'], row['Stk_enc2'], row['relation']
        if s1 in stock_to_idx and s2 in stock_to_idx:
            i, j = stock_to_idx[s1], stock_to_idx[s2]
            # 双向边
            edges.append([i, j])
            edges.append([j, i])
            edge_types.append(relation_types[rel])
            edge_types.append(relation_types[rel])
    
    if len(edges) > 0:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_type = torch.tensor(edge_types, dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.zeros(0, dtype=torch.long)
    
    print(f"Graph: {num_stocks} nodes, {edge_index.shape[1]} edges")
    
    return stock_to_idx, edge_index, edge_type


def extract_stock_id(stk_date):
    """从Stk_date提取股票ID"""
    return stk_date.rsplit('_', 1)[0]


# ============== 缓存功能 ==============
def get_cache_path(name):
    """获取缓存文件路径（与数据集同目录）"""
    return os.path.join(config.data_dir, f'{name}_cache.pkl')


def save_cache(data, name):
    """保存缓存"""
    cache_path = get_cache_path(name)
    with open(cache_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved cache: {cache_path}")


def load_cache(name):
    """加载缓存"""
    cache_path = get_cache_path(name)
    if os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        print(f"Loaded cache: {cache_path}")
        return data
    return None


# ============== 预计算GNN嵌入 ==============
class StockGNN(nn.Module):
    """用于预计算股票嵌入的GNN模型"""
    def __init__(self, num_stocks, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_stocks, hidden_dim)
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
    
    def forward(self, edge_index):
        x = self.embedding.weight
        h = self.conv1(x, edge_index)
        h = F.relu(self.norm1(h))
        h = self.conv2(h, edge_index)
        h = self.norm2(h)
        h = h + x  # 残差
        return h


def compute_stock_embeddings(num_stocks, edge_index, device, hidden_dim=128):
    """预计算股票GNN嵌入"""
    cache_name = 'stock_embeddings'
    
    if config.use_cache:
        cached = load_cache(cache_name)
        if cached is not None:
            return cached
    
    print("Computing stock GNN embeddings...")
    
    # 分批处理以避免OOM
    gnn = StockGNN(num_stocks, hidden_dim).to(device)
    edge_index = edge_index.to(device)
    
    with torch.no_grad():
        # 使用随机初始化的嵌入进行GNN传播
        stock_emb = gnn(edge_index)
    
    stock_emb = stock_emb.cpu()
    
    if config.use_cache:
        save_cache(stock_emb, cache_name)
    
    return stock_emb


# ============== 数据集类 ==============
class StockDataset(Dataset):
    def __init__(self, df, stock_to_idx, has_label=True):
        self.has_label = has_label
        
        # 提取股票ID
        stk_dates = df['Stk_date'].values
        stock_ids = np.array([extract_stock_id(s) for s in stk_dates])
        
        # 时序特征
        seq_cols = ['t-4', 't-3', 't-2', 't-1', 't-0']
        self.seq_features = torch.tensor(df[seq_cols].values, dtype=torch.float32)
        self.seq_features = torch.nan_to_num(self.seq_features, nan=0.0)
        
        # 静态特征
        static_cols = [f'feature{i}' for i in range(1, 128)]
        self.static_features = torch.tensor(df[static_cols].values, dtype=torch.float32)
        self.static_features = torch.nan_to_num(self.static_features, nan=0.0)
        
        # 股票索引（用于查询GNN嵌入）
        self.stock_indices = torch.tensor([stock_to_idx.get(s, 0) for s in stock_ids], dtype=torch.long)
        
        # 标签
        if has_label:
            self.labels = torch.tensor(df['t+1'].values, dtype=torch.float32)
        
        # 存储stk_date
        self.stk_dates = stk_dates
    
    def __len__(self):
        return len(self.stk_dates)
    
    def __getitem__(self, idx):
        item = {
            'seq': self.seq_features[idx],
            'static': self.static_features[idx],
            'stock_idx': self.stock_indices[idx],
        }
        if self.has_label:
            item['label'] = self.labels[idx]
        return item


def collate_fn(batch):
    """自定义batch整理函数"""
    result = {
        'seq': torch.stack([b['seq'] for b in batch]),
        'static': torch.stack([b['static'] for b in batch]),
        'stock_idx': torch.stack([b['stock_idx'] for b in batch]),
    }
    if 'label' in batch[0]:
        result['label'] = torch.stack([b['label'] for b in batch])
    return result


# ============== LSTM + 端到端GNN 模型 ==============
class LSTM_GNN(nn.Module):
    def __init__(self, config, num_stocks, edge_index, stock_features=None):
        super().__init__()
        self.config = config
        
        # ========== 股票GNN（端到端训练） ==========
        # 将静态特征投影为节点初始特征（而非随机嵌入）
        self.stock_feature_proj = nn.Sequential(
            nn.Linear(config.static_dim, config.gnn_hidden),
            nn.LayerNorm(config.gnn_hidden),
            nn.ReLU()
        )
        
        # 注册股票特征为buffer
        if stock_features is not None:
            self.register_buffer('stock_features', stock_features)
        else:
            self.register_buffer('stock_features', torch.zeros(num_stocks, config.static_dim))
        
        self.gnn_conv1 = GCNConv(config.gnn_hidden, config.gnn_hidden)
        self.gnn_conv2 = GCNConv(config.gnn_hidden, config.gnn_hidden)
        self.gnn_norm1 = nn.LayerNorm(config.gnn_hidden)
        self.gnn_norm2 = nn.LayerNorm(config.gnn_hidden)
        
        # 注册edge_index为buffer
        self.register_buffer('edge_index', edge_index)
        
        # ========== LSTM 处理时序特征 ==========
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=config.lstm_hidden,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=config.dropout if config.lstm_layers > 1 else 0,
            bidirectional=True
        )
        lstm_out_dim = config.lstm_hidden * 2
        
        # ========== MLP 处理静态特征 ==========
        self.static_encoder = nn.Sequential(
            nn.Linear(config.static_dim, config.gnn_hidden),
            nn.LayerNorm(config.gnn_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.gnn_hidden, config.gnn_hidden),
            nn.LayerNorm(config.gnn_hidden),
            nn.ReLU()
        )
        
        # ========== 特征融合 ==========
        # LSTM输出 + 静态特征 + 股票GNN嵌入
        fusion_dim = lstm_out_dim + config.gnn_hidden + config.gnn_hidden
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, config.gnn_hidden),
            nn.LayerNorm(config.gnn_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout)
        )
        
        # ========== 输出层 ==========
        self.classifier = nn.Sequential(
            nn.Linear(config.gnn_hidden, config.gnn_hidden // 2),
            nn.LayerNorm(config.gnn_hidden // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.gnn_hidden // 2, 1)
        )
        
        # 缓存GNN嵌入（每个epoch更新一次）
        self._cached_stock_emb = None
    
    def compute_stock_embeddings(self):
        """计算所有股票的GNN嵌入"""
        # 将静态特征投影为节点初始特征
        x = self.stock_feature_proj(self.stock_features)  # (num_stocks, gnn_hidden)
        
        # GNN消息传递
        h = self.gnn_conv1(x, self.edge_index)
        h = F.relu(self.gnn_norm1(h))
        h = F.dropout(h, p=self.config.dropout, training=self.training)
        h = self.gnn_conv2(h, self.edge_index)
        h = self.gnn_norm2(h)
        h = h + x  # 残差连接
        return h
    
    def forward(self, seq, static, stock_idx):
        """
        Args:
            seq: 时序特征 (B, 5)
            static: 静态特征 (B, 127)
            stock_idx: 股票索引 (B,)
        """
        # 计算股票GNN嵌入（端到端训练）
        all_stock_emb = self.compute_stock_embeddings()  # (num_stocks, gnn_hidden)
        stock_emb = all_stock_emb[stock_idx]  # (B, gnn_hidden)
        
        # LSTM处理时序特征
        seq_input = seq.unsqueeze(-1)  # (B, 5, 1)
        lstm_out, _ = self.lstm(seq_input)  # (B, 5, hidden*2)
        lstm_feat = lstm_out[:, -1, :]  # (B, hidden*2)
        
        # MLP处理静态特征
        static_feat = self.static_encoder(static)  # (B, gnn_hidden)
        
        # 特征融合
        combined = torch.cat([lstm_feat, static_feat, stock_emb], dim=-1)
        fused = self.fusion(combined)  # (B, gnn_hidden)
        
        # 分类
        logits = self.classifier(fused).squeeze(-1)  # (B,)
        
        return torch.sigmoid(logits)


# ============== 训练函数 ==============
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(loader, desc="Training", leave=False):
        seq = batch['seq'].to(device)
        static = batch['static'].to(device)
        stock_idx = batch['stock_idx'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        preds = model(seq, static, stock_idx)
        loss = criterion(preds, labels)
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
            seq = batch['seq'].to(device)
            static = batch['static'].to(device)
            stock_idx = batch['stock_idx'].to(device)
            labels = batch['label'].to(device)
            
            preds = model(seq, static, stock_idx)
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
            seq = batch['seq'].to(device)
            static = batch['static'].to(device)
            stock_idx = batch['stock_idx'].to(device)
            
            preds = model(seq, static, stock_idx)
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
    
    # 构建股票图
    stock_to_idx, edge_index, edge_type = build_stock_graph(relation_df, all_stocks)
    
    # 计算每个股票的平均静态特征（作为GNN节点初始特征）
    print("\nComputing stock features for GNN nodes...")
    static_cols = [f'feature{i}' for i in range(1, 128)]
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    all_df['stock_id'] = all_df['Stk_date'].apply(extract_stock_id)
    
    # 按股票分组计算平均静态特征
    stock_features_df = all_df.groupby('stock_id')[static_cols].mean()
    
    # 构建股票特征张量（按stock_to_idx顺序）
    stock_features = torch.zeros(len(all_stocks), config.static_dim)
    for stock_id, idx in stock_to_idx.items():
        if stock_id in stock_features_df.index:
            stock_features[idx] = torch.tensor(stock_features_df.loc[stock_id].values, dtype=torch.float32)
    stock_features = torch.nan_to_num(stock_features, nan=0.0)
    print(f"Stock features shape: {stock_features.shape}")
    
    # 创建数据集
    print("\nCreating datasets...")
    train_dataset = StockDataset(train_df, stock_to_idx, has_label=True)
    val_dataset = StockDataset(val_df, stock_to_idx, has_label=True)
    test_dataset = StockDataset(test_df, stock_to_idx, has_label=False)
    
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
    
    # 创建模型（GNN参与端到端训练，使用静态特征作为节点初始特征）
    print("Creating model...")
    model = LSTM_GNN(
        config, 
        num_stocks=len(all_stocks), 
        edge_index=edge_index,
        stock_features=stock_features
    ).to(config.device)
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
        mode='max',           # 监控AUC，越大越好
        factor=0.5,           # 衰减因子：lr = lr * 0.5
        patience=4,           # 连续4个epoch不提升则衰减
        min_lr=1e-6           # 最小学习率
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
        scheduler.step(val_auc)  # 根据验证AUC调整学习率
        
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
            }, 'best_model.pt')
            print(f"  -> New best model saved! (AUC: {val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # 加载最佳模型
    print("\n" + "="*50)
    print("Loading best model for prediction...")
    checkpoint = torch.load('best_model.pt')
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
    submission.to_csv('submission.csv', index=False)
    print(f"\nSubmission saved to submission.csv ({len(submission)} rows)")
    print(f"Prediction range: [{min(predictions):.4f}, {max(predictions):.4f}]")
    print(f"Mean prediction: {np.mean(predictions):.4f}")
    
    print("\n" + "="*50)
    print("Done!")
    print("="*50)


if __name__ == '__main__':
    main()
