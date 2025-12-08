# =========================  优化5折交叉验证GCN模型  =========================
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             accuracy_score, recall_score, precision_score,
                             precision_recall_curve, roc_curve, matthews_corrcoef, confusion_matrix)
from sklearn.decomposition import PCA
from sklearn.metrics import auc
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import random
import time
import os
import math
import warnings
warnings.filterwarnings("ignore")

# matplotlib配置
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False  

# -------------------------  1. 5折交叉验证的平衡数据准备  -------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
set_seed(42)

def create_kfold_balanced_dataset(m1adis, n_splits=5):
    """
    为5折交叉验证创建1:1平衡的数据集
    """
    # 获取所有正样本坐标
    pos_coords = np.argwhere(m1adis == 1)
    neg_coords = np.argwhere(m1adis == 0)
    
    print(f"[数据统计] 正样本: {len(pos_coords)}, 负样本: {len(neg_coords)}")
    
    # 随机采样与正样本数量相同的负样本
    sampled_neg_idx = np.random.choice(len(neg_coords), size=len(pos_coords), replace=False)
    sampled_neg_coords = neg_coords[sampled_neg_idx]
    
    # 合并正负样本
    all_coords = np.vstack([pos_coords, sampled_neg_coords])
    all_labels = np.hstack([np.ones(len(pos_coords)), np.zeros(len(sampled_neg_coords))])
    
    print(f"[平衡数据集] 总样本: {len(all_coords)}, 正样本: {len(pos_coords)}, 负样本: {len(sampled_neg_coords)}")
    
    return all_coords, all_labels

# -------------------------  2. 特征工程优化  -------------------------
def create_enhanced_features(m1a_sim, dis_sim, m1acirc, circdis, train_coords, test_coords):
    """创建增强的特征表示"""
    all_coords = np.vstack([train_coords, test_coords])
    train_m1a_indices = np.unique(all_coords[:, 0])
    train_dis_indices = np.unique(all_coords[:, 1])
    
    print(f"[特征节点] m1a节点: {len(train_m1a_indices)}, dis节点: {len(train_dis_indices)}")
    
    def create_enhanced_node_features(sim_matrix, circ_matrix, node_indices, name):
        # 基础相似度特征
        relevant_sim = sim_matrix[node_indices]
        
        # 图结构特征
        if circ_matrix is not None:
            if name == "m1a":
                circ_features = circ_matrix[node_indices]
            else:  # dis
                circ_features = circ_matrix[:, node_indices].T
            
            # 图拓扑特征
            degree = np.sum(circ_features, axis=1, keepdims=True)
            clustering = np.mean(circ_features, axis=1, keepdims=True)
            
            # 组合特征
            combined_features = np.hstack([
                relevant_sim,
                circ_features,
                degree,
                clustering,
                np.mean(relevant_sim, axis=1, keepdims=True),
                np.std(relevant_sim, axis=1, keepdims=True),
                np.max(relevant_sim, axis=1, keepdims=True),
                np.min(relevant_sim, axis=1, keepdims=True),
                np.percentile(relevant_sim, 25, axis=1, keepdims=True),
                np.percentile(relevant_sim, 75, axis=1, keepdims=True)
            ])
        else:
            combined_features = np.hstack([
                relevant_sim,
                np.mean(relevant_sim, axis=1, keepdims=True),
                np.std(relevant_sim, axis=1, keepdims=True),
                np.max(relevant_sim, axis=1, keepdims=True),
                np.min(relevant_sim, axis=1, keepdims=True)
            ])
        
        # 标准化
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(combined_features)
        
        # PCA降维到更合适的维度
        n_components = min(64, features_scaled.shape[1])
        pca = PCA(n_components=n_components, random_state=42)
        features_pca = pca.fit_transform(features_scaled)
        
        print(f"[增强{name}特征] 原始维度: {combined_features.shape[1]}, "
              f"降维后: {features_pca.shape}, 解释方差: {pca.explained_variance_ratio_.sum():.3f}")
        
        return features_pca, scaler, pca
    
    # 创建增强特征
    m1a_features, m1a_scaler, m1a_pca = create_enhanced_node_features(m1a_sim, m1acirc, train_m1a_indices, "m1a")
    dis_features, dis_scaler, dis_pca = create_enhanced_node_features(dis_sim, circdis, train_dis_indices, "dis")
    
    # 构建对齐的邻接矩阵
    M1, M2 = build_aligned_adjacency(m1acirc, circdis, m1a_sim, dis_sim, 
                                   train_m1a_indices, train_dis_indices)
    
    # 创建节点索引映射
    m1a_index_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(train_m1a_indices)}
    dis_index_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(train_dis_indices)}
    
    # 更新坐标到新的索引系统
    def update_coordinates(coords, m1a_mapping, dis_mapping):
        new_coords = []
        for i, j in coords:
            if i in m1a_mapping and j in dis_mapping:
                new_i = m1a_mapping[i]
                new_j = dis_mapping[j]
                new_coords.append((new_i, new_j))
        return np.array(new_coords)
    
    train_coords_updated = update_coordinates(train_coords, m1a_index_mapping, dis_index_mapping)
    test_coords_updated = update_coordinates(test_coords, m1a_index_mapping, dis_index_mapping)
    
    print(f"[坐标更新] 训练坐标: {len(train_coords_updated)}, 测试坐标: {len(test_coords_updated)}")
    
    return (torch.tensor(m1a_features, dtype=torch.float32),
            torch.tensor(dis_features, dtype=torch.float32),
            torch.tensor(M1, dtype=torch.float32),
            torch.tensor(M2, dtype=torch.float32),
            train_coords_updated, test_coords_updated,
            train_m1a_indices, train_dis_indices,
            m1a_index_mapping, dis_index_mapping,
            m1a_scaler, dis_scaler, m1a_pca, dis_pca)

def create_full_prediction_features(m1a_sim, dis_sim, m1acirc, circdis, m1a_scaler, dis_scaler, m1a_pca, dis_pca):
    """
    为完整预测创建特征（使用所有节点）
    """
    print(f"[完整预测特征] 创建所有节点的特征...")
    
    def create_full_node_features(sim_matrix, circ_matrix, scaler, pca, name):
        # 基础相似度特征
        relevant_sim = sim_matrix
        
        # 图结构特征
        if circ_matrix is not None:
            if name == "m1a":
                circ_features = circ_matrix
            else:  # dis
                circ_features = circ_matrix.T
            
            # 图拓扑特征
            degree = np.sum(circ_features, axis=1, keepdims=True)
            clustering = np.mean(circ_features, axis=1, keepdims=True)
            
            # 组合特征
            combined_features = np.hstack([
                relevant_sim,
                circ_features,
                degree,
                clustering,
                np.mean(relevant_sim, axis=1, keepdims=True),
                np.std(relevant_sim, axis=1, keepdims=True),
                np.max(relevant_sim, axis=1, keepdims=True),
                np.min(relevant_sim, axis=1, keepdims=True),
                np.percentile(relevant_sim, 25, axis=1, keepdims=True),
                np.percentile(relevant_sim, 75, axis=1, keepdims=True)
            ])
        else:
            combined_features = np.hstack([
                relevant_sim,
                np.mean(relevant_sim, axis=1, keepdims=True),
                np.std(relevant_sim, axis=1, keepdims=True),
                np.max(relevant_sim, axis=1, keepdims=True),
                np.min(relevant_sim, axis=1, keepdims=True)
            ])
        
        # 使用训练时的scaler和pca
        features_scaled = scaler.transform(combined_features)
        features_pca = pca.transform(features_scaled)
        
        print(f"[完整{name}特征] 形状: {features_pca.shape}")
        return features_pca
    
    # 创建完整特征
    m1a_features = create_full_node_features(m1a_sim, m1acirc, m1a_scaler, m1a_pca, "m1a")
    dis_features = create_full_node_features(dis_sim, circdis, dis_scaler, dis_pca, "dis")
    
    # 构建完整的邻接矩阵
    M1_full, M2_full = build_full_aligned_adjacency(m1acirc, circdis, m1a_sim, dis_sim)
    
    return (torch.tensor(m1a_features, dtype=torch.float32),
            torch.tensor(dis_features, dtype=torch.float32),
            torch.tensor(M1_full, dtype=torch.float32),
            torch.tensor(M2_full, dtype=torch.float32))

def build_aligned_adjacency(m1acirc, circdis, m1a_sim, dis_sim, m1a_indices, dis_indices):
    """构建维度对齐的邻接矩阵"""
    # 只使用相关节点的数据
    m1acirc_relevant = m1acirc[m1a_indices]
    circdis_relevant = circdis[:, dis_indices]
    m1a_sim_relevant = m1a_sim[np.ix_(m1a_indices, m1a_indices)]
    dis_sim_relevant = dis_sim[np.ix_(dis_indices, dis_indices)]
    
    # 构建m1a邻接矩阵
    M1_path1 = np.dot(m1acirc_relevant, m1acirc_relevant.T)
    temp_path = np.dot(m1acirc_relevant, circdis_relevant)
    M1_path2 = np.dot(temp_path, temp_path.T)
    
    M1_combined = 0.6 * M1_path1 + 0.3 * M1_path2 + 0.1 * m1a_sim_relevant
    M1 = M1_combined.astype(np.float32)
    
    # 构建dis邻接矩阵
    M2_path1 = np.dot(circdis_relevant.T, circdis_relevant)
    temp_path2 = np.dot(circdis_relevant.T, m1acirc_relevant.T)
    M2_path2 = np.dot(temp_path2, temp_path2.T)
    
    M2_combined = 0.6 * M2_path1 + 0.3 * M2_path2 + 0.1 * dis_sim_relevant
    M2 = M2_combined.astype(np.float32)
    
    # 对称化和归一化
    M1 = (M1 + M1.T) / 2
    M2 = (M2 + M2.T) / 2
    
    row_sum_m1a = M1.sum(axis=1, keepdims=True)
    row_sum_m1a[row_sum_m1a == 0] = 1e-8
    M1 = M1 / row_sum_m1a
    
    row_sum_dis = M2.sum(axis=1, keepdims=True)
    row_sum_dis[row_sum_dis == 0] = 1e-8
    M2 = M2 / row_sum_dis
    
    print(f"[对齐邻接矩阵] M1形状: {M1.shape}, M2形状: {M2.shape}")
    return M1, M2

def build_full_aligned_adjacency(m1acirc, circdis, m1a_sim, dis_sim):
    """为完整预测构建邻接矩阵"""
    # 构建m1a邻接矩阵
    M1_path1 = np.dot(m1acirc, m1acirc.T)
    temp_path = np.dot(m1acirc, circdis)
    M1_path2 = np.dot(temp_path, temp_path.T)
    
    M1_combined = 0.6 * M1_path1 + 0.3 * M1_path2 + 0.1 * m1a_sim
    M1 = M1_combined.astype(np.float32)
    
    # 构建dis邻接矩阵
    M2_path1 = np.dot(circdis.T, circdis)
    temp_path2 = np.dot(circdis.T, m1acirc.T)
    M2_path2 = np.dot(temp_path2, temp_path2.T)
    
    M2_combined = 0.6 * M2_path1 + 0.3 * M2_path2 + 0.1 * dis_sim
    M2 = M2_combined.astype(np.float32)
    
    # 对称化和归一化
    M1 = (M1 + M1.T) / 2
    M2 = (M2 + M2.T) / 2
    
    row_sum_m1a = M1.sum(axis=1, keepdims=True)
    row_sum_m1a[row_sum_m1a == 0] = 1e-8
    M1 = M1 / row_sum_m1a
    
    row_sum_dis = M2.sum(axis=1, keepdims=True)
    row_sum_dis[row_sum_dis == 0] = 1e-8
    M2 = M2 / row_sum_dis
    
    print(f"[完整邻接矩阵] M1形状: {M1.shape}, M2形状: {M2.shape}")
    return M1, M2

# -------------------------  3. 修复的优化模型架构  -------------------------
class FocalLoss(nn.Module):
    """Focal Loss用于处理难易样本不平衡"""
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss

class FixedEnhancedGCN(nn.Module):
    """修复的增强版GCN模型"""
    def __init__(self, m1a_input_dim, dis_input_dim, hidden_dim=256, output_dim=128):
        super(FixedEnhancedGCN, self).__init__()
        
        # 更深的GCN编码器
        self.gcn_m1a = nn.Sequential(
            nn.Linear(m1a_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Tanh()
        )
        
        self.gcn_dis = nn.Sequential(
            nn.Linear(dis_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Tanh()
        )
        
        # 简化的注意力机制 - 移除有问题的交叉注意力
        self.m1a_attention = nn.MultiheadAttention(output_dim, num_heads=4, dropout=0.1)
        self.dis_attention = nn.MultiheadAttention(output_dim, num_heads=4, dropout=0.1)
        
        # 残差连接
        self.m1a_residual = nn.Linear(output_dim, output_dim)
        self.dis_residual = nn.Linear(output_dim, output_dim)
        
        # 交互网络 - 使用更稳定的设计
        self.interaction = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(output_dim, output_dim // 2),
            nn.LayerNorm(output_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(output_dim // 2, output_dim // 4),
            nn.LeakyReLU(0.2)
        )
        
        # 预测头
        self.predictor = nn.Sequential(
            nn.Linear(output_dim // 4, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, m1a_feat, dis_feat, adj_m1a, adj_dis):
        # GCN编码
        m1a_emb = self.gcn_m1a(torch.matmul(adj_m1a, m1a_feat))
        dis_emb = self.gcn_dis(torch.matmul(adj_dis, dis_feat))
        
        # 自注意力 + 残差 - 修复维度问题
        m1a_emb_reshaped = m1a_emb.unsqueeze(1)  # [3618, 1, 128]
        m1a_attn, _ = self.m1a_attention(m1a_emb_reshaped, m1a_emb_reshaped, m1a_emb_reshaped)
        m1a_attn = m1a_attn.squeeze(1) + self.m1a_residual(m1a_emb)
        
        dis_emb_reshaped = dis_emb.unsqueeze(1)  # [116, 1, 128]
        dis_attn, _ = self.dis_attention(dis_emb_reshaped, dis_emb_reshaped, dis_emb_reshaped)
        dis_attn = dis_attn.squeeze(1) + self.dis_residual(dis_emb)
        
        # 特征交互 - 使用稳定的外积方法
        m1a_expanded = m1a_attn.unsqueeze(1)  # [3618, 1, 128]
        dis_expanded = dis_attn.unsqueeze(0)  # [1, 116, 128]
        
        # 广播机制创建交互特征
        m1a_broadcast = m1a_expanded.expand(-1, dis_attn.size(0), -1)  # [3618, 116, 128]
        dis_broadcast = dis_expanded.expand(m1a_attn.size(0), -1, -1)  # [3618, 116, 128]
        
        interaction_feat = torch.cat([m1a_broadcast, dis_broadcast], dim=2)  # [3618, 116, 256]
        
        # 交互处理
        batch_size, seq_len, feat_dim = interaction_feat.shape
        interaction_flat = interaction_feat.view(-1, feat_dim)
        interacted = self.interaction(interaction_flat).view(batch_size, seq_len, -1)
        
        # 预测
        scores = self.predictor(interacted).squeeze(2)
        
        return scores

# -------------------------  4. 优化训练策略  -------------------------
def create_advanced_optimizer(model, lr=0.001):
    """创建高级优化器"""
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.named_parameters() 
                      if not any(nd in n for nd in no_decay)],
            'weight_decay': 1e-4
        },
        {
            'params': [p for n, p in model.named_parameters() 
                      if any(nd in n for nd in no_decay)],
            'weight_decay': 0.0
        }
    ]
    
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=lr, eps=1e-8)
    return optimizer

def create_advanced_scheduler(optimizer, epochs, warmup_ratio=0.1):
    """创建带热身的调度器"""
    num_warmup_steps = int(epochs * warmup_ratio)
    
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, epochs - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def find_optimal_threshold(y_true, y_scores):
    """寻找最优阈值"""
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    optimal_idx = np.argmax(f1_scores[:-1])  # 去掉最后一个元素，因为thresholds比precision短1
    return thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

def calculate_comprehensive_metrics(y_true, y_scores, y_pred):
    """计算全面的评估指标"""
    return {
        'auc': roc_auc_score(y_true, y_scores),
        'aupr': average_precision_score(y_true, y_scores),
        'f1': f1_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'mcc': matthews_corrcoef(y_true, y_pred),
        'gmean': calculate_gmean(y_true, y_pred),
        'acc': accuracy_score(y_true, y_pred),
        'scores': y_scores.copy(),
        'labels': y_true.copy()
    }

# -------------------------  5. 修复的5折交叉验证训练流程  -------------------------
def fixed_advanced_kfold_training(m1acirc, circdis, m1adis, m1a_sim, dis_sim, epochs=200, lr=0.0008, n_splits=5):
    """修复的高级5折交叉验证训练流程"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[修复版5折交叉验证] 设备: {device}, 轮次: {epochs}, 学习率: {lr}, 折数: {n_splits}")
    
    # 1. 创建1:1平衡数据集
    print("\n" + "="*60)
    print("步骤1: 创建1:1平衡数据集")
    print("="*60)
    
    all_coords, all_labels = create_kfold_balanced_dataset(m1adis)
    
    # 2. 初始化5折交叉验证
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # 存储每一折的指标
    fold_metrics = {
        'auc': [], 'aupr': [], 'f1': [], 'recall': [], 'precision': [],
        'mcc': [], 'gmean': [], 'acc': [], 'optimal_threshold': []
    }
    
    # 新增：保存最佳模型相关信息
    best_fold_auc = 0.0
    best_model_state = None
    best_fold_info = None
    
    # 3. 进行5折交叉验证
    for fold, (train_idx, test_idx) in enumerate(kf.split(all_coords, all_labels)):
        print(f"\n" + "="*60)
        print(f"Fold {fold+1}/{n_splits} - 修复版训练开始")
        print("="*60)
        
        # 获取当前折的训练和测试数据
        train_coords = all_coords[train_idx]
        test_coords = all_coords[test_idx]
        train_labels = all_labels[train_idx]
        test_labels = all_labels[test_idx]
        
        print(f"[Fold {fold+1}] 训练集: {len(train_coords)} (正{int(train_labels.sum())}), "
              f"测试集: {len(test_coords)} (正{int(test_labels.sum())})")
        
        # 4. 构建增强的特征和邻接矩阵
        (m1a_feat, dis_feat, adj_m1a, adj_dis, 
         train_coords_updated, test_coords_updated, 
         train_m1a_indices, train_dis_indices,
         m1a_index_mapping, dis_index_mapping,
         m1a_scaler, dis_scaler, m1a_pca, dis_pca) = create_enhanced_features(
            m1a_sim, dis_sim, m1acirc, circdis, train_coords, test_coords)
        
        # 5. 数据转移到设备
        m1a_feat = m1a_feat.to(device)
        dis_feat = dis_feat.to(device)
        adj_m1a = adj_m1a.to(device)
        adj_dis = adj_dis.to(device)
        
        # 6. 创建新的标签矩阵（基于更新后的坐标系统）
        score_matrix_shape = (len(train_m1a_indices), len(train_dis_indices))
        full_labels = torch.full(score_matrix_shape, -1.0, dtype=torch.float32)  # -1表示未知
        
        for (i, j), label in zip(train_coords_updated, train_labels):
            full_labels[i, j] = label
        for (i, j), label in zip(test_coords_updated, test_labels):
            full_labels[i, j] = label
        
        full_labels = full_labels.to(device)
        
        # 创建新的掩码矩阵（基于更新后的坐标系统）
        train_mask_new = torch.zeros_like(full_labels, dtype=torch.bool)
        test_mask_new = torch.zeros_like(full_labels, dtype=torch.bool)
        
        for (i, j) in train_coords_updated:
            train_mask_new[i, j] = True
        for (i, j) in test_coords_updated:
            test_mask_new[i, j] = True
        
        # 7. 初始化修复的模型
        model = FixedEnhancedGCN(
            m1a_input_dim=m1a_feat.shape[1],
            dis_input_dim=dis_feat.shape[1],
            hidden_dim=256,
            output_dim=128
        ).to(device)
        
        # 8. 优化器和损失函数
        optimizer = create_advanced_optimizer(model, lr=lr)
        scheduler = create_advanced_scheduler(optimizer, epochs)
        
        # 组合损失函数
        bce_loss = nn.BCELoss()
        focal_loss = FocalLoss(gamma=2, alpha=0.25)
        
        def combined_loss(pred, target):
            bce = bce_loss(pred, target)
            focal = focal_loss(pred, target)
            return 0.7 * bce + 0.3 * focal
        
        print(f"[Fold {fold+1} 模型] 修复架构: 隐藏层256, 输出层128, 组合损失(BCE+Focal)")
        print(f"[Fold {fold+1} 矩阵形状] m1a_feat: {m1a_feat.shape}, dis_feat: {dis_feat.shape}")
        print(f"[Fold {fold+1} 矩阵形状] adj_m1a: {adj_m1a.shape}, adj_dis: {adj_dis.shape}")
        
        # 9. 训练循环
        best_metrics = None
        patience_counter = 0
        max_patience = 30
        
        fold_start_time = time.time()
        
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            
            # 前向传播
            score_matrix = model(m1a_feat, dis_feat, adj_m1a, adj_dis)
            
            # 只计算训练集的损失
            train_scores = score_matrix[train_mask_new]
            train_labels_tensor = full_labels[train_mask_new]
            
            # 使用组合损失
            loss = combined_loss(train_scores, train_labels_tensor)
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            # 验证
            if (epoch + 1) % 20 == 0 or epoch == epochs - 1:
                model.eval()
                with torch.no_grad():
                    test_scores = score_matrix[test_mask_new].cpu().numpy()
                    test_labels_np = full_labels[test_mask_new].cpu().numpy()
                    
                    # 动态阈值调整
                    optimal_threshold = find_optimal_threshold(test_labels_np, test_scores)
                    test_preds = (test_scores > optimal_threshold).astype(int)
                    
                    # 计算全面指标
                    current_metrics = calculate_comprehensive_metrics(test_labels_np, test_scores, test_preds)
                    current_metrics['optimal_threshold'] = optimal_threshold
                    
                    current_lr = optimizer.param_groups[0]['lr']
                    print(f"Fold {fold+1} | Epoch {epoch+1:3d} | LR: {current_lr:.6f} | Loss: {loss.item():.4f} | "
                          f"AUC: {current_metrics['auc']:.4f} | AUPR: {current_metrics['aupr']:.4f} | F1: {current_metrics['f1']:.4f} | "
                          f"Threshold: {optimal_threshold:.3f}")
                    
                    # 更新最佳结果
                    if best_metrics is None or current_metrics['auc'] > best_metrics['auc']:
                        best_metrics = current_metrics.copy()
                        patience_counter = 0
                        
                        # 保存最佳模型（基于AUC）
                        if current_metrics['auc'] > best_fold_auc:
                            best_fold_auc = current_metrics['auc']
                            best_model_state = model.state_dict().copy()
                            best_fold_info = {
                                'fold': fold + 1,
                                'm1a_input_dim': m1a_feat.shape[1],
                                'dis_input_dim': dis_feat.shape[1],
                                'm1a_scaler': m1a_scaler,
                                'dis_scaler': dis_scaler,
                                'm1a_pca': m1a_pca,
                                'dis_pca': dis_pca,
                                'm1a_indices': train_m1a_indices,
                                'dis_indices': train_dis_indices,
                                'm1a_index_mapping': m1a_index_mapping,
                                'dis_index_mapping': dis_index_mapping
                            }
                            print(f"[新最佳模型] Fold {fold+1}, AUC: {current_metrics['auc']:.4f}")
                    
                    else:
                        patience_counter += 1
                    
                    if patience_counter >= max_patience:
                        print(f"[Fold {fold+1} 早停] 最佳AUC: {best_metrics['auc']:.4f}")
                        break
        
        # 10. 保存当前折的最佳指标
        for key in fold_metrics:
            if key in best_metrics:
                fold_metrics[key].append(best_metrics[key])
        
        # 11. 绘制当前折的ROC和PR曲线
        plot_fixed_fold_curves(best_metrics['labels'], best_metrics['scores'], 
                              best_metrics['optimal_threshold'], fold+1)
        
        fold_time = (time.time() - fold_start_time) / 60
        print(f"\n[Fold {fold+1} 完成] 最佳F1: {best_metrics['f1']:.4f} | "
              f"最佳阈值: {best_metrics['optimal_threshold']:.3f} | 耗时: {fold_time:.2f}分钟")
    
    # 12. 输出5折交叉验证的最终结果
    print_fixed_kfold_results(fold_metrics)
    
    # 13. 保存最佳模型
    if best_model_state is not None:
        model_save_path = "best_gcn_model.pth"
        torch.save({
            'model_state_dict': best_model_state,
            'fold_info': best_fold_info,
            'metrics': {
                'best_auc': best_fold_auc,
                'fold_metrics': fold_metrics
            }
        }, model_save_path)
        print(f"\n[最佳模型保存] AUC最高的模型已保存至: {model_save_path}")
        print(f"[最佳模型信息] Fold {best_fold_info['fold']}, AUC: {best_fold_auc:.4f}")
    
    return fold_metrics, best_model_state, best_fold_info

# -------------------------  6. 新增：关系预测功能  -------------------------
def predict_full_relationship_matrix(m1acirc, circdis, m1adis, m1a_sim, dis_sim, 
                                   model_state, fold_info, threshold=0.5):
    """
    使用训练好的最佳模型进行完整关系预测
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[关系预测] 开始使用最佳模型进行完整预测...")
    
    # 1. 创建完整预测特征
    m1a_feat_full, dis_feat_full, adj_m1a_full, adj_dis_full = create_full_prediction_features(
        m1a_sim, dis_sim, m1acirc, circdis, 
        fold_info['m1a_scaler'], fold_info['dis_scaler'], 
        fold_info['m1a_pca'], fold_info['dis_pca']
    )
    
    # 2. 初始化模型
    model = FixedEnhancedGCN(
        m1a_input_dim=fold_info['m1a_input_dim'],
        dis_input_dim=fold_info['dis_input_dim'],
        hidden_dim=256,
        output_dim=128
    ).to(device)
    
    # 3. 加载模型权重
    model.load_state_dict(model_state)
    model.eval()
    
    print(f"[预测模型] 模型加载完成，输入维度: m1a={fold_info['m1a_input_dim']}, dis={fold_info['dis_input_dim']}")
    
    # 4. 转移到设备
    m1a_feat_full = m1a_feat_full.to(device)
    dis_feat_full = dis_feat_full.to(device)
    adj_m1a_full = adj_m1a_full.to(device)
    adj_dis_full = adj_dis_full.to(device)
    
    # 5. 进行预测
    with torch.no_grad():
        print("[关系预测] 正在进行完整矩阵预测...")
        prediction_matrix = model(m1a_feat_full, dis_feat_full, adj_m1a_full, adj_dis_full)
        prediction_matrix_np = prediction_matrix.cpu().numpy()
    
    print(f"[预测完成] 预测矩阵形状: {prediction_matrix_np.shape}")
    
    # 6. 应用阈值得到二元预测
    binary_prediction = (prediction_matrix_np > threshold).astype(int)
    
    # 7. 保存预测结果
    save_prediction_results(prediction_matrix_np, binary_prediction, threshold)
    
    return prediction_matrix_np, binary_prediction

def save_prediction_results(prediction_matrix, binary_matrix, threshold):
    """保存预测结果"""
    save_dir = "prediction_results"
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存概率预测矩阵
    np.savetxt(os.path.join(save_dir, "m1a_disease_prediction_probabilities.csv"), 
               prediction_matrix, delimiter=",", fmt="%.6f")
    
    # 保存二元预测矩阵
    np.savetxt(os.path.join(save_dir, "m1a_disease_binary_predictions.csv"), 
               binary_matrix, delimiter=",", fmt="%d")
    
    # 保存预测统计信息
    total_predictions = prediction_matrix.size
    high_prob_predictions = (prediction_matrix > 0.7).sum()
    medium_prob_predictions = ((prediction_matrix > 0.3) & (prediction_matrix <= 0.7)).sum()
    positive_predictions = binary_matrix.sum()
    
    stats = f"""预测结果统计信息:
- 总预测对数量: {total_predictions}
- 高概率预测 (>0.7): {high_prob_predictions} ({high_prob_predictions/total_predictions*100:.2f}%)
- 中概率预测 (0.3-0.7): {medium_prob_predictions} ({medium_prob_predictions/total_predictions*100:.2f}%)
- 低概率预测 (<=0.3): {total_predictions - high_prob_predictions - medium_prob_predictions} ({(total_predictions - high_prob_predictions - medium_prob_predictions)/total_predictions*100:.2f}%)
- 阳性预测 (阈值={threshold}): {positive_predictions} ({positive_predictions/total_predictions*100:.2f}%)
- 预测矩阵形状: {prediction_matrix.shape}
- 保存时间: {time.strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    with open(os.path.join(save_dir, "prediction_statistics.txt"), "w") as f:
        f.write(stats)
    
    print(f"[结果保存] 预测结果已保存至 {save_dir} 目录")
    print(stats)

# -------------------------  7. 修复的可视化函数  -------------------------
def calculate_gmean(y_true, y_pred):
    """计算几何平均数"""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    return np.sqrt(sensitivity * specificity)
# =========================  全局累积变量  =========================#
FOLD_FPR_TPR = []          # [(fpr, tpr), ...]
FOLD_REC_PRE = []          # [(recall, precision), ...]
FOLD_Y_TRUE  = []          # [y_true_fold1, ...]
FOLD_Y_SCORE = []          # [y_score_fold1, ...]
def plot_fixed_fold_curves(y_true, y_score, optimal_threshold, fold_num,
                           save_dir="fixed_kfold_plots"):
    os.makedirs(save_dir, exist_ok=True)

    # ---- 1. 当前折数据先存起来 ----
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)

    FOLD_FPR_TPR.append((fpr, tpr))
    FOLD_REC_PRE.append((recall[::-1], precision[::-1]))  # recall 升序
    FOLD_Y_TRUE.append(y_true)
    FOLD_Y_SCORE.append(y_score)

    # ---- 2. 画图（单折） ----
    if not hasattr(plot_fixed_fold_curves, 'fig'):
        plot_fixed_fold_curves.fig, plot_fixed_fold_curves.axes = plt.subplots(1, 2, figsize=(14, 6))
    ax_roc, ax_pr = plot_fixed_fold_curves.axes
    colors = plt.cm.get_cmap('Set1', 5)
    color = colors(fold_num - 1)
    auc_val = roc_auc_score(y_true, y_score)
    aupr_val = average_precision_score(y_true, y_score)
    ax_roc.plot(fpr, tpr, lw=2.5, color=color, alpha=0.8,
                label=f'Fold {fold_num}  (AUC = {auc_val:.4f})')
    ax_pr.plot(recall, precision, lw=2.5, color=color, alpha=0.8,
               label=f'Fold {fold_num}  (AUPR = {aupr_val:.4f})')

    # ---- 3. 第 5 折：用 **全局容器** 算均值 ----
    if fold_num == 5:
        base_fpr = np.linspace(0, 1, 1000)
        base_rec = np.linspace(0, 1, 1000)

        interp_tpr = [np.interp(base_fpr, f, t) for f, t in FOLD_FPR_TPR]
        mean_tpr = np.mean(interp_tpr, axis=0)

        interp_prec = [np.interp(base_rec, r, p) for r, p in FOLD_REC_PRE]
        mean_prec = np.mean(interp_prec, axis=0)

        # 用 roc_auc_score 报数（与控制台一致）
        mean_auc = np.mean([roc_auc_score(y, s) for y, s in zip(FOLD_Y_TRUE, FOLD_Y_SCORE)])
        mean_aupr = np.mean([average_precision_score(y, s) for y, s in zip(FOLD_Y_TRUE, FOLD_Y_SCORE)])

        ax_roc.plot(base_fpr, mean_tpr, color='magenta', lw=2.5,
                    label=f'Mean  (AUC = {mean_auc:.4f})', linestyle='--')
        ax_pr.plot(base_rec, mean_prec, color='magenta', lw=2.5,
                   label=f'Mean  (AUPR = {mean_aupr:.4f})', linestyle='--')

        ax_roc.set(xlabel='False Positive Rate', ylabel='True Positive Rate', title='AUC Curves')
        ax_pr.set(xlabel='Recall', ylabel='Precision', title='AUPR Curves')
        ax_roc.legend(loc='lower right')
        ax_pr.legend(loc='lower left')
        plt.tight_layout()
        save_path = os.path.join(save_dir, "5Fold_ROC_PR_MeanShade.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[5折合图] ROC & PR（含均值）已保存至: {save_path}")

        # 可选：清空容器，防止下次再跑脚本时复用
        FOLD_FPR_TPR.clear()
        FOLD_REC_PRE.clear()
        FOLD_Y_TRUE.clear()
        FOLD_Y_SCORE.clear()
        del plot_fixed_fold_curves.fig, plot_fixed_fold_curves.axes


def print_fixed_kfold_results(fold_metrics):
    """输出修复的5折交叉验证结果"""
    print(f"\n" + "="*80)
    print("修复版5折交叉验证最终结果")
    print("="*80)
    
    for metric, values in fold_metrics.items():
        if metric == 'optimal_threshold':
            continue
        mean_val = np.mean(values)
        std_val = np.std(values)
        print(f"{metric.upper():12s} | 均值: {mean_val:.4f} | 标准差: {std_val:.4f} | 各折: {[round(v, 4) for v in values]}")
    
    # 输出阈值信息
    threshold_mean = np.mean(fold_metrics['optimal_threshold'])
    threshold_std = np.std(fold_metrics['optimal_threshold'])
    print(f"{'THRESHOLD':12s} | 均值: {threshold_mean:.4f} | 标准差: {threshold_std:.4f} | 各折: {[round(v, 4) for v in fold_metrics['optimal_threshold']]}")
    
    # 计算平均指标
    avg_f1 = np.mean(fold_metrics['f1'])
    avg_auc = np.mean(fold_metrics['auc'])
    avg_aupr = np.mean(fold_metrics['aupr'])
    avg_recall = np.mean(fold_metrics['recall'])
    avg_precision = np.mean(fold_metrics['precision'])
    
    print(f"\n[平均指标] F1: {avg_f1:.4f} | AUC: {avg_auc:.4f} | AUPR: {avg_aupr:.4f} | "
          f"Recall: {avg_recall:.4f} | Precision: {avg_precision:.4f}")
    
    # 绘制修复的平均性能图
    plot_fixed_average_performance(fold_metrics)

def plot_fixed_average_performance(fold_metrics, save_dir="fixed_kfold_plots"):
    """绘制修复的平均性能图"""
    os.makedirs(save_dir, exist_ok=True)
    
    metrics_names = ['AUC', 'AUPR', 'F1', 'Recall', 'Precision', 'MCC', 'G-Mean']
    metrics_values = [
        fold_metrics['auc'],
        fold_metrics['aupr'], 
        fold_metrics['f1'],
        fold_metrics['recall'],
        fold_metrics['precision'],
        fold_metrics['mcc'],
        fold_metrics['gmean']
    ]
    
    # 计算均值和标准差
    means = [np.mean(values) for values in metrics_values]
    stds = [np.std(values) for values in metrics_values]
    
    # 创建性能比较图
    plt.figure(figsize=(12, 7))
    x_pos = np.arange(len(metrics_names))
    
    colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6', '#1ABC9C', '#34495E']
    
    bars = plt.bar(x_pos, means, yerr=stds, align='center', alpha=0.7, capsize=10,
            color=colors, error_kw={'elinewidth': 2, 'capthick': 2})
    
    plt.ylabel('Score', fontsize=12)
    plt.title('Fixed 5-Fold Cross Validation Performance', fontsize=14, fontweight='bold')
    plt.xticks(x_pos, metrics_names, fontsize=11)
    plt.ylim(0, 1)
    plt.grid(axis='y', alpha=0.3)
    
    # 在柱状图上添加数值标签
    for i, (mean, std, bar) in enumerate(zip(means, stds, bars)):
        height = bar.get_height()
        plt.text(i, height + 0.02, f'{mean:.4f}±{std:.4f}', 
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "Fixed_Average_Performance.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"[修复平均性能图] 已保存至: {save_path}")

def load_data():
    """加载数据"""
    try:
        m1acirc = pd.read_csv(r'data\m1A_circ_A.csv', header=None).values.astype(np.float32)
        circdis = pd.read_csv(r'data\circ_dis_A0.csv', header=None).values.astype(np.float32)
        m1adis = pd.read_csv(r'data\DOID_4465.csv', header=None).values.astype(np.float32)
        m1a_sim = pd.read_csv(r'data\m1a_mean.csv', header=None).values.astype(np.float32)
        dis_sim = pd.read_csv(r'data\dis_mean.csv', header=None).values.astype(np.float32)
        
        m1acirc = MinMaxScaler(feature_range=(0,1)).fit_transform(m1acirc)
        circdis = MinMaxScaler(feature_range=(0,1)).fit_transform(circdis)
        m1a_sim = MinMaxScaler(feature_range=(0,1)).fit_transform(m1a_sim)
        dis_sim = MinMaxScaler(feature_range=(0,1)).fit_transform(dis_sim)
        
        print("[数据加载] 所有文件加载成功")
        return m1acirc, circdis, m1adis, m1a_sim, dis_sim
    except FileNotFoundError as e:
        print(f"[错误] 数据文件未找到：{e}")
        exit()

# -------------------------  主程序  -------------------------
if __name__ == "__main__":
    print("===== 修复版优化5折交叉验证GCN模型开始运行 =====")
    start_time = time.time()
    
    # 加载数据
    m1acirc, circdis, m1adis, m1a_sim, dis_sim = load_data()
    
    total_samples = m1adis.size
    positive_samples = (m1adis == 1).sum()
    positive_ratio = positive_samples / total_samples * 100
    
    print(f"\n[原始数据概览] 总样本: {total_samples}, 正样本: {positive_samples} ({positive_ratio:.2f}%)")
    
    # 修复的5折交叉验证训练
    final_metrics, best_model_state, best_fold_info = fixed_advanced_kfold_training(
        m1acirc, circdis, m1adis, m1a_sim, dis_sim,
        epochs=300,  # 训练轮次
        lr=0.001,   # 学习率
        n_splits=5
    ) 
    
    # 新增：使用最佳模型进行完整关系预测
    if best_model_state is not None and best_fold_info is not None:
        print(f"\n" + "="*60)
        print("开始使用最佳模型进行完整关系预测")
        print("="*60)
        
        # 使用平均阈值或自定义阈值
        avg_threshold = np.mean(final_metrics['optimal_threshold'])
        print(f"[预测参数] 使用阈值: {avg_threshold:.4f} (5折平均最优阈值)")
        
        # 进行完整关系预测
        prediction_matrix, binary_matrix = predict_full_relationship_matrix(
            m1acirc, circdis, m1adis, m1a_sim, dis_sim,
            best_model_state, best_fold_info, threshold=avg_threshold
        )
        
        print(f"[关系预测完成] 获得完整m1A-疾病关系预测矩阵")
        print(f"   - 概率矩阵形状: {prediction_matrix.shape}")
        print(f"   - 二元矩阵形状: {binary_matrix.shape}")
        print(f"   - 阳性预测数量: {binary_matrix.sum()}")
        print(f"   - 预测结果已保存至 prediction_results 目录")
    
    # 运行总结
    total_time = (time.time() - start_time) / 60
    
    print(f"\n" + "="*60)
    print("最终结果总结")
    print("="*60)
    print(f"总耗时: {total_time:.2f}分钟")
    print(f"平均F1: {np.mean(final_metrics['f1']):.4f} ± {np.std(final_metrics['f1']):.4f}")
    print(f"平均AUC: {np.mean(final_metrics['auc']):.4f} ± {np.std(final_metrics['auc']):.4f}")
    print(f"平均AUPR: {np.mean(final_metrics['aupr']):.4f} ± {np.std(final_metrics['aupr']):.4f}")
    print(f"平均召回率: {np.mean(final_metrics['recall']):.4f} ± {np.std(final_metrics['recall']):.4f}")
    print(f"平均精确率: {np.mean(final_metrics['precision']):.4f} ± {np.std(final_metrics['precision']):.4f}")
    print(f"平均MCC: {np.mean(final_metrics['mcc']):.4f} ± {np.std(final_metrics['mcc']):.4f}")
    print(f"平均G-Mean: {np.mean(final_metrics['gmean']):.4f} ± {np.std(final_metrics['gmean']):.4f}")
    print(f"平均ACC: {np.mean(final_metrics['acc']):.4f} ± {np.std(final_metrics['acc']):.4f}")
    print(f"平均最优阈值: {np.mean(final_metrics['optimal_threshold']):.4f} ± {np.std(final_metrics['optimal_threshold']):.4f}")
    
    if best_model_state is not None:
        print(f"\n[最佳模型信息]")
        print(f"   - 来自Fold: {best_fold_info['fold']}")
        print(f"   - 最佳AUC: {np.max(final_metrics['auc']):.4f}")
        print(f"   - 模型已保存: best_gcn_model.pth")
    
    print(f"\n===== 修复版5折交叉验证训练完成 =====")
    print(f"可视化结果保存至: ./fixed_kfold_plots/")
    print(f"预测结果保存至: ./prediction_results/")