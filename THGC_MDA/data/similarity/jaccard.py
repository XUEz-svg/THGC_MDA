import pandas as pd
import numpy as np

# 加载关联矩阵
def load_association_matrix(file_path):
    return pd.read_csv(file_path, header=None).values

# 计算Jaccard相似性
def jaccard_similarity_matrix(association_matrix):
    num_m1a = association_matrix.shape[0]
    jaccard_matrix = np.zeros((num_m1a, num_m1a))
    
    for i in range(num_m1a):
        for j in range(num_m1a):
            if i == j:
                jaccard_matrix[i, j] = 1.0  # 对角线上的值为1
            else:
                intersection = np.sum(association_matrix[i] & association_matrix[j])
                union = np.sum(association_matrix[i] | association_matrix[j])
                if union == 0:
                    jaccard_matrix[i, j] = 0.0  # 避免除以零
                else:
                    jaccard_matrix[i, j] = intersection / union
    
    return jaccard_matrix

# 保存为CSV文件
def save_to_csv(matrix, file_path):
    pd.DataFrame(matrix).to_csv(file_path, header=None, index=None)

# 主程序
if __name__ == "__main__":
    # 加载关联矩阵
    association_matrix = load_association_matrix('D:\THGC_MDA\data\A082n.csv')
    association_matrix=association_matrix.T  #计算m1a时把这句话删掉即可
    # 计算Jaccard相似性矩阵
    jaccard_matrix = jaccard_similarity_matrix(association_matrix)
    
    # 保存结果为CSV文件
    save_to_csv(jaccard_matrix, 'D:\THGC_MDA\data\dis_jaccard.csv')
    
    print("Jaccard相似性矩阵已保存为CSV文件。")