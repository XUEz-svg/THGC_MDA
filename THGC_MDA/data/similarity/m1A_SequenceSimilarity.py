import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

csv_file = 'D:/python/DD/m1A.csv'  # 修改为文件路径
df = pd.read_csv(csv_file)

sequences = df.iloc[:, 10].values  # DNA序列在第10列(第一列在计算机中认为是第0列)

# 定义DNA字符的独热编码
nucleotides = ['A', 'C', 'G', 'T']
nucleotide_to_onehot = {nucleotide: np.array([1 if nucleotide == char 
                                              else 0 for char in nucleotides]) 
                        for nucleotide in nucleotides}

# 将DNA序列转换为独热编码
def sequence_to_onehot(sequence):
    onehot_encoded = np.array([nucleotide_to_onehot[char] for char in sequence])
    return onehot_encoded

onehot_sequences = np.array([sequence_to_onehot(seq) for seq in sequences])# 将所有DNA序列转换为独热编码矩阵

# 将独热编码矩阵展平为每行260个元素
onehot_sequences_flattened = np.array([seq.flatten() for seq in onehot_sequences])

# 将独热编码的矩阵保存为CSV文件
onehot_sequences_df = pd.DataFrame(onehot_sequences_flattened)
onehot_sequences_df.to_csv('D:/python/DD/m1A_onehotSequences.csv', index=False, header=False)

# 计算余弦相似度矩阵
similarity_matrix = cosine_similarity(onehot_sequences_flattened)
similarity_matrix_rounded = np.round(similarity_matrix, 5)#保留五位小数

# 将相似度矩阵保存为CSV文件
similarity_matrix_df = pd.DataFrame(similarity_matrix_rounded)
similarity_matrix_df.to_csv('D:/python/DD/m1A_SequenceSimilarity.csv', index=False, header=False)

print("相似度矩阵已保存到 'D:/python/DD/m1A_SequenceSimilarity.csv'")
