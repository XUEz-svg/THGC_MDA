import numpy as np
import pandas as pd

# 读取三个csv文件
csv_file_1 = 'D:\THGC_MDA\data\m1A_SequenceSimilarity.csv'  # 第一个CSV文件的路径 疾病用DOSE
csv_file_2 = 'D:\THGC_MDA\data\m1A_jaccard.csv'  # 第二个CSV文件的路径  疾病用dis_jaccard

# 使用pandas读取csv文件
data1 = pd.read_csv(csv_file_1, header=None)  # 不将第一行作为列名
data2 = pd.read_csv(csv_file_2, header=None)

# 将数据转换为numpy数组以便进行计算
arr1 = data1.to_numpy()
arr2 = data2.to_numpy()


# 确保二个矩阵的形状相同

# 计算每个对应元素的平均值
average_arr = (arr1 + arr2) / 2

# 将结果转回DataFrame
average_df = pd.DataFrame(average_arr)

# 保存为新的csv文件
output_file = 'D:\THGC_MDA\data\m1A_mean.csv' #疾病是dis_mean
average_df.to_csv(output_file, header=False, index=False)

print(f"计算完成，平均值已经保存为 '{output_file}'")

