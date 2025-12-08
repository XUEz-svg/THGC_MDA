import pandas as pd
import numpy as np

def process_m1a_disease_prediction(prob_file, m1a_file, output_file, disease_index=4465, disease_doid=4465, disease_name="Carcinoma, Renal Cell"):
    """
    处理m1A疾病预测概率数据并保存为CSV文件
    
    参数:
    prob_file: 预测概率文件路径
    m1a_file: m1A信息文件路径
    output_file: 输出文件路径
    disease_index: 疾病索引
    disease_doid: 疾病DOID
    disease_name: 疾病名称
    """
    
    try:
        # 1. 读取预测概率文件
        print("正在读取预测概率文件...")
        # 读取CSV文件，没有表头，全部作为数据
        prob_data = pd.read_csv(prob_file, header=None)
        
        # 提取第12列作为m1A与目标疾病的预测概率
        disease_probs = prob_data.iloc[:, 11].values
        print(f"成功读取 {len(disease_probs)} 个m1A的预测概率")
        
        # 2. 读取m1A信息文件 - 修复分隔符问题
        print("正在读取m1A信息文件...")
        
        # 首先检查文件的实际分隔符
        with open(m1a_file, 'r') as f:
            first_line = f.readline()
            print(f"文件第一行: {first_line}")
            
            # 尝试不同的分隔符
            if '\t' in first_line:
                sep = '\t'
                print("检测到制表符分隔")
            elif ',' in first_line:
                sep = ','
                print("检测到逗号分隔")
            else:
                sep = None
                print("无法确定分隔符，尝试自动检测")
        
        # 读取文件
        m1a_info = pd.read_csv(m1a_file, sep=sep)
        
        # 打印列名以检查
        print(f"m1A信息文件的列名: {list(m1a_info.columns)}")
        print(f"m1A信息文件形状: {m1a_info.shape}")
        
        # 检查文件是否包含足够的行
        if len(m1a_info) < len(disease_probs):
            print(f"警告: m1A信息文件只有 {len(m1a_info)} 行，但概率文件有 {len(disease_probs)} 个概率")
            # 只处理有信息的行
            min_length = min(len(m1a_info), len(disease_probs))
            disease_probs = disease_probs[:min_length]
            m1a_info = m1a_info.iloc[:min_length]
        elif len(m1a_info) > len(disease_probs):
            print(f"警告: m1A信息文件有 {len(m1a_info)} 行，但概率文件只有 {len(disease_probs)} 个概率")
            m1a_info = m1a_info.iloc[:len(disease_probs)]
        
        print(f"成功读取 {len(m1a_info)} 个m1A的信息")
        
        # 3. 检查基因列是否存在
        gene_column = None
        possible_gene_columns = ['gene', 'gene_symbol', 'Gene', 'Gene_Symbol', '基因', '基因Symbol']
        
        for col in possible_gene_columns:
            if col in m1a_info.columns:
                gene_column = col
                print(f"找到基因列: {gene_column}")
                break
        
        if gene_column is None:
            print("警告: 未找到基因信息列，将使用'-'作为默认值")
            gene_column = 'gene'  # 即使不存在，我们也会在后续处理中使用默认值
        
        # 4. 创建结果DataFrame
        results = []
        for i, (prob, m1a_row) in enumerate(zip(disease_probs, m1a_info.iterrows())):
            _, row_data = m1a_row
            m1a_id = row_data['id'] if 'id' in m1a_info.columns else i + 1
            
            # 获取基因Symbol
            if gene_column in m1a_info.columns and pd.notna(row_data[gene_column]) and row_data[gene_column] != '':
                gene_symbol = row_data[gene_column]
            else:
                gene_symbol = '-'
            
            results.append({
                '排名': i + 1,  # 临时排名，后面会重新排序
                'm1A索引': m1a_id,
                '基因Symbol': gene_symbol,
                '预测概率': prob,
                '疾病索引': disease_index,
                'DOID': disease_doid,
                '疾病名称': disease_name
            })
        
        # 5. 转换为DataFrame并按概率降序排序
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('预测概率', ascending=False)
        results_df['排名'] = range(1, len(results_df) + 1)
        
        # 重新排列列的顺序
        results_df = results_df[['排名', 'm1A索引', '基因Symbol', '预测概率', '疾病索引', 'DOID', '疾病名称']]
        
        # 6. 保存结果为CSV文件
        results_df.to_csv(output_file, index=False, encoding='utf-8-sig')  # 使用utf-8-sig确保Excel能正确显示中文
        print(f"结果已保存到: {output_file}")
        print(f"共处理 {len(results_df)} 个m1A-疾病关系预测")
        
        # 7. 显示前10个结果
        print("\n前10个预测结果:")
        print(results_df.head(10).to_string(index=False))
        
        # 8. 统计基因Symbol的分布
        gene_counts = results_df['基因Symbol'].value_counts()
        print(f"\n基因Symbol分布:")
        print(f"有基因Symbol的m1A数量: {len(results_df[results_df['基因Symbol'] != '-'])}")
        print(f"无基因Symbol的m1A数量: {len(results_df[results_df['基因Symbol'] == '-'])}")
        if len(gene_counts) > 1:  # 除了'-'之外还有其他基因
            print(f"最常见的基因Symbol:")
            print(gene_counts.head(10))
        
        return results_df
        
    except FileNotFoundError as e:
        print(f"文件未找到: {e}")
        return None
    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        import traceback
        print(traceback.format_exc())
        return None

# 使用示例
if __name__ == "__main__":
    # 文件路径 - 请根据实际情况修改
    prob_file_path = "Case Analysis\m1a_disease_prediction_probabilities.csv"
    m1a_file_path = "data\m1a.csv"  # 如果可用
    output_file_path = "Case Analysis\m1a_disease_predictions_ranked.csv"
    disease_index = 4465
    disease_doid = 4465
    disease_name = "Carcinoma, Renal Cell"
    
    results = process_m1a_disease_prediction(
        prob_file_path, 
        m1a_file_path, 
        output_file_path,
        disease_index,
        disease_doid,
        disease_name
    )
    
    if results is not None:
        print("\n处理完成！")
        # 修复统计信息部分 - 使用中文列名
        print(f"\n统计信息:")
        print(f"最高概率: {results['预测概率'].max():.6f}")
        print(f"最低概率: {results['预测概率'].min():.6f}")
        print(f"平均概率: {results['预测概率'].mean():.6f}")
        print(f"中位数概率: {results['预测概率'].median():.6f}")