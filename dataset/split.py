import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os


def split_dataset(file_path, train_size=0.7, val_size=0.15, test_size=0.15,
                  random_state=42, delimiter='\t'):
    """
    将包含smiles和description的TXT文件划分为训练集、验证集和测试集
    保持原始TXT格式，不转换为CSV

    参数:
        file_path: TXT文件路径
        train_size: 训练集比例
        val_size: 验证集比例
        test_size: 测试集比例
        random_state: 随机种子（确保可复现）
        delimiter: 字段分隔符（默认制表符，可改为','等）
    """
    # 检查比例合法性
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("训练集+验证集+测试集比例必须为1.0")

    # 读取TXT文件（保留原始格式特征）
    try:
        # 读取表头
        with open(file_path, 'r', encoding='utf-16') as f:
            header = f.readline().strip()  # 保存表头

        # 用pandas读取数据部分（便于处理）
        df = pd.read_csv(
            file_path,
            sep=delimiter,
            header=0,  # 第一行为表头
            encoding='utf-16'
        )
        print(f"成功读取数据：共 {len(df)} 条记录")
    except Exception as e:
        print(f"读取文件失败：{str(e)}")
        return

    # 检查必要列
    required = ['SMILES', 'Description']
    missing = [col for col in required if col not in df.columns]
    if missing:
        print(f"错误：缺少必要列 {missing}")
        return

    # 去重
    df = df.drop_duplicates()
    print(f"去重后剩余：{len(df)} 条记录")

    # 划分数据集
    train_df, temp_df = train_test_split(
        df,
        test_size=val_size + test_size,
        random_state=random_state
    )
    val_ratio = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1 - val_ratio,
        random_state=random_state
    )

    # 输出划分信息
    print(f"训练集：{len(train_df)} 条 ({train_size * 100:.1f}%)")
    print(f"验证集：{len(val_df)} 条 ({val_size * 100:.1f}%)")
    print(f"测试集：{len(test_df)} 条 ({test_size * 100:.1f}%)")

    # 创建输出目录
    output_dir = "/home/chenjian/Projects/text_molecule_model/dataset/molecule_text_translation/10w"

    # 保存为TXT格式（保持原始分隔符和格式）
    def save_as_txt(dataframe, save_path):
        with open(save_path, 'w', encoding='utf-8') as f:
            # 写入表头
            f.write(f"{header}\n")
            # 写入数据行（使用原始分隔符）
            for _, row in dataframe.iterrows():
                line = delimiter.join([str(row[col]) for col in dataframe.columns])
                f.write(f"{line}\n")

    # 保存三个数据集
    save_as_txt(train_df, os.path.join(output_dir, "train_10w.txt"))
    save_as_txt(val_df, os.path.join(output_dir, "validation_10w.txt"))
    save_as_txt(test_df, os.path.join(output_dir, "test_10w.txt"))

    print(f"文件已保存至 {output_dir} 目录（保持TXT格式）")


if __name__ == "__main__":
    # 配置参数
    file_path = "/home/chenjian/Projects/text_molecule_model/dataset/molecule_text_translation/compound_pubchem.txt"  # 替换为你的文件路径
    delimiter = '\t'  # 如果是逗号分隔，改为 ','

    # 执行划分
    split_dataset(
        file_path=file_path,
        train_size=0.7,
        val_size=0.2,
        test_size=0.1,
        random_state=42,
        delimiter=delimiter
    )
