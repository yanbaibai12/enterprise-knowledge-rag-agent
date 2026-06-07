import shutil
import os
import sys

# 删除旧的qdrant_data文件夹
old_path = "./qdrant_data"
new_path = "./qdrant_data_new"

try:
    if os.path.exists(old_path):
        print(f"尝试删除 {old_path}...")
        shutil.rmtree(old_path, ignore_errors=True)
        print("删除完成")
    else:
        print(f"{old_path} 不存在")
except Exception as e:
    print(f"删除失败: {e}")

# 确保新路径存在
if not os.path.exists(new_path):
    os.makedirs(new_path)
    print(f"创建新目录: {new_path}")
else:
    print(f"{new_path} 已存在")