import os

def read_classes(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f.readlines() if line.strip()]
    except UnicodeDecodeError:
        with open(file_path, 'r', encoding='gbk') as f:
            return [line.strip() for line in f.readlines() if line.strip()]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

def main():
    # ================= 配置区 =================
    old_classes_file = os.path.join(PROJECT_DIR, 'archive', 'backup', 'labals', 'classes.txt')
    new_classes_file = os.path.join(PROJECT_DIR, 'data', 'labels', 'train', 'classes.txt')
    input_labels_dir = os.path.join(PROJECT_DIR, 'archive', 'raw_new', 'label')
    output_labels_dir = os.path.join(PROJECT_DIR, 'output', 'converted_labels')
    
    alias_mapping = {
        "斜嘴钳": "斜口钳"
    }
    # ==========================================

    if not os.path.exists(output_labels_dir):
        os.makedirs(output_labels_dir)

    try:
        old_classes = read_classes(old_classes_file)
        new_classes = read_classes(new_classes_file)
    except FileNotFoundError as e:
        print(f"错误: 找不到文件 {e.filename}，请检查路径。")
        return

    new_class_dict = {name: idx for idx, name in enumerate(new_classes)}
    id_mapping = {}
    for old_id, old_name in enumerate(old_classes):
        target_name = alias_mapping.get(old_name, old_name)
        if target_name in new_class_dict:
            id_mapping[old_id] = new_class_dict[target_name]

    print(f"✅ 成功生成 ID 映射关系: {id_mapping}")
    print("-" * 50)

    processed_count = 0
    skipped_count = 0
    skipped_files = []

    for filename in os.listdir(input_labels_dir):
        if not filename.endswith('.txt'):
            continue

        if filename in ['classes.txt', 'old_classes.txt']:
            continue

        input_path = os.path.join(input_labels_dir, filename)
        output_path = os.path.join(output_labels_dir, filename)

        try:
            with open(input_path, 'r', encoding='utf-8') as fin:
                lines = fin.readlines()
        except UnicodeDecodeError:
            with open(input_path, 'r', encoding='gbk') as fin:
                lines = fin.readlines()

        if not lines:
            continue

        skip_file = False
        new_lines = []

        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue

            old_id_str = parts[0]

            if not old_id_str.isdigit():
                new_lines.append(line)
                continue

            old_id = int(old_id_str)

            if old_id in id_mapping:
                new_id = id_mapping[old_id]
                new_line = f"{new_id} " + " ".join(parts[1:]) + "\n"
                new_lines.append(new_line)
            else:
                skip_file = True
                skipped_files.append((filename, old_id))
                break

        if skip_file:
            skipped_count += 1
            continue

        with open(output_path, 'w', encoding='utf-8') as fout:
            fout.writelines(new_lines)

        processed_count += 1

    print("-" * 50)
    print(f"🎉 转换完成！")
    print(f"   成功转换: {processed_count} 个标签文件")
    print(f"   跳过丢弃: {skipped_count} 个标签文件（含未知类别ID）")
    if skipped_files:
        print(f"   跳过的文件及未知ID:")
        for fname, uid in skipped_files:
            old_name = old_classes[uid] if uid < len(old_classes) else "?"
            print(f"     - {fname}  (旧类别ID={uid}, 名称='{old_name}' 不在25类中)")

if __name__ == '__main__':
    main()