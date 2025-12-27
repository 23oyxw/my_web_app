#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""终极修复web_app.py的widget key问题"""

import re
from datetime import datetime


def fix_all_keys():
    with open('web_app.py', 'r', encoding='utf-8') as f:
        content = f.read()

    print("开始修复web_app.py的widget key问题...")

    # 1. 先备份原文件
    backup_name = f"web_app_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.py"
    with open(backup_name, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ 已备份原文件: {backup_name}")

    # 2. 修复所有selectbox
    selectbox_pattern = r'st\.selectbox\s*\((.*?)\)'
    selectbox_count = 0

    def fix_selectbox(match):
        nonlocal selectbox_count
        selectbox_content = match.group(1)

        # 检查是否已经有key参数
        if 'key=' in selectbox_content:
            return match.group(0)

        # 添加唯一的key
        key_name = f"selectbox_{selectbox_count:03d}"
        selectbox_count += 1

        if selectbox_content.strip().endswith(','):
            new_content = selectbox_content.rstrip() + f' key="{key_name}"'
        else:
            new_content = selectbox_content + f', key="{key_name}"'

        return f'st.selectbox({new_content})'

    content = re.sub(selectbox_pattern, fix_selectbox, content, flags=re.DOTALL)
    print(f"✅ 修复了 {selectbox_count} 个selectbox")

    # 3. 修复所有radio
    radio_pattern = r'st\.radio\s*\((.*?)\)'
    radio_count = 0

    def fix_radio(match):
        nonlocal radio_count
        radio_content = match.group(1)

        if 'key=' in radio_content:
            return match.group(0)

        key_name = f"radio_{radio_count:03d}"
        radio_count += 1

        if radio_content.strip().endswith(','):
            new_content = radio_content.rstrip() + f' key="{key_name}"'
        else:
            new_content = radio_content + f', key="{key_name}"'

        return f'st.radio({new_content})'

    content = re.sub(radio_pattern, fix_radio, content, flags=re.DOTALL)
    print(f"✅ 修复了 {radio_count} 个radio")

    # 4. 修复所有checkbox
    checkbox_pattern = r'st\.checkbox\s*\((.*?)\)'
    checkbox_count = 0

    def fix_checkbox(match):
        nonlocal checkbox_count
        checkbox_content = match.group(1)

        if 'key=' in checkbox_content:
            return match.group(0)

        key_name = f"checkbox_{checkbox_count:03d}"
        checkbox_count += 1

        if checkbox_content.strip().endswith(','):
            new_content = checkbox_content.rstrip() + f' key="{key_name}"'
        else:
            new_content = checkbox_content + f', key="{key_name}"'

        return f'st.checkbox({new_content})'

    content = re.sub(checkbox_pattern, fix_checkbox, content, flags=re.DOTALL)
    print(f"✅ 修复了 {checkbox_count} 个checkbox")

    # 5. 修复所有text_area
    textarea_pattern = r'st\.text_area\s*\((.*?)\)'
    textarea_count = 0

    def fix_textarea(match):
        nonlocal textarea_count
        textarea_content = match.group(1)

        if 'key=' in textarea_content:
            return match.group(0)

        key_name = f"textarea_{textarea_count:03d}"
        textarea_count += 1

        if textarea_content.strip().endswith(','):
            new_content = textarea_content.rstrip() + f' key="{key_name}"'
        else:
            new_content = textarea_content + f', key="{key_name}"'

        return f'st.text_area({new_content})'

    content = re.sub(textarea_pattern, fix_textarea, content, flags=re.DOTALL)
    print(f"✅ 修复了 {textarea_count} 个text_area")

    # 6. 修复所有button
    button_pattern = r'st\.button\s*\((.*?)\)'
    button_count = 0

    def fix_button(match):
        nonlocal button_count
        button_content = match.group(1)

        if 'key=' in button_content:
            return match.group(0)

        key_name = f"button_{button_count:03d}"
        button_count += 1

        if button_content.strip().endswith(','):
            new_content = button_content.rstrip() + f' key="{key_name}"'
        else:
            new_content = button_content + f', key="{key_name}"'

        return f'st.button({new_content})'

    content = re.sub(button_pattern, fix_button, content, flags=re.DOTALL)
    print(f"✅ 修复了 {button_count} 个button")

    # 7. 修复所有file_uploader
    uploader_pattern = r'st\.file_uploader\s*\((.*?)\)'
    uploader_count = 0

    def fix_uploader(match):
        nonlocal uploader_count
        uploader_content = match.group(1)

        if 'key=' in uploader_content:
            return match.group(0)

        key_name = f"uploader_{uploader_count:03d}"
        uploader_count += 1

        if uploader_content.strip().endswith(','):
            new_content = uploader_content.rstrip() + f' key="{key_name}"'
        else:
            new_content = uploader_content + f', key="{key_name}"'

        return f'st.file_uploader({new_content})'

    content = re.sub(uploader_pattern, fix_uploader, content, flags=re.DOTALL)
    print(f"✅ 修复了 {uploader_count} 个file_uploader")

    # 8. 移除所有switch_page调用（它们会导致错误）
    content = re.sub(r'st\.switch_page\(.*?\)', '# st.switch_page() 已注释', content)
    print("✅ 移除了switch_page调用")

    # 9. 写回文件
    with open('web_app.py', 'w', encoding='utf-8') as f:
        f.write(content)

    print(f"\n🎉 修复完成！总共修复了:")
    print(f"   - Selectbox: {selectbox_count}")
    print(f"   - Radio: {radio_count}")
    print(f"   - Checkbox: {checkbox_count}")
    print(f"   - Textarea: {textarea_count}")
    print(f"   - Button: {button_count}")
    print(f"   - File Uploader: {uploader_count}")

    # 10. 创建简化的运行脚本
    create_simple_runner()

    return True


def create_simple_runner():
    """创建一个简化的运行脚本"""
    simple_code = '''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""简化版Web运行脚本"""

import os
import sys
from pathlib import Path

# 设置环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 添加项目路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def main():
    """主函数"""
    print("🚀 启动NLP情感分析系统...")

    try:
        # 导入并运行Web应用
        from web_app import NLPWebApp

        app = NLPWebApp()
        print("✅ Web应用初始化成功")
        print(f"📊 访问地址: http://localhost:8501")
        app.run()

    except Exception as e:
        print(f"❌ 启动失败: {e}")
        print("\n🔧 故障排除:")
        print("1. 确保Transformers已安装: pip install transformers")
        print("2. 确保Streamlit已安装: pip install streamlit")
        print("3. 尝试运行: streamlit run web_app.py")

if __name__ == "__main__":
    main()
'''

    with open('run_web.py', 'w', encoding='utf-8') as f:
        f.write(simple_code)

    print("✅ 已创建简化运行脚本: run_web.py")


if __name__ == "__main__":
    fix_all_keys()
    print("\n📋 现在可以尝试以下命令:")
    print("1. python run_web.py")
    print("2. streamlit run web_app.py")
    print("3. python main.py --web")
