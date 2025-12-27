#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""修复web_app.py的关键问题"""
import re
# 读取文件
with open('web_app.py', 'r', encoding='utf-8') as f:
    content = f.read()
print("正在修复web_app.py...")
# 1. 确保所有widget都有唯一key
# 找到所有没有key的widget并添加
# 修复selectbox
selectbox_count = 0
def add_key_to_selectbox(match):
    global selectbox_count
    content = match.group(0)
    if 'key=' not in content:
        # 添加key
        content = content.replace(')', f', key=\"selectbox_{selectbox_count:03d}\")')
        selectbox_count += 1
    return content
# 使用正则表达式找到所有st.selectbox
content = re.sub(r'st\.selectbox\(.*?\)', add_key_to_selectbox, content, flags=re.DOTALL)
# 修复radio
radio_count = 0
def add_key_to_radio(match):
    global radio_count
    content = match.group(0)
    if 'key=' not in content:
        content = content.replace(')', f', key=\"radio_{radio_count:03d}\")')
        radio_count += 1
    return content
content = re.sub(r'st\.radio\(.*?\)', add_key_to_radio, content, flags=re.DOTALL)
# 修复checkbox
checkbox_count = 0
def add_key_to_checkbox(match):
    global checkbox_count
    content = match.group(0)
    if 'key=' not in content:
        content = content.replace(')', f', key=\"checkbox_{checkbox_count:03d}\")')
        checkbox_count += 1
    return content
content = re.sub(r'st\.checkbox\(.*?\)', add_key_to_checkbox, content, flags=re.DOTALL)
# 修复button
button_count = 0
def add_key_to_button(match):
    global button_count
    content = match.group(0)
    if 'key=' not in content:
        content = content.replace(')', f', key=\"button_{button_count:03d}\")')
        button_count += 1
    return content
content = re.sub(r'st\.button\(.*?\)', add_key_to_button, content, flags=re.DOTALL)
# 2. 移除可能的问题代码
# 移除所有st.switch_page调用
content = re.sub(r'st\.switch_page\(.*?\)', '# st.switch_page 已移除', content, flags=re.DOTALL)
# 3. 写回文件
with open('web_app_fixed.py', 'w', encoding='utf-8') as f:
    f.write(content)
print(f"修复完成！")
print(f"- 修复了 {selectbox_count} 个selectbox")
print(f"- 修复了 {radio_count} 个radio")
print(f"- 修复了 {checkbox_count} 个checkbox")
print(f"- 修复了 {button_count} 个button")
print("已保存为 web_app_fixed.py")
