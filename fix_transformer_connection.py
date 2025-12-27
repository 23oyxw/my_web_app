#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""修复Transformers连接问题"""

import os
import sys

print("🔄 修复Transformers连接问题...")

# 1. 设置镜像源
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['HF_HUB_OFFLINE'] = '0'
os.environ['TRANSFORMERS_OFFLINE'] = '0'

# 2. 测试连接
print("测试HuggingFace连接...")
try:
    import requests

    response = requests.get('https://hf-mirror.com', timeout=10)
    if response.status_code == 200:
        print("✅ 可以连接到镜像站")
    else:
        print("⚠ 连接镜像站有问题")
except Exception as e:
    print(f"❌ 连接失败: {e}")

# 3. 测试模型加载
print("\n测试模型加载...")
try:
    from transformers import pipeline

    # 先试一个小模型
    print("尝试加载小模型...")
    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        use_fast=True
    )

    # 测试预测
    result = classifier("I love this!")
    print(f"✅ 模型加载成功! 测试结果: {result}")

except Exception as e:
    print(f"❌ 模型加载失败: {e}")

    # 4. 尝试离线模式
    print("\n尝试离线模式...")
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'

    try:
        from transformers import pipeline

        # 使用本地可能已有的模型
        classifier = pipeline("sentiment-analysis")
        result = classifier("I love this!")
        print(f"✅ 离线模式成功! 测试结果: {result}")
    except Exception as e2:
        print(f"❌ 离线模式也失败: {e2}")

print("\n🔧 修复建议:")
print("1. 使用国内镜像: 设置 HF_ENDPOINT=https://hf-mirror.com")
print("2. 手动下载模型: 使用 huggingface-cli 或 snapshot_download")
print("3. 使用代理: 设置 HTTP_PROXY 和 HTTPS_PROXY 环境变量")
print("4. 使用更小的模型: 如 'distilbert-base-uncased-finetuned-sst-2-english'")

# 检查现有模型
print("\n📁 检查本地已有模型...")
model_paths = [
    os.path.expanduser('~/.cache/huggingface/hub'),
    'models/transformers_cache',
    '.cache/huggingface'
]

for path in model_paths:
    if os.path.exists(path):
        print(f"找到缓存目录: {path}")
        import glob

        models = glob.glob(os.path.join(path, "**/*.bin"), recursive=True)
        models += glob.glob(os.path.join(path, "**/*.safetensors"), recursive=True)
        if models:
            print(f"  找到 {len(models)} 个模型文件")
            for m in models[:3]:  # 显示前3个
                print(f"  - {os.path.basename(m)}")