#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试Transformers集成"""

import sys
import os

sys.path.append('.')

from config import Config
from sentiment_analyzer import SentimentAnalyzer


def test_integration():
    """测试Transformers集成"""
    print("🧪 测试Transformers集成...")
    print("=" * 60)

    # 显示配置
    print("📋 项目配置:")
    print(Config.show_config())

    # 创建分析器（使用Transformers）
    print("\n🚀 创建情感分析器...")
    analyzer = SentimentAnalyzer(use_transformer=True)

    # 测试不同语言的文本
    test_cases = [
        ("中文正面", "这个产品太棒了，我非常喜欢！质量非常好！"),
        ("中文负面", "这个产品质量太差了，非常失望，浪费钱。"),
        ("中文中性", "今天天气不错，适合外出散步。"),
        ("英文正面", "This product is absolutely amazing, I love it!"),
        ("英文负面", "This is the worst experience I've ever had."),
        ("混合文本", "The AI technology is amazing! 人工智能技术真的很棒！")
    ]

    print("\n🔍 测试分析结果:")
    print("=" * 60)

    for name, text in test_cases:
        print(f"\n📝 测试: {name}")
        print(f"文本: {text}")

        # 分析情感
        sentiment, confidence = analyzer.analyze_sentiment(text)
        print(f"情感: {sentiment} ({confidence:.2f}%)")

        # 分类
        category = analyzer.classify_text(text)
        print(f"类别: {category}")

        print("-" * 40)

    print("\n✅ 测试完成！")


if __name__ == "__main__":
    test_integration()