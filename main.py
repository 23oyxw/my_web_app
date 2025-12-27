#!/usr/bin/env python3
"""
主程序入口 - NLP单日项目
功能：协调各个模块，提供命令行接口
"""

import argparse
import sys
import time
import os
import requests
from pathlib import Path


# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# 导入项目模块
from config import Config, create_project_structure
from data_collector import NewsDataCollector
from nlp_pipeline import NLPPipeline
from sentiment_analyzer import SentimentAnalyzer
from utils.file_handler import FileHandler
from utils.text_preprocessor import TextPreprocessor

class ProjectManager:
    """项目管理器"""

    def __init__(self):
        self.collector = NewsDataCollector()
        self.pipeline = NLPPipeline()
        self.analyzer = SentimentAnalyzer()
        self.file_handler = FileHandler()

    def setup_project(self):
        """设置项目环境"""
        print("=" * 60)
        print("🚀 NLP单日项目 - 环境设置")
        print("=" * 60)

        # 1. 创建目录结构
        create_project_structure()

        # 2. 收集示例数据
        print("\n[1/4] 收集示例数据...")
        news_df = self.collector.collect_sample_news()
        self.collector.save_data(news_df, Config.DATA_SETTINGS['news_data_path'])

        # 3. 训练基础模型
        print("\n[2/4] 训练基础模型...")
        self.train_basic_model()

        # 4. 运行示例分析
        print("\n[3/4] 运行示例分析...")
        self.run_example_analysis()

        # 5. 生成测试结果
        print("\n[4/4] 生成测试结果...")
        self.generate_test_results()

        print("\n" + "=" * 60)
        print("🎉 项目设置完成！")
        print("\n下一步操作：")
        print("1. 启动Web界面: python main.py --web")
        print("2. 运行测试: python main.py --test")
        print("3. 分析新数据: python main.py --analyze '你的文本'")
        print("=" * 60)

    def train_basic_model(self):
        """训练基础模型"""
        try:
            # 准备训练数据
            sample_texts = [
                "Great news today! The market is up.",
                "Bad situation, things are not looking good.",
                "Neutral report with mixed results.",
                "Excellent performance by the team.",
                "Terrible loss for the company.",
                "Average results with no surprises."
            ]

            sample_labels = [2, 0, 1, 2, 0, 1]  # 2=正面, 0=负面, 1=中性

            # 训练模型
            accuracy = self.analyzer.train_model(sample_texts, sample_labels)

            if accuracy > 0:
                print(f"✓ 基础模型训练完成，准确率: {accuracy:.2%}")
                return True
            else:
                print("⚠ 模型训练可能有问题")
                return False

        except Exception as e:
            print(f"✗ 模型训练失败: {e}")
            return False

    def run_example_analysis(self):
        """运行示例分析"""
        try:
            # 加载数据
            news_df = self.file_handler.load_csv(Config.DATA_SETTINGS['news_data_path'])

            if news_df.empty:
                print("⚠ 没有找到数据")
                return

            print(f"找到 {len(news_df)} 条新闻数据")

            # 运行流水线
            results = []
            for idx, row in news_df.iterrows():
                title = row['title']

                # 情感分析
                sentiment, confidence = self.analyzer.analyze_sentiment(title)

                # 分类
                category = self.analyzer.classify_text(title)

                results.append({
                    '新闻标题': title,
                    '来源': row.get('source', '未知'),
                    '情感倾向': sentiment,
                    '置信度': confidence,
                    '类别': category
                })

                # 进度显示
                if (idx + 1) % 5 == 0:
                    print(f"  已分析 {idx + 1}/{len(news_df)} 条...")

            # 保存结果
            results_df = self.file_handler.list_to_dataframe(results)
            self.file_handler.save_dataframe(
                results_df,
                Config.DATA_SETTINGS['results_path']
            )

            print(f"✓ 分析完成，结果保存到: {Config.DATA_SETTINGS['results_path']}")
            print("\n分析结果示例:")
            print(results_df.head(3).to_string(index=False))

        except Exception as e:
            print(f"✗ 示例分析失败: {e}")

    def generate_test_results(self):
        """生成测试结果"""
        try:
            # 测试情感分析
            test_cases = [
                ("股市创下历史新高", "正面"),
                ("公司报告季度亏损", "负面"),
                ("今日天气晴转多云", "中性"),
                ("AI技术取得重大突破", "正面"),
                ("疫情形势依然严峻", "负面")
            ]

            print("\n📊 测试结果:")
            print("-" * 50)
            print(f"{'测试文本':<20} {'预测结果':<10} {'置信度':<10}")
            print("-" * 50)

            for text, expected in test_cases:
                sentiment, confidence = self.analyzer.analyze_sentiment(text)
                status = "✓" if sentiment == expected else "✗"
                print(f"{text:<20} {sentiment:<10} {confidence:<10.2%} {status}")

            print("-" * 50)

        except Exception as e:
            print(f"✗ 测试生成失败: {e}")

    def analyze_text(self, text):
        """分析单条文本"""
        try:
            start_time = time.time()

            print(f"\n🔍 分析文本: {text}")
            print("-" * 40)

            # 情感分析
            sentiment, confidence = self.analyzer.analyze_sentiment(text)

            # 分类
            category = self.analyzer.classify_text(text)

            # 处理时间
            processing_time = time.time() - start_time

            # 显示结果
            print(f"情感倾向: {sentiment}")
            print(f"置信度: {confidence:.2%}")
            print(f"文本类别: {category}")
            print(f"处理时间: {processing_time:.2f}秒")
            print("-" * 40)

            return {
                'text': text,
                'sentiment': sentiment,
                'confidence': confidence,
                'category': category,
                'processing_time': processing_time
            }

        except Exception as e:
            print(f"✗ 文本分析失败: {e}")
            return None

    def analyze_file(self, file_path):
        """分析文件中的文本"""
        try:
            if not Path(file_path).exists():
                print(f"✗ 文件不存在: {file_path}")
                return

            print(f"\n📁 分析文件: {file_path}")

            # 读取文件
            if file_path.endswith('.csv'):
                df = self.file_handler.load_csv(file_path)
                if 'text' not in df.columns and 'title' not in df.columns:
                    print("✗ 文件必须包含 'text' 或 'title' 列")
                    return

                text_column = 'text' if 'text' in df.columns else 'title'
                texts = df[text_column].tolist()

            elif file_path.endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    texts = [line.strip() for line in f if line.strip()]
            else:
                print("✗ 不支持的文件格式，仅支持 CSV 和 TXT")
                return

            print(f"找到 {len(texts)} 条文本")

            # 批量分析
            results = []
            for i, text in enumerate(texts):
                sentiment, confidence = self.analyzer.analyze_sentiment(text)
                category = self.analyzer.classify_text(text)

                results.append({
                    '文本': text,
                    '情感倾向': sentiment,
                    '置信度': confidence,
                    '类别': category
                })

                # 进度显示
                if (i + 1) % 10 == 0:
                    print(f"  已处理 {i + 1}/{len(texts)} 条...")

            # 保存结果
            output_path = f"data/analysis_{Path(file_path).stem}.csv"
            results_df = self.file_handler.list_to_dataframe(results)
            self.file_handler.save_dataframe(results_df, output_path)

            print(f"✓ 分析完成，结果保存到: {output_path}")

            # 显示统计信息
            sentiment_counts = results_df['情感倾向'].value_counts()
            print("\n📈 分析统计:")
            for sentiment, count in sentiment_counts.items():
                percentage = count / len(results_df) * 100
                print(f"  {sentiment}: {count} 条 ({percentage:.1f}%)")

            return output_path

        except Exception as e:
            print(f"✗ 文件分析失败: {e}")
            return None


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='NLP单日项目 - 多语言新闻情感分析系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python main.py --setup              # 设置项目环境
  python main.py --web               # 启动Web界面
  python main.py --analyze "文本"    # 分析单条文本
  python main.py --file data.csv     # 分析文件
  python main.py --test              # 运行测试
        """
    )

    parser.add_argument('--setup', action='store_true', help='设置项目环境')
    parser.add_argument('--web', action='store_true', help='启动Web界面')
    parser.add_argument('--analyze', type=str, help='分析单条文本')
    parser.add_argument('--file', type=str, help='分析文件（CSV/TXT）')
    parser.add_argument('--test', action='store_true', help='运行测试')
    parser.add_argument('--config', action='store_true', help='显示配置')

    args = parser.parse_args()

    # 创建项目管理器
    manager = ProjectManager()

    if args.setup:
        # 设置项目
        manager.setup_project()

    elif args.web:
        # 启动Web界面
        print("启动Web界面...")
        import subprocess
        subprocess.run(['streamlit', 'run', 'web_app.py'])

    elif args.analyze:
        # 分析单条文本
        manager.analyze_text(args.analyze)

    elif args.file:
        # 分析文件
        manager.analyze_file(args.file)

    elif args.test:
        # 运行测试
        print("运行测试...")
        import subprocess
        subprocess.run(['pytest', 'tests/test_pipeline.py', '-v'])

    elif args.config:
        # 显示配置
        print(Config.show_config())

    else:
        # 默认显示帮助
        parser.print_help()

        # 检查项目是否已设置
        data_file = Path(Config.DATA_SETTINGS['news_data_path'])
        if not data_file.exists():
            print("\n⚠ 项目未设置，请先运行: python main.py --setup")


if __name__ == "__main__":
    main()