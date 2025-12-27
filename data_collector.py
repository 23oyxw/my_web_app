"""
数据收集器 - 负责收集和准备新闻数据
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime
import time
from typing import List, Dict, Optional
import random

from config import Config


class NewsDataCollector:
    """新闻数据收集器"""

    def __init__(self):
        self.sample_news = self._create_sample_news()

    def _create_sample_news(self) -> List[Dict]:
        """创建示例新闻数据"""
        sample_news = [
            # 英文新闻
            {"title": "Stock Market Reaches Record High Amid Economic Recovery", "source": "Financial Times",
             "language": "en"},
            {"title": "New AI Breakthrough Could Revolutionize Healthcare Industry", "source": "TechCrunch",
             "language": "en"},
            {"title": "Global Climate Summit Concludes with New Emissions Agreement", "source": "BBC News",
             "language": "en"},
            {"title": "Major Tech Company Reports Unexpected Quarterly Losses", "source": "Wall Street Journal",
             "language": "en"},
            {"title": "National Sports Team Wins Championship After Decades", "source": "ESPN", "language": "en"},

            # 中文新闻
            {"title": "股市今日大涨，创下历史新高", "source": "财经新闻", "language": "zh"},
            {"title": "人工智能技术取得重大突破", "source": "科技媒体", "language": "zh"},
            {"title": "全球气候峰会达成新协议", "source": "国际新闻", "language": "zh"},
            {"title": "公司报告季度亏损，股价下跌", "source": "商业日报", "language": "zh"},
            {"title": "国家队夺得冠军，举国欢庆", "source": "体育频道", "language": "zh"},

            # 混合情感新闻
            {"title": "Excellent financial results boost investor confidence", "source": "Market Watch",
             "language": "en", "sentiment": "positive"},
            {"title": "Disappointing earnings report leads to stock decline", "source": "Bloomberg", "language": "en",
             "sentiment": "negative"},
            {"title": "Neutral economic indicators show stable growth", "source": "Reuters", "language": "en",
             "sentiment": "neutral"},
            {"title": "创新科技产品获得市场热烈反响", "source": "创新周刊", "language": "zh", "sentiment": "positive"},
            {"title": "自然灾害造成重大经济损失", "source": "新闻报道", "language": "zh", "sentiment": "negative"},

            # 更多类别新闻
            {"title": "New COVID-19 variant raises global health concerns", "source": "WHO", "language": "en",
             "category": "health"},
            {"title": "Political tensions rise ahead of election season", "source": "CNN", "language": "en",
             "category": "politics"},
            {"title": "Entertainment industry announces major awards nominees", "source": "Variety", "language": "en",
             "category": "entertainment"},
            {"title": "Educational reforms to be implemented next year", "source": "Education Today", "language": "en",
             "category": "education"},
            {"title": "Breakthrough in renewable energy technology", "source": "Science Daily", "language": "en",
             "category": "technology"},
        ]

        return sample_news

    def collect_from_api(self, api_key: Optional[str] = None, query: str = "news") -> pd.DataFrame:
        """
        从API收集新闻数据

        Args:
            api_key: API密钥（可选）
            query: 搜索关键词

        Returns:
            DataFrame: 新闻数据
        """
        print(f"尝试从API收集新闻数据，关键词: {query}")

        # 如果有API密钥，尝试使用NewsAPI
        if api_key:
            try:
                url = f"https://newsapi.org/v2/everything?q={query}&apiKey={api_key}&pageSize=20"
                response = requests.get(url, timeout=10)

                if response.status_code == 200:
                    data = response.json()
                    articles = data.get('articles', [])

                    if articles:
                        news_list = []
                        for article in articles:
                            news_list.append({
                                'title': article.get('title', ''),
                                'description': article.get('description', ''),
                                'source': article.get('source', {}).get('name', ''),
                                'published_at': article.get('publishedAt', ''),
                                'url': article.get('url', '')
                            })

                        df = pd.DataFrame(news_list)
                        print(f"成功从API收集 {len(df)} 条新闻")
                        return df

            except Exception as e:
                print(f"API收集失败: {e}")

        # 如果API失败，返回示例数据
        print("使用示例数据")
        return self.collect_sample_news()

    def collect_sample_news(self, num_samples: int = 20) -> pd.DataFrame:
        """
        收集示例新闻数据

        Args:
            num_samples: 样本数量

        Returns:
            DataFrame: 新闻数据
        """
        # 确保不超过样本数量
        num_samples = min(num_samples, len(self.sample_news))

        # 随机选择样本
        selected_news = random.sample(self.sample_news, num_samples)

        # 添加时间戳
        for news in selected_news:
            news['collected_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            # 确保每个新闻都有必要的字段
            news.setdefault('sentiment', 'unknown')
            news.setdefault('category', 'general')

        df = pd.DataFrame(selected_news)
        print(f"收集了 {len(df)} 条示例新闻")

        return df

    def collect_multilingual_news(self) -> pd.DataFrame:
        """收集多语言新闻数据"""
        multilingual_news = [
            # 日语
            {"title": "株式市場が史上最高値を更新", "source": "日本経済新聞", "language": "ja"},
            {"title": "AI技術の新たな進展が発表される", "source": "テックメディア", "language": "ja"},

            # 韩语
            {"title": "주식 시장 사상 최고가 경신", "source": "한국경제", "language": "ko"},
            {"title": "AI 기술 새로운 돌파구 발표", "source": "기술뉴스", "language": "ko"},

            # 法语
            {"title": "Le marché boursier atteint un record historique", "source": "Le Monde", "language": "fr"},
            {"title": "Percée majeure dans la technologie de l'IA", "source": "Tech France", "language": "fr"},

            # 德语
            {"title": "Aktienmarkt erreicht historisches Hoch", "source": "Handelsblatt", "language": "de"},
            {"title": "Durchbruch in der KI-Technologie", "source": "Tech Germany", "language": "de"},
        ]

        # 添加示例数据
        df_multilingual = pd.DataFrame(multilingual_news)
        df_english = self.collect_sample_news(10)

        # 合并数据
        df_combined = pd.concat([df_english, df_multilingual], ignore_index=True)

        print(f"收集了多语言新闻，共 {len(df_combined)} 条")
        print(f"语言分布: {df_combined['language'].value_counts().to_dict()}")

        return df_combined

    def save_data(self, df: pd.DataFrame, filepath: str) -> bool:
        """
        保存数据到文件

        Args:
            df: 数据框
            filepath: 文件路径

        Returns:
            bool: 是否保存成功
        """
        try:
            # 确保目录存在
            from pathlib import Path
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)

            # 保存为CSV
            df.to_csv(filepath, index=False, encoding='utf-8-sig')
            print(f"数据已保存到: {filepath}")
            return True

        except Exception as e:
            print(f"数据保存失败: {e}")
            return False

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        从文件加载数据

        Args:
            filepath: 文件路径

        Returns:
            DataFrame: 加载的数据
        """
        try:
            df = pd.read_csv(filepath, encoding='utf-8-sig')
            print(f"从 {filepath} 加载了 {len(df)} 条数据")
            return df

        except Exception as e:
            print(f"数据加载失败: {e}")
            # 返回空数据框
            return pd.DataFrame()

    def create_test_dataset(self) -> pd.DataFrame:
        """创建测试数据集"""
        test_data = [
            {"text": "This is excellent news for everyone involved.", "label": "positive"},
            {"text": "Terrible situation that needs immediate attention.", "label": "negative"},
            {"text": "The report shows average results with no surprises.", "label": "neutral"},
            {"text": "Outstanding performance by the entire team.", "label": "positive"},
            {"text": "Very disappointing outcome for all stakeholders.", "label": "negative"},
            {"text": "Mixed results with both positive and negative aspects.", "label": "neutral"},
            {"text": "Fantastic achievement that deserves celebration.", "label": "positive"},
            {"text": "Awful conditions that must be addressed quickly.", "label": "negative"},
            {"text": "Standard procedure with expected results.", "label": "neutral"},
            {"text": "Brilliant solution to a complex problem.", "label": "positive"},
        ]

        df = pd.DataFrame(test_data)

        # 保存测试数据
        test_path = "data/test_dataset.csv"
        self.save_data(df, test_path)

        print(f"创建了测试数据集，共 {len(df)} 条，保存到: {test_path}")

        return df

    def show_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        显示数据摘要

        Args:
            df: 数据框

        Returns:
            Dict: 数据摘要
        """
        if df.empty:
            print("数据框为空")
            return {}

        summary = {
            'total_records': len(df),
            'columns': list(df.columns),
            'data_types': df.dtypes.astype(str).to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'language_distribution': df.get('language', pd.Series(
                ['unknown'])).value_counts().to_dict() if 'language' in df.columns else {},
            'sample_titles': df['title'].head(3).tolist() if 'title' in df.columns else []
        }

        print("\n📊 数据摘要:")
        print(f"总记录数: {summary['total_records']}")
        print(f"列: {summary['columns']}")

        if summary['language_distribution']:
            print(f"语言分布: {summary['language_distribution']}")

        if summary['sample_titles']:
            print("\n示例标题:")
            for i, title in enumerate(summary['sample_titles'], 1):
                print(f"  {i}. {title}")

        return summary


# 测试函数
if __name__ == "__main__":
    collector = NewsDataCollector()

    # 收集示例数据
    df = collector.collect_sample_news(15)

    # 显示数据摘要
    collector.show_data_summary(df)

    # 保存数据
    collector.save_data(df, "data/sample_news.csv")

    # 加载数据测试
    loaded_df = collector.load_data("data/sample_news.csv")
    print(f"\n加载的数据形状: {loaded_df.shape}")