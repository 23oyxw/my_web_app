"""
情感分析器 - 负责文本情感分析
"""
import os
import sys
from pathlib import Path

# 设置HuggingFace镜像源（国内加速）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['TRANSFORMERS_CACHE'] = 'models/transformers_cache'
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import re
from typing import List, Dict, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

from config import Config
from nlp_pipeline import NLPPipeline

# 尝试导入Transformers库
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
    # 只在第一次导入时打印
    if not hasattr(sys, 'transformers_imported'):
        print("✅ Transformers库可用")
        sys.transformers_imported = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    if not hasattr(sys, 'transformers_imported'):
        print("⚠ Transformers库未安装，无法使用预训练模型")
        sys.transformers_imported = True


class SentimentAnalyzer:
    """情感分析器"""

    def __init__(self, use_transformer: bool = True, verbose: bool = False):
        """
        初始化情感分析器

        Args:
            use_transformer: 是否使用Transformers模型
            verbose: 是否显示详细日志
        """
        self.pipeline = NLPPipeline()
        self.vectorizer = None
        self.model = None
        self.label_encoder = None
        self.verbose = verbose

        # Transformers相关
        self.use_transformer = use_transformer
        self.transformer_model = None
        self.transformer_tokenizer = None
        self.transformer_classifier = None

        # 缓存加载状态
        self._models_loaded = False
        self._traditional_model_loaded = False
        self._transformer_model_loaded = False

        # 情感词典（备用）
        self._init_sentiment_lexicons()

        # 尝试加载预训练模型
        self._load_models()

    def _load_models(self):
        """智能加载预训练模型"""
        if self._models_loaded:
            return  # 避免重复加载

        # 1. 尝试加载传统的机器学习模型（静默模式）
        try:
            model_path = Path(Config.MODEL_SETTINGS['model_path'])
            vectorizer_path = Path(Config.MODEL_SETTINGS['vectorizer_path'])

            if model_path.exists() and vectorizer_path.exists():
                self.model = joblib.load(model_path)
                self.vectorizer = joblib.load(vectorizer_path)
                self._traditional_model_loaded = True
                if self.verbose:
                    print("✅ 传统机器学习模型加载成功")
            else:
                # 文件不存在，静默处理
                self.model = None
                self.vectorizer = None
                self._traditional_model_loaded = False
        except Exception as e:
            # 静默处理异常，不显示警告
            self.model = None
            self.vectorizer = None
            self._traditional_model_loaded = False

        # 2. 尝试加载Transformers模型
        if self.use_transformer and TRANSFORMERS_AVAILABLE:
            try:
                # 默认使用中文情感分析模型
                model_name = Config.MODEL_SETTINGS.get(
                    'transformer_model',
                    "uer/roberta-base-finetuned-jd-binary-chinese"
                )

                # 只在第一次加载时打印
                if not self._transformer_model_loaded:
                    if self.verbose:
                        print(f"🎯 正在加载Transformers模型: {model_name}")

                    # 检查是否已经有缓存的模型
                    cache_dir = Path("models/transformers_cache")
                    if cache_dir.exists():
                        # 尝试从缓存加载
                        try:
                            self.transformer_tokenizer = AutoTokenizer.from_pretrained(
                                model_name, cache_dir=str(cache_dir)
                            )
                            self.transformer_model = AutoModelForSequenceClassification.from_pretrained(
                                model_name, cache_dir=str(cache_dir)
                            )
                        except:
                            # 如果缓存加载失败，重新下载
                            self.transformer_tokenizer = AutoTokenizer.from_pretrained(model_name)
                            self.transformer_model = AutoModelForSequenceClassification.from_pretrained(model_name)
                    else:
                        # 直接下载
                        self.transformer_tokenizer = AutoTokenizer.from_pretrained(model_name)
                        self.transformer_model = AutoModelForSequenceClassification.from_pretrained(model_name)

                    # 创建pipeline
                    self.transformer_classifier = pipeline(
                        "sentiment-analysis",
                        model=self.transformer_model,
                        tokenizer=self.transformer_tokenizer,
                        device=-1  # 使用CPU
                    )

                    self._transformer_model_loaded = True
                    if self.verbose:
                        print("✅ Transformers模型加载成功")
                        print(f"📊 模型信息: {model_name}")

            except Exception as e:
                # 静默处理错误
                self.transformer_classifier = None
                self._transformer_model_loaded = False
                if self.verbose:
                    print(f"⚠ Transformers模型加载失败，将使用后备方法: {str(e)[:100]}")
        else:
            if self.verbose and not TRANSFORMERS_AVAILABLE:
                print("⚠ Transformers库不可用，将使用传统方法")

        self._models_loaded = True

    def _init_sentiment_lexicons(self):
        """初始化情感词典"""
        # 英文情感词典
        self.positive_words_en = {
            'good', 'great', 'excellent', 'positive', 'happy', 'win',
            'high', 'record', 'best', 'better', 'success', 'profit',
            'growth', 'strong', 'improve', 'gain', 'rise', 'up'
        }

        self.negative_words_en = {
            'bad', 'poor', 'negative', 'sad', 'loss', 'low', 'warn',
            'tension', 'problem', 'issue', 'fail', 'decline', 'drop',
            'down', 'weak', 'worse', 'loss', 'fall', 'crisis'
        }

        # 中文情感词典
        self.positive_words_zh = {
            '好', '优秀', '出色', '积极', '高兴', '胜利', '高', '记录',
            '最佳', '更好', '成功', '利润', '增长', '强大', '改善', '收益',
            '喜欢', '爱', '满意', '开心', '愉快', '惊喜', '完美', '赞'
        }

        self.negative_words_zh = {
            '坏', '差', '负面', '悲伤', '损失', '低', '警告', '紧张',
            '问题', '失败', '下降', '弱', '更差', '危机', '下跌',
            '讨厌', '恨', '失望', '生气', '难过', '糟糕', '差劲', '垃圾'
        }

        # 情感强度词
        self.intensifiers = {
            'very', 'extremely', 'really', 'so', 'highly', 'absolutely',
            '完全', '非常', '极其', '真的', '十分', '绝对', '太', '超级'
        }

    def analyze_sentiment(self, text: str) -> Tuple[str, float]:
        """
        分析文本情感

        Args:
            text: 输入文本

        Returns:
            Tuple[str, float]: (情感标签, 置信度)
        """
        try:
            # 1. 优先使用Transformers模型（如果可用）
            if self.use_transformer and self.transformer_classifier is not None:
                result = self._predict_with_transformer(text)
                if result is not None:
                    return result

            # 2. 其次使用传统机器学习模型
            if self.model is not None and self.vectorizer is not None:
                result = self._predict_with_model(text)
                if result is not None:
                    return result

            # 3. 最后使用规则分析
            return self._analyze_with_rules(text)

        except Exception as e:
            if self.verbose:
                print(f"情感分析失败: {e}")
            return "中性", 0.5

    def _predict_with_transformer(self, text: str) -> Optional[Tuple[str, float]]:
        """使用Transformers模型预测情感"""
        try:
            # 限制文本长度（避免过长）
            truncated_text = text[:512]

            # 预测
            result = self.transformer_classifier(truncated_text)[0]

            # 获取结果
            label = result['label']
            score = result['score']

            # 转换标签为中文
            if "positive" in label.lower() or "正向" in label or label == "正面" or "积极" in label:
                sentiment = "正面"
            elif "negative" in label.lower() or "负向" in label or label == "负面" or "消极" in label:
                sentiment = "负面"
            else:
                sentiment = "中性"

            confidence = score * 100

            if self.verbose:
                print(f"🤖 Transformers分析: {sentiment} ({confidence:.2f}%)")
            return sentiment, confidence

        except Exception as e:
            if self.verbose:
                print(f"Transformers模型预测失败: {e}")
            return None

    def _predict_with_model(self, text: str) -> Optional[Tuple[str, float]]:
        """使用传统机器学习模型预测情感"""
        try:
            # 预处理文本
            result = self.pipeline.process_text(text)
            processed_text = result['processed_text']

            if not processed_text:
                return None

            # 特征提取
            features = self.vectorizer.transform([processed_text])

            # 预测
            prediction = self.model.predict(features)[0]
            probabilities = self.model.predict_proba(features)[0]

            # 获取情感标签和置信度
            sentiment = Config.NLP_SETTINGS['sentiment_labels'].get(prediction, '中性')
            confidence = probabilities[prediction] * 100

            if self.verbose:
                print(f"📊 传统模型分析: {sentiment} ({confidence:.2f}%)")
            return sentiment, confidence

        except Exception as e:
            if self.verbose:
                print(f"传统模型预测失败: {e}")
            return None

    def _analyze_with_rules(self, text: str) -> Tuple[str, float]:
        """使用规则分析情感"""
        try:
            # 检测语言
            language = self.pipeline.detect_language(text)
            text_lower = text.lower()

            # 计数正面和负面词
            pos_count = 0
            neg_count = 0

            if language == 'zh':
                # 中文分析
                for word in self.positive_words_zh:
                    if word in text:
                        pos_count += 1

                for word in self.negative_words_zh:
                    if word in text:
                        neg_count += 1
            else:
                # 英文或其他语言
                words = re.findall(r'\b\w+\b', text_lower)

                for word in words:
                    if word in self.positive_words_en:
                        pos_count += 1
                    elif word in self.negative_words_en:
                        neg_count += 1

            # 计算置信度
            total_words = pos_count + neg_count
            if total_words == 0:
                if self.verbose:
                    print(f"📝 规则分析: 中性 (50.00%)")
                return "中性", 50.0

            confidence = max(pos_count, neg_count) / total_words * 100

            # 判断情感
            if pos_count > neg_count:
                if self.verbose:
                    print(f"📝 规则分析: 正面 ({confidence:.2f}%)")
                return "正面", confidence
            elif neg_count > pos_count:
                if self.verbose:
                    print(f"📝 规则分析: 负面 ({confidence:.2f}%)")
                return "负面", confidence
            else:
                if self.verbose:
                    print(f"📝 规则分析: 中性 (50.00%)")
                return "中性", 50.0

        except Exception as e:
            if self.verbose:
                print(f"规则分析失败: {e}")
                print(f"📝 规则分析: 中性 (50.00%)")
            return "中性", 50.0

    def train_model(self, texts: List[str], labels: List[int]) -> float:
        """训练情感分析模型"""
        try:
            # 预处理文本
            processed_texts = []
            for text in texts:
                result = self.pipeline.process_text(text)
                processed_texts.append(result['processed_text'])

            # 创建TF-IDF特征
            self.vectorizer = TfidfVectorizer(
                max_features=Config.MODEL_SETTINGS['max_features'],
                ngram_range=Config.MODEL_SETTINGS['ngram_range'],
                min_df=Config.MODEL_SETTINGS['min_df'],
                max_df=Config.MODEL_SETTINGS['max_df']
            )

            X = self.vectorizer.fit_transform(processed_texts)
            y = np.array(labels)

            # 划分训练测试集
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=Config.MODEL_SETTINGS['test_size'],
                random_state=Config.MODEL_SETTINGS['random_state'],
                stratify=y
            )

            # 训练逻辑回归模型
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=Config.MODEL_SETTINGS['random_state']
            )

            self.model.fit(X_train, y_train)

            # 评估模型
            y_pred = self.model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            print(f"模型训练完成:")
            print(f"  训练集大小: {len(X_train)}")
            print(f"  测试集大小: {len(X_test)}")
            print(f"  测试准确率: {accuracy:.2%}")

            # 保存模型
            self._save_models()

            return accuracy

        except Exception as e:
            print(f"模型训练失败: {e}")
            return 0.0

    def _save_models(self):
        """保存模型"""
        try:
            joblib.dump(self.model, Config.MODEL_SETTINGS['model_path'])
            joblib.dump(self.vectorizer, Config.MODEL_SETTINGS['vectorizer_path'])
            print(f"✓ 模型保存到: {Config.MODEL_SETTINGS['model_path']}")
        except Exception as e:
            print(f"模型保存失败: {e}")

    def analyze_sentiment_detail(self, text: str) -> Dict:
        """
        详细情感分析

        Args:
            text: 输入文本

        Returns:
            Dict: 详细分析结果
        """
        # 基础情感分析
        sentiment, confidence = self.analyze_sentiment(text)

        # 情感强度分析
        intensity = self._analyze_sentiment_intensity(text)

        # 情感混合度分析
        mixed_score = self._analyze_sentiment_mixed(text)

        # 情感趋势分析
        trend = self._analyze_sentiment_trend(text)

        return {
            'text': text,
            'sentiment': sentiment,
            'confidence': confidence,
            'intensity': intensity,
            'mixed_score': mixed_score,
            'trend': trend,
            'analysis_time': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        }

    def _analyze_sentiment_intensity(self, text: str) -> str:
        """分析情感强度"""
        text_lower = text.lower()

        # 检查强度词
        intensity_count = sum(1 for word in self.intensifiers if word in text_lower)

        if intensity_count >= 2:
            return "强烈"
        elif intensity_count >= 1:
            return "中等"
        else:
            return "温和"

    def _analyze_sentiment_mixed(self, text: str) -> float:
        """分析情感混合度"""
        try:
            # 分割句子
            sentences = re.split(r'[.!?]+', text)
            sentiments = []

            for sentence in sentences:
                if sentence.strip():
                    sentiment, _ = self.analyze_sentiment(sentence.strip())

                    # 转换为数值
                    sentiment_value = 0
                    if sentiment == "正面":
                        sentiment_value = 1
                    elif sentiment == "负面":
                        sentiment_value = -1

                    sentiments.append(sentiment_value)

            if not sentiments:
                return 0.0

            # 计算方差作为混合度指标
            variance = np.var(sentiments) if len(sentiments) > 1 else 0.0

            return min(1.0, variance)

        except:
            return 0.0

    def _analyze_sentiment_trend(self, text: str) -> str:
        """分析情感趋势"""
        try:
            # 分割句子
            sentences = re.split(r'[.!?]+', text)
            sentence_sentiments = []

            for sentence in sentences:
                if sentence.strip():
                    sentiment, confidence = self.analyze_sentiment(sentence.strip())

                    # 转换为数值
                    sentiment_value = 0
                    if sentiment == "正面":
                        sentiment_value = confidence / 100  # 转换为0-1范围
                    elif sentiment == "负面":
                        sentiment_value = -confidence / 100

                    sentence_sentiments.append(sentiment_value)

            if len(sentence_sentiments) < 2:
                return "稳定"

            # 计算趋势
            trend_value = sentence_sentiments[-1] - sentence_sentiments[0]

            if trend_value > 0.1:
                return "上升"
            elif trend_value < -0.1:
                return "下降"
            else:
                return "稳定"

        except:
            return "未知"

    def classify_text(self, text: str) -> str:
        """
        文本分类

        Args:
            text: 输入文本

        Returns:
            str: 类别标签
        """
        try:
            # 关键词分类
            categories_keywords = {
                '金融': ['stock', 'market', 'price', 'profit', 'investment', 'economy', '股市', '价格', '利润', '投资'],
                '科技': ['tech', 'ai', 'digital', 'software', 'innovation', 'technology', '科技', '人工智能', '创新',
                         '技术'],
                '体育': ['sport', 'game', 'win', 'team', 'player', 'championship', '体育', '比赛', '胜利', '球队'],
                '政治': ['political', 'government', 'election', 'policy', 'leader', '政治', '政府', '选举', '政策'],
                '健康': ['health', 'medical', 'hospital', 'disease', 'virus', '健康', '医疗', '医院', '疾病'],
                '娱乐': ['entertainment', 'movie', 'music', 'celebrity', 'show', '娱乐', '电影', '音乐', '明星'],
                '教育': ['education', 'school', 'student', 'teacher', 'learn', '教育', '学校', '学生', '学习']
            }

            text_lower = text.lower()
            scores = {}

            for category, keywords in categories_keywords.items():
                score = 0
                for keyword in keywords:
                    if keyword in text_lower:
                        score += 1
                scores[category] = score

            # 找到最高分
            if scores:
                max_category = max(scores.items(), key=lambda x: x[1])
                if max_category[1] > 0:
                    return max_category[0]

            return '其他'

        except Exception as e:
            if self.verbose:
                print(f"文本分类失败: {e}")
            return '未知'

    def batch_analyze(self, texts: List[str]) -> pd.DataFrame:
        """
        批量情感分析

        Args:
            texts: 文本列表

        Returns:
            DataFrame: 分析结果
        """
        results = []

        if self.verbose:
            print(f"批量分析 {len(texts)} 条文本...")

        for i, text in enumerate(texts):
            # 情感分析
            sentiment, confidence = self.analyze_sentiment(text)

            # 文本分类
            category = self.classify_text(text)

            # 文本统计
            stats = self.pipeline.calculate_text_statistics(text)

            results.append({
                '文本': text[:100] + '...' if len(text) > 100 else text,
                '情感倾向': sentiment,
                '置信度': confidence,
                '类别': category,
                '字符数': stats.get('char_count', 0),
                '情感强度': self._analyze_sentiment_intensity(text),
                '分析方法': 'Transformers' if (self.use_transformer and self.transformer_classifier) else
                           '传统模型' if (self.model and self.vectorizer) else '规则'
            })

            # 进度显示
            if self.verbose and (i + 1) % 10 == 0:
                print(f"  已分析 {i + 1}/{len(texts)} 条...")

        # 转换为DataFrame
        df = pd.DataFrame(results)

        # 统计信息
        if self.verbose:
            sentiment_counts = df['情感倾向'].value_counts()
            print(f"\n📊 批量分析完成:")
            print(f"  正面: {sentiment_counts.get('正面', 0)} 条")
            print(f"  负面: {sentiment_counts.get('负面', 0)} 条")
            print(f"  中性: {sentiment_counts.get('中性', 0)} 条")

        return df


# 测试函数
if __name__ == "__main__":
    print("🧪 测试情感分析器...")

    # 创建分析器，默认使用Transformers，并开启详细日志
    analyzer = SentimentAnalyzer(use_transformer=True, verbose=True)

    # 测试文本
    test_texts = [
        "这个产品太棒了，我非常喜欢！",
        "这个产品质量很差，非常失望",
        "今日天气晴转多云，气温适中，适合外出。",
        "股市今天大涨，投资者信心增强，这是非常好的消息！",
        "公司报告季度亏损，股价大幅下跌，形势非常严峻。",
        "The product is absolutely amazing, I love it!",
        "This is the worst experience I've ever had."
    ]

    print("情感分析测试:")
    print("=" * 60)

    for text in test_texts:
        print(f"\n📝 文本: {text}")

        # 基础情感分析
        sentiment, confidence = analyzer.analyze_sentiment(text)
        print(f"💬 情感: {sentiment} (置信度: {confidence:.2f}%)")

        # 文本分类
        category = analyzer.classify_text(text)
        print(f"🏷️  类别: {category}")

        # 详细分析
        detail = analyzer.analyze_sentiment_detail(text)
        print(f"📈 强度: {detail['intensity']}, 混合度: {detail['mixed_score']:.2f}, 趋势: {detail['trend']}")

        print("-" * 40)

    # 批量分析测试
    print("\n批量分析测试:")
    results_df = analyzer.batch_analyze(test_texts)
    print("\n分析结果:")
    print(results_df.to_string(index=False))