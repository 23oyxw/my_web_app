"""
NLP处理流水线 - 文本预处理、特征提取等核心NLP功能
"""

import re
import jieba
import numpy as np
from typing import List, Dict, Tuple, Optional
import pandas as pd

from config import Config
from utils.text_preprocessor import TextPreprocessor


class NLPPipeline:
    """NLP处理流水线"""

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.translator = self._init_translator()

    def _init_translator(self):
        """初始化翻译器"""
        try:
            from googletrans import Translator
            return Translator()
        except ImportError:
            print("警告: googletrans 未安装，翻译功能受限")
            return None

    def detect_language(self, text: str) -> str:
        """
        检测文本语言

        Args:
            text: 输入文本

        Returns:
            str: 语言代码
        """
        if not text or not isinstance(text, str):
            return 'unknown'

        # 简单规则检测
        if self._contains_chinese(text):
            return 'zh'
        elif self._contains_japanese(text):
            return 'ja'
        elif self._contains_korean(text):
            return 'ko'
        elif self._looks_like_english(text):
            return 'en'
        else:
            return 'unknown'

    def _contains_chinese(self, text: str) -> bool:
        """检查是否包含中文字符"""
        chinese_pattern = re.compile(r'[\u4e00-\u9fff]')
        return bool(chinese_pattern.search(text))

    def _contains_japanese(self, text: str) -> bool:
        """检查是否包含日文字符"""
        japanese_pattern = re.compile(r'[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9faf]')
        return bool(japanese_pattern.search(text))

    def _contains_korean(self, text: str) -> bool:
        """检查是否包含韩文字符"""
        korean_pattern = re.compile(r'[\uac00-\ud7a3]')
        return bool(korean_pattern.search(text))

    def _looks_like_english(self, text: str) -> bool:
        """检查是否像英文"""
        # 简单的英文单词检测
        english_words = ['the', 'and', 'for', 'that', 'this', 'with', 'have', 'from']
        text_lower = text.lower()
        english_count = sum(1 for word in english_words if word in text_lower)

        # 如果包含多个英文常见词，很可能是英文
        if english_count >= 2:
            return True

        # 检查是否主要为ASCII字符
        ascii_chars = sum(1 for char in text if ord(char) < 128)
        ascii_ratio = ascii_chars / len(text) if text else 0

        return ascii_ratio > 0.8

    def translate_text(self, text: str, target_lang: str = 'en') -> Tuple[str, str]:
        """
        翻译文本

        Args:
            text: 要翻译的文本
            target_lang: 目标语言

        Returns:
            Tuple[str, str]: (翻译后的文本, 源语言)
        """
        if not text or not self.translator:
            return text, 'unknown'

        try:
            # 检测源语言
            src_lang = self.detect_language(text)

            # 如果已经是目标语言，不需要翻译
            if src_lang == target_lang or src_lang == 'unknown':
                return text, src_lang

            # 尝试翻译
            translated = self.translator.translate(text, dest=target_lang).text
            return translated, src_lang

        except Exception as e:
            print(f"翻译失败: {e}")
            return text, 'unknown'

    def process_text(self, text: str, target_lang: str = 'en') -> Dict:
        """
        处理单条文本

        Args:
            text: 输入文本
            target_lang: 目标语言

        Returns:
            Dict: 处理结果
        """
        if not text:
            return {
                'original_text': '',
                'processed_text': '',
                'language': 'unknown',
                'translation': '',
                'error': '空文本'
            }

        try:
            # 1. 语言检测
            language = self.detect_language(text)

            # 2. 翻译（如果需要）
            if language != target_lang and language != 'unknown':
                translated, src_lang = self.translate_text(text, target_lang)
            else:
                translated = text
                src_lang = language

            # 3. 文本清洗
            cleaned_text = self.preprocessor.clean_text(translated)

            # 4. 分词
            tokens = self.preprocessor.tokenize(cleaned_text, language=language)

            # 5. 去除停用词
            filtered_tokens = self.preprocessor.remove_stopwords(tokens, language=language)

            # 6. 重新组合
            processed_text = ' '.join(filtered_tokens)

            return {
                'original_text': text,
                'processed_text': processed_text,
                'language': src_lang,
                'translation': translated,
                'token_count': len(filtered_tokens),
                'character_count': len(text),
                'success': True
            }

        except Exception as e:
            return {
                'original_text': text,
                'processed_text': '',
                'language': 'unknown',
                'error': str(e),
                'success': False
            }

    def batch_process(self, texts: List[str], target_lang: str = 'en') -> List[Dict]:
        """
        批量处理文本

        Args:
            texts: 文本列表
            target_lang: 目标语言

        Returns:
            List[Dict]: 处理结果列表
        """
        results = []

        print(f"批量处理 {len(texts)} 条文本...")

        for i, text in enumerate(texts):
            result = self.process_text(text, target_lang)
            results.append(result)

            # 进度显示
            if (i + 1) % 10 == 0:
                print(f"  已处理 {i + 1}/{len(texts)} 条...")

        print(f"批量处理完成，成功 {sum(1 for r in results if r['success'])} 条")

        return results

    def extract_keywords(self, text: str, top_n: int = 5, language: str = 'auto') -> List[str]:
        """
        提取关键词

        Args:
            text: 输入文本
            top_n: 关键词数量
            language: 语言

        Returns:
            List[str]: 关键词列表
        """
        try:
            # 如果语言为auto，自动检测
            if language == 'auto':
                language = self.detect_language(text)

            # 处理文本
            result = self.process_text(text)
            processed_text = result.get('processed_text', '')

            if not processed_text:
                return []

            # 简单TF-IDF关键词提取
            from sklearn.feature_extraction.text import TfidfVectorizer

            # 使用单文档TF-IDF
            vectorizer = TfidfVectorizer(stop_words='english')

            # 需要至少一个文档，所以复制一份
            documents = [processed_text, processed_text]
            tfidf_matrix = vectorizer.fit_transform(documents)

            # 获取特征名和权重
            feature_names = vectorizer.get_feature_names_out()
            weights = tfidf_matrix[0].toarray().flatten()

            # 按权重排序
            sorted_indices = np.argsort(weights)[::-1]

            # 获取前N个关键词
            keywords = []
            for idx in sorted_indices[:top_n]:
                if weights[idx] > 0:
                    keywords.append(feature_names[idx])

            return keywords[:top_n]

        except Exception as e:
            print(f"关键词提取失败: {e}")
            return []

    def calculate_text_statistics(self, text: str) -> Dict:
        """
        计算文本统计信息

        Args:
            text: 输入文本

        Returns:
            Dict: 统计信息
        """
        if not text:
            return {
                'char_count': 0,
                'word_count': 0,
                'sentence_count': 0,
                'avg_word_length': 0,
                'readability_score': 0
            }

        try:
            # 字符数
            char_count = len(text)

            # 单词数（简单分割）
            words = re.findall(r'\b\w+\b', text)
            word_count = len(words)

            # 句子数（简单分割）
            sentences = re.split(r'[.!?]+', text)
            sentence_count = len([s for s in sentences if s.strip()])

            # 平均词长
            avg_word_length = sum(len(word) for word in words) / word_count if word_count > 0 else 0

            # 简单可读性分数（Flesch Reading Ease简化版）
            readability_score = 0
            if sentence_count > 0 and word_count > 0:
                # 简单公式：100 - (单词数 / 句子数)
                readability_score = max(0, min(100, 100 - (word_count / sentence_count)))

            return {
                'char_count': char_count,
                'word_count': word_count,
                'sentence_count': sentence_count,
                'avg_word_length': round(avg_word_length, 2),
                'readability_score': round(readability_score, 2)
            }

        except Exception as e:
            print(f"文本统计计算失败: {e}")
            return {}

    def analyze_text_quality(self, text: str) -> Dict:
        """
        分析文本质量

        Args:
            text: 输入文本

        Returns:
            Dict: 质量分析结果
        """
        stats = self.calculate_text_statistics(text)

        # 质量评分
        quality_score = 0

        # 基于长度的评分
        if 10 <= stats['char_count'] <= 500:
            quality_score += 30
        elif 500 < stats['char_count'] <= 1000:
            quality_score += 20
        else:
            quality_score += 10

        # 基于词汇丰富度
        if stats['word_count'] > 5:
            quality_score += 20

        # 基于可读性
        if stats['readability_score'] > 50:
            quality_score += 20

        # 基于句子结构
        if stats['sentence_count'] > 1:
            quality_score += 30

        # 确保分数在0-100之间
        quality_score = min(100, max(0, quality_score))

        # 质量等级
        if quality_score >= 80:
            quality_level = '优秀'
        elif quality_score >= 60:
            quality_level = '良好'
        elif quality_score >= 40:
            quality_level = '一般'
        else:
            quality_level = '较差'

        return {
            **stats,
            'quality_score': quality_score,
            'quality_level': quality_level,
            'suggestions': self._get_quality_suggestions(quality_score, stats)
        }

    def _get_quality_suggestions(self, quality_score: float, stats: Dict) -> List[str]:
        """获取质量改进建议"""
        suggestions = []

        if stats['char_count'] < 10:
            suggestions.append("文本过短，建议提供更多信息")
        elif stats['char_count'] > 1000:
            suggestions.append("文本过长，建议精简内容")

        if stats['word_count'] < 5:
            suggestions.append("词汇量不足，建议使用更多描述性词语")

        if stats['sentence_count'] < 2:
            suggestions.append("句子结构单一，建议使用复合句")

        if stats['readability_score'] < 50:
            suggestions.append("可读性较低，建议使用更简单的词汇和句式")

        if not suggestions:
            suggestions.append("文本质量良好，无需改进")

        return suggestions


# 测试函数
if __name__ == "__main__":
    pipeline = NLPPipeline()

    # 测试单条文本处理
    test_texts = [
        "Hello, this is a test of the NLP pipeline.",
        "你好，这是NLP流水线的测试。",
        "こんにちは、これはテストです。",
        "股市今天大涨，投资者信心增强。",
        "The company reported excellent quarterly results with significant growth."
    ]

    for text in test_texts:
        print(f"\n测试文本: {text}")

        # 语言检测
        language = pipeline.detect_language(text)
        print(f"检测语言: {language}")

        # 文本处理
        result = pipeline.process_text(text)
        print(f"处理结果: {result['processed_text'][:50]}...")

        # 关键词提取
        keywords = pipeline.extract_keywords(text, top_n=3)
        print(f"关键词: {keywords}")

        # 文本统计
        stats = pipeline.calculate_text_statistics(text)
        print(f"统计: {stats}")

        print("-" * 50)