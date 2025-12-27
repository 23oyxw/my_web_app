"""
配置文件 - 存储项目参数和配置
"""


class Config:
    """项目配置类"""

    # 项目基本信息
    PROJECT_NAME = "NLP单日项目 - 多语言新闻情感分析系统"
    VERSION = "1.0.0"
    AUTHOR = "欧阳学武"

    # 数据配置
    DATA_SETTINGS = {
        'news_data_path': 'data/raw_news.csv',
        'processed_data_path': 'data/processed_news.csv',
        'results_path': 'data/analysis_results.csv',
        'sample_size': 50,  # 示例数据数量
        'test_split': 0.2,  # 测试集比例
        'random_state': 42
    }

    # 模型配置
    MODEL_SETTINGS = {
        'model_path': 'models/sentiment_model.pkl',
        'vectorizer_path': 'models/tfidf_vectorizer.pkl',
        'encoder_path': 'models/label_encoder.pkl',
        # Transformers 预训练模型配置
        'transformer_model': 'uer/roberta-base-finetuned-jd-binary-chinese',  # 中文情感分析模型
        'transformer_model_en': 'distilbert-base-uncased-finetuned-sst-2-english',  # 英文情感分析模型
        'transformer_model_multilingual': 'nlptown/bert-base-multilingual-uncased-sentiment',  # 多语言模型
        'max_features': 1000,  # TF-IDF最大特征数
        'ngram_range': (1, 2),  # n-gram范围
        'min_df': 1,  # 最小文档频率
        'max_df': 0.8,  # 最大文档频率
        'test_size': 0.2,  # 测试集比例
        'random_state': 42,
        # Transformers 模型参数
        'max_length': 512,  # 最大文本长度
        'batch_size': 8,  # 批处理大小
        'device': 'cpu'  # 设备：'cpu' 或 'cuda'
    }

    # NLP处理配置
    NLP_SETTINGS = {
        'target_language': 'en',  # 目标语言
        'supported_languages': {
            'zh': '中文',
            'en': '英语',
            'ja': '日语',
            'ko': '韩语',
            'fr': '法语',
            'de': '德语',
            'es': '西班牙语',
            'ru': '俄语'
        },
        'sentiment_labels': {
            0: '负面',
            1: '中性',
            2: '正面'
        },
        'sentiment_labels_en': {
            'negative': '负面',
            'neutral': '中性',
            'positive': '正面'
        },
        'categories': [
            '金融', '科技', '体育', '政治',
            '健康', '娱乐', '教育', '其他'
        ],
        # 情感分析阈值
        'confidence_threshold': 0.6,  # 置信度阈值
        'mixed_sentiment_threshold': 0.3  # 混合情感阈值
    }

    # 分析器配置
    ANALYZER_SETTINGS = {
        'use_transformer': True,  # 是否使用Transformers模型
        'show_debug_info': False,  # 是否显示调试信息
        'enable_rule_based_fallback': True,  # 是否启用规则后备
        'cache_models': True,  # 是否缓存模型
    }

    # Web界面配置
    WEB_SETTINGS = {
        'title': '多语言新闻情感分析系统',
        'page_icon': '📰',
        'layout': 'wide',
        'max_file_size': 10,  # MB
        'supported_file_types': ['csv', 'txt', 'json'],
        'default_model': 'transformer'  # 默认使用Transformers模型
    }

    # 性能配置
    PERFORMANCE_SETTINGS = {
        'cache_size': 1000,
        'timeout': 30,  # 秒（Transformers模型加载需要时间）
        'batch_size': 10,  # 批量处理大小
        'enable_caching': True,
        'log_level': 'INFO'  # 日志级别: DEBUG, INFO, WARNING, ERROR
    }

    # Transformers 特定配置
    TRANSFORMERS_SETTINGS = {
        # 可用的中文情感分析模型
        'chinese_models': [
            'uer/roberta-base-finetuned-jd-binary-chinese',  # 京东评论情感分析
            'bert-base-chinese',  # 基础中文BERT
            'hfl/chinese-bert-wwm-ext',  # 中文BERT-wwm
            'hfl/chinese-roberta-wwm-ext'  # 中文RoBERTa-wwm
        ],
        # 可用的英文情感分析模型
        'english_models': [
            'distilbert-base-uncased-finetuned-sst-2-english',  # SST-2数据集
            'nlptown/bert-base-multilingual-uncased-sentiment',  # 多语言
            'cardiffnlp/twitter-roberta-base-sentiment-latest',  # 推特情感
            'finiteautomata/bertweet-base-sentiment-analysis'  # 推文情感
        ],
        # 模型下载设置
        'cache_dir': 'models/transformers_cache',
        'local_files_only': False,  # 是否只使用本地模型文件
        'force_download': False  # 是否强制重新下载
    }

    @classmethod
    def get_transformer_model(cls, language='zh'):
        """根据语言获取合适的预训练模型"""
        if language == 'zh':
            return cls.MODEL_SETTINGS['transformer_model']
        elif language == 'en':
            return cls.MODEL_SETTINGS['transformer_model_en']
        else:
            return cls.MODEL_SETTINGS['transformer_model_multilingual']

    @classmethod
    def show_config(cls):
        """显示当前配置"""
        import json
        config_dict = {
            '项目信息': {
                '名称': cls.PROJECT_NAME,
                '版本': cls.VERSION,
                '作者': cls.AUTHOR
            },
            '数据配置': cls.DATA_SETTINGS,
            '模型配置': {
                '传统模型': {
                    '模型路径': cls.MODEL_SETTINGS['model_path'],
                    '特征提取器': cls.MODEL_SETTINGS['vectorizer_path']
                },
                'Transformers模型': {
                    '中文模型': cls.MODEL_SETTINGS['transformer_model'],
                    '英文模型': cls.MODEL_SETTINGS['transformer_model_en'],
                    '多语言模型': cls.MODEL_SETTINGS['transformer_model_multilingual']
                }
            },
            '分析器配置': cls.ANALYZER_SETTINGS,
            'NLP配置': {
                '支持的语言': cls.NLP_SETTINGS['supported_languages'],
                '情感标签': cls.NLP_SETTINGS['sentiment_labels'],
                '分类类别': cls.NLP_SETTINGS['categories']
            },
            '界面配置': {'标题': cls.WEB_SETTINGS['title']}
        }
        return json.dumps(config_dict, indent=2, ensure_ascii=False)

    @classmethod
    def validate_config(cls):
        """验证配置有效性"""
        errors = []

        # 检查必要的目录是否存在
        import os
        required_dirs = ['data', 'models', 'utils', 'tests']
        for dir_name in required_dirs:
            if not os.path.exists(dir_name):
                errors.append(f"目录不存在: {dir_name}")

        # 检查模型配置
        if cls.MODEL_SETTINGS['max_features'] <= 0:
            errors.append("max_features 必须大于0")

        if cls.MODEL_SETTINGS['test_size'] <= 0 or cls.MODEL_SETTINGS['test_size'] >= 1:
            errors.append("test_size 必须在0和1之间")

        return errors


# 创建必要的目录
import os
from pathlib import Path


def create_project_structure():
    """创建项目目录结构"""
    directories = [
        'data',
        'models',
        'utils',
        'tests',
        'docs'
    ]

    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✓ 创建目录: {directory}")

    # 创建__init__.py文件
    init_files = ['utils/__init__.py', 'tests/__init__.py']
    for init_file in init_files:
        Path(init_file).touch(exist_ok=True)
        print(f"✓ 创建文件: {init_file}")

    # 创建Transformers缓存目录
    transformers_cache = Config.TRANSFORMERS_SETTINGS['cache_dir']
    Path(transformers_cache).mkdir(exist_ok=True)
    print(f"✓ 创建Transformers缓存目录: {transformers_cache}")

    print("✅ 项目结构创建完成")


if __name__ == "__main__":
    create_project_structure()
    print("\n📋 当前配置:")
    print(Config.show_config())

    # 验证配置
    errors = Config.validate_config()
    if errors:
        print("\n⚠ 配置警告:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("\n✅ 配置验证通过")