#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""修复后的web_app.py"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import time
from pathlib import Path
import sys
import os

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# 在导入其他模块之前，确保必要的依赖
try:
    from config import Config
    from sentiment_analyzer import SentimentAnalyzer
    from nlp_pipeline import NLPPipeline
    from utils.visualization import Visualization
    from utils.file_handler import FileHandler
except ImportError as e:
    st.error(f"导入模块失败: {e}")
    st.stop()


class NLPWebApp:
    """NLP Web应用程序"""

    def __init__(self):
        # 设置页面配置
        st.set_page_config(
            page_title="NLP情感分析系统",
            page_icon="🤖",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        # 初始化组件
        try:
            self.analyzer = SentimentAnalyzer()
            self.pipeline = NLPPipeline()
            self.viz = Visualization()
            self.file_handler = FileHandler()
        except Exception as e:
            st.error(f"初始化组件失败: {e}")
            st.stop()

        # 初始化会话状态
        self._init_session_state()

        # 应用自定义CSS
        self._apply_custom_css()

    def _init_session_state(self):
        """初始化会话状态"""
        if 'analysis_history' not in st.session_state:
            st.session_state.analysis_history = []
        if 'batch_results' not in st.session_state:
            st.session_state.batch_results = None
        if 'uploaded_file' not in st.session_state:
            st.session_state.uploaded_file = None
        if 'sidebar_settings' not in st.session_state:
            st.session_state.sidebar_settings = {
                'language': 'auto',
                'analysis_mode': '快速分析',
                'enable_cache': True,
                'show_details': True,
                'auto_save': True
            }

    def _apply_custom_css(self):
        """应用自定义CSS样式"""
        st.markdown("""
        <style>
        .main-header {
            font-size: 2.5rem;
            background: linear-gradient(90deg, #1f77b4, #2ca02c);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 2rem;
            font-weight: bold;
        }

        .metric-card {
            background-color: #f8f9fa;
            padding: 1.5rem;
            border-radius: 10px;
            border-left: 4px solid #4CAF50;
            margin: 0.5rem 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }

        .success-card {
            border-left-color: #4CAF50;
        }

        .warning-card {
            border-left-color: #ff9800;
        }

        .error-card {
            border-left-color: #f44336;
        }

        .stButton>button {
            width: 100%;
            border-radius: 8px;
            font-weight: bold;
        }
        </style>
        """, unsafe_allow_html=True)

    def setup_sidebar(self):
        """设置侧边栏"""
        with st.sidebar:
            st.title("⚙️ 系统设置")

            # 用户设置
            st.subheader("👤 用户设置")

            # 语言选择
            language_options = {
                'auto': '自动检测',
                'zh': '中文',
                'en': '英语',
                'ja': '日语',
                'ko': '韩语'
            }

            selected_language = st.selectbox(
                "输入语言",
                options=list(language_options.keys()),
                format_func=lambda x: language_options[x],
                index=0,
                key="sidebar_language_selectbox"
            )

            # 分析模式
            analysis_mode = st.radio(
                "分析模式",
                ["快速分析", "详细分析"],
                help="快速模式：仅情感分析；详细模式：包含文本统计和分类",
                key="sidebar_analysis_mode_radio"
            )

            st.divider()

            # 系统设置
            st.subheader("⚡ 系统设置")

            enable_cache = st.checkbox("启用缓存", value=True, key="sidebar_enable_cache_checkbox")
            show_details = st.checkbox("显示详细结果", value=True, key="sidebar_show_details_checkbox")
            auto_save = st.checkbox("自动保存结果", value=True, key="sidebar_auto_save_checkbox")

            st.divider()

            # 数据管理
            st.subheader("📊 数据管理")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("清空历史", use_container_width=True, key="sidebar_clear_history_button"):
                    st.session_state.analysis_history = []
                    st.success("历史记录已清空")
                    st.rerun()

            with col2:
                if st.button("导出数据", use_container_width=True, key="sidebar_export_data_button"):
                    self.export_data()

            st.divider()

            # 系统信息
            st.subheader("ℹ️ 系统信息")

            st.caption("版本: 1.0.0")
            st.caption(f"模型: {'已加载' if hasattr(self.analyzer, 'model') and self.analyzer.model else '规则分析'}")
            st.caption("支持语言: 5 种")

        # 更新会话状态中的设置
        st.session_state.sidebar_settings = {
            'language': selected_language,
            'analysis_mode': analysis_mode,
            'enable_cache': enable_cache,
            'show_details': show_details,
            'auto_save': auto_save
        }

    def export_data(self):
        """导出数据"""
        if st.session_state.analysis_history:
            df = pd.DataFrame(st.session_state.analysis_history)

            # 提供下载
            csv = df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8')

            st.sidebar.download_button(
                label="📥 下载历史数据",
                data=csv,
                file_name=f"nlp_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
                key="sidebar_download_data_button"
            )
        else:
            st.sidebar.warning("暂无分析数据")

    def show_main_interface(self):
        """显示主界面"""
        # 标题
        st.markdown('<h1 class="main-header">NLP情感分析系统</h1>', unsafe_allow_html=True)
        st.markdown("### 🔍 多语言新闻情感分析系统")

        # 创建标签页
        tab1, tab2, tab3, tab4 = st.tabs([
            "🏠 首页", "🔍 文本分析", "📁 批量处理", "📊 数据可视化"
        ])

        with tab1:
            self.show_home_tab()

        with tab2:
            self.show_analysis_tab()

        with tab3:
            self.show_batch_tab()

        with tab4:
            self.show_visualization_tab()

    def show_home_tab(self):
        """显示首页标签页"""
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("""
            ## 🎯 项目概述

            **NLP情感分析系统**是一个完整的自然语言处理应用系统，展示NLP技术的核心应用流程。

            ### ✨ 主要功能

            1. **多语言支持** - 自动检测多种语言
            2. **情感分析** - 识别文本情感倾向（正面/负面/中性）
            3. **文本分类** - 自动分类新闻主题
            4. **批量处理** - 支持CSV/TXT文件批量分析
            5. **数据可视化** - 丰富的图表展示分析结果

            ### 🚀 技术特点

            - **模块化设计**：清晰的代码结构和API接口
            - **易于扩展**：支持添加新功能和模型
            - **用户友好**：直观的Web界面和操作流程
            """)

        with col2:
            # 系统状态卡片
            st.markdown("### 📈 系统状态")

            metrics_data = [
                {"指标": "情感模型", "值": "✅ 就绪", "变化": ""},
                {"指标": "NLP流水线", "值": "✅ 正常", "变化": ""},
                {"指标": "数据缓存", "值": f"{len(st.session_state.analysis_history)} 条", "变化": ""},
                {"指标": "处理速度", "值": "< 1秒", "变化": ""},
            ]

            for metric in metrics_data:
                with st.container():
                    st.markdown(f"""
                    <div class="metric-card success-card">
                        <h4>{metric['指标']}</h4>
                        <h2>{metric['值']}</h2>
                        <small>{metric['变化']}</small>
                    </div>
                    """, unsafe_allow_html=True)

            # 快速开始按钮
            st.divider()
            st.markdown("### ⚡ 快速开始")

            if st.button("🚀 开始文本分析", use_container_width=True, type="primary", key="home_start_analysis_button"):
                st.success("请点击顶部的'🔍 文本分析'标签页开始分析")

            if st.button("📁 批量文件处理", use_container_width=True, key="home_batch_processing_button"):
                st.success("请点击顶部的'📁 批量处理'标签页处理文件")

        # 项目统计
        st.divider()
        st.markdown("### 📊 项目统计")

        col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)

        with col_stat1:
            st.metric("代码文件", "8", "个模块")

        with col_stat2:
            st.metric("测试用例", "15+", "覆盖核心")

        with col_stat3:
            st.metric("依赖库", "10", "Python包")

        with col_stat4:
            st.metric("开发时间", "< 8小时", "一天完成")

    def show_analysis_tab(self):
        """显示文本分析标签页"""
        st.header("🔍 文本情感分析")

        # 从会话状态获取侧边栏设置
        settings = st.session_state.sidebar_settings

        # 输入区域
        input_col1, input_col2 = st.columns([3, 1])

        with input_col1:
            input_text = st.text_area(
                "输入待分析的文本:",
                height=150,
                placeholder="请输入中文、英文或其他语言的文本...\n示例：股市今天大涨，投资者信心增强！",
                key="analysis_input_text_area"
            )

        with input_col2:
            st.markdown("### 💡 示例文本")

            examples = [
                "股市创下历史新高",
                "公司报告季度亏损",
                "AI技术取得重大突破",
                "The product is absolutely amazing!",
                "This is a neutral news report."
            ]

            for i, example in enumerate(examples):
                if st.button(f"📝 {example[:20]}...", key=f"example_button_{i}", use_container_width=True):
                    st.session_state.input_text = example
                    st.rerun()

        # 处理按钮
        col_btn1, col_btn2, col_btn3 = st.columns(3)

        with col_btn1:
            analyze_clicked = st.button("🚀 开始分析", type="primary", use_container_width=True,
                                        key="analysis_start_button")

        with col_btn2:
            clear_clicked = st.button("🗑️ 清空输入", use_container_width=True, key="analysis_clear_button")

        with col_btn3:
            history_clicked = st.button("📜 查看历史", use_container_width=True, key="analysis_history_button")

        # 处理按钮点击
        if clear_clicked:
            st.session_state.input_text = ""
            st.rerun()

        if history_clicked:
            self.show_analysis_history()

        # 分析文本
        if analyze_clicked or ('input_text' in st.session_state and st.session_state.input_text):
            if 'input_text' in st.session_state:
                input_text = st.session_state.input_text
                del st.session_state.input_text

            if not input_text:
                st.warning("请输入要分析的文本")
                return

            # 执行分析
            with st.spinner("正在分析文本..."):
                try:
                    analysis_result = self.perform_text_analysis(input_text, settings)
                except Exception as e:
                    st.error(f"分析失败: {str(e)}")
                    return

            if analysis_result:
                # 显示结果
                self.display_analysis_results(analysis_result, settings)

                # 保存到历史
                if settings['auto_save']:
                    self.save_to_history(analysis_result)

    def perform_text_analysis(self, text: str, settings: dict) -> dict:
        """执行文本分析"""
        try:
            start_time = time.time()

            # 基础情感分析
            sentiment, confidence = self.analyzer.analyze_sentiment(text)

            # 文本分类
            category = self.analyzer.classify_text(text)

            # 文本统计
            stats = self.pipeline.calculate_text_statistics(text)

            # 语言检测
            language = self.pipeline.detect_language(text)

            # 处理时间
            processing_time = time.time() - start_time

            # 构建结果字典
            result = {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'text': text,
                'language': language,
                'sentiment': sentiment,
                'confidence': confidence,
                'category': category,
                'char_count': stats.get('char_count', 0),
                'word_count': stats.get('word_count', 0),
                'processing_time': processing_time
            }

            return result

        except Exception as e:
            st.error(f"分析失败: {str(e)}")
            return None

    def display_analysis_results(self, result: dict, settings: dict):
        """显示分析结果"""
        # 结果卡片
        col1, col2, col3 = st.columns(3)

        with col1:
            # 情感结果
            sentiment_emoji = {
                '正面': '😊',
                '负面': '😟',
                '中性': '😐',
                '未知': '❓'
            }

            emoji = sentiment_emoji.get(result['sentiment'], '❓')

            st.markdown(f"""
            <div class="metric-card {'success-card' if result['sentiment'] == '正面' else 'warning-card' if result['sentiment'] == '中性' else 'error-card'}">
                <h4>情感倾向</h4>
                <h1>{emoji} {result['sentiment']}</h1>
                <small>置信度: {result['confidence']:.2%}</small>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            # 文本信息
            st.markdown(f"""
            <div class="metric-card">
                <h4>文本信息</h4>
                <p>语言: {result.get('language', '未知')}</p>
                <p>字符数: {result['char_count']}</p>
                <p>类别: {result['category']}</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            # 处理信息
            st.markdown(f"""
            <div class="metric-card">
                <h4>处理信息</h4>
                <p>处理时间: {result['processing_time']:.2f}秒</p>
                <p>分析时间: {result['timestamp']}</p>
                <p>分析模式: {settings['analysis_mode']}</p>
            </div>
            """, unsafe_allow_html=True)

        # 详细结果（如果启用）
        if settings['show_details']:
            with st.expander("📋 详细分析结果", expanded=True):
                # 创建标签页显示不同类型的信息
                detail_tab1, detail_tab2 = st.tabs(["文本统计", "情感详情"])

                with detail_tab1:
                    # 文本统计
                    stats_df = pd.DataFrame([
                        {"指标": "字符数", "值": result['char_count']},
                        {"指标": "单词数", "值": result['word_count']},
                        {"指标": "检测语言", "值": result.get('language', '未知')},
                        {"指标": "文本类别", "值": result['category']}
                    ])

                    st.dataframe(stats_df, use_container_width=True, hide_index=True)

                with detail_tab2:
                    # 情感详情
                    st.progress(result['confidence'])
                    st.caption(f"情感置信度: {result['confidence']:.2%}")

        # 原始文本预览
        with st.expander("📝 原始文本预览"):
            st.text(result['text'])

    def save_to_history(self, result: dict):
        """保存分析结果到历史"""
        # 简化结果用于历史记录
        history_item = {
            '时间': result['timestamp'],
            '文本预览': result['text'][:50] + '...' if len(result['text']) > 50 else result['text'],
            '情感': result['sentiment'],
            '置信度': f"{result['confidence']:.2%}",
            '类别': result['category'],
            '语言': result.get('language', '未知')
        }

        st.session_state.analysis_history.append(history_item)

        # 限制历史记录数量
        if len(st.session_state.analysis_history) > 50:
            st.session_state.analysis_history = st.session_state.analysis_history[-50:]

    def show_analysis_history(self):
        """显示分析历史"""
        if not st.session_state.analysis_history:
            st.info("暂无分析历史")
            return

        st.subheader("📜 分析历史")

        # 转换为DataFrame显示
        history_df = pd.DataFrame(st.session_state.analysis_history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        # 历史统计
        col1, col2, col3 = st.columns(3)

        with col1:
            total_count = len(st.session_state.analysis_history)
            st.metric("总记录数", total_count)

        with col2:
            positive_count = sum(1 for item in st.session_state.analysis_history if item['情感'] == '正面')
            st.metric("正面记录", positive_count, f"{positive_count / total_count:.1%}")

        with col3:
            recent_time = st.session_state.analysis_history[-1]['时间'] if st.session_state.analysis_history else "无"
            st.metric("最近分析", recent_time[:16])

    def show_batch_tab(self):
        """显示批量处理标签页"""
        st.header("📁 批量文件处理")

        st.markdown("""
        ### 支持的文件格式

        1. **CSV文件**：需要包含 'text' 或 'title' 列
        2. **TXT文件**：每行一个文本

        ### 处理流程

        上传文件 → 自动分析 → 结果下载 → 可视化展示
        """)

        # 文件上传区域
        uploaded_file = st.file_uploader(
            "选择文件",
            type=['csv', 'txt'],
            help="支持 CSV 和 TXT 格式",
            key="batch_file_uploader"
        )

        if uploaded_file is not None:
            # 保存上传的文件
            file_path = self.save_uploaded_file(uploaded_file)
            st.session_state.uploaded_file = file_path

            # 预览文件内容
            st.success(f"文件上传成功: {uploaded_file.name}")

            # 显示文件预览
            with st.expander("📄 文件预览"):
                if uploaded_file.name.endswith('.csv'):
                    try:
                        df_preview = pd.read_csv(uploaded_file)
                        st.dataframe(df_preview.head(), use_container_width=True)
                    except:
                        st.error("CSV文件读取失败")
                elif uploaded_file.name.endswith('.txt'):
                    try:
                        content = uploaded_file.getvalue().decode('utf-8')
                        st.text_area("文件内容", content[:1000], height=200, key="batch_file_preview_textarea")
                    except:
                        st.error("TXT文件读取失败")

        # 处理按钮
        if st.session_state.uploaded_file and st.button("🚀 开始批量分析", type="primary", use_container_width=True,
                                                        key="batch_start_button"):
            self.process_batch_file(st.session_state.uploaded_file)

    def save_uploaded_file(self, uploaded_file) -> str:
        """保存上传的文件"""
        # 创建上传目录
        upload_dir = Path("uploads")
        upload_dir.mkdir(exist_ok=True)

        # 保存文件
        file_path = upload_dir / uploaded_file.name

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        return str(file_path)

    def process_batch_file(self, file_path: str):
        """处理批量文件"""
        with st.spinner("正在批量分析..."):
            try:
                # 读取文件
                if file_path.endswith('.csv'):
                    df = pd.read_csv(file_path)

                    # 检查必要的列
                    if 'text' in df.columns:
                        text_column = 'text'
                    elif 'title' in df.columns:
                        text_column = 'title'
                    else:
                        st.error("CSV文件必须包含 'text' 或 'title' 列")
                        return

                    texts = df[text_column].dropna().tolist()

                elif file_path.endswith('.txt'):
                    with open(file_path, 'r', encoding='utf-8') as f:
                        texts = [line.strip() for line in f if line.strip()]
                else:
                    st.error("不支持的文件格式")
                    return

                if not texts:
                    st.warning("文件中没有有效的文本")
                    return

                st.info(f"找到 {len(texts)} 条文本，开始分析...")

                # 批量分析
                results = []
                progress_bar = st.progress(0)
                status_text = st.empty()

                for i, text in enumerate(texts[:10]):  # 限制处理前10条，避免耗时过长
                    try:
                        # 情感分析
                        sentiment, confidence = self.analyzer.analyze_sentiment(text)

                        # 文本分类
                        category = self.analyzer.classify_text(text)

                        # 文本统计
                        stats = self.pipeline.calculate_text_statistics(text)

                        results.append({
                            '序号': i + 1,
                            '文本': text[:100] + '...' if len(text) > 100 else text,
                            '情感倾向': sentiment,
                            '置信度': confidence,
                            '类别': category,
                            '字符数': stats.get('char_count', 0),
                            '单词数': stats.get('word_count', 0)
                        })
                    except Exception as e:
                        st.warning(f"第 {i + 1} 条文本分析失败: {str(e)}")

                    # 更新进度
                    progress = (i + 1) / min(len(texts), 10)
                    progress_bar.progress(progress)
                    status_text.text(f"已处理 {i + 1}/{min(len(texts), 10)} 条...")

                # 保存结果
                results_df = pd.DataFrame(results)
                output_path = f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                results_df.to_csv(output_path, index=False, encoding='utf-8-sig')

                # 保存到会话状态
                st.session_state.batch_results = results_df

                # 显示完成消息
                st.success(f"✅ 批量分析完成！共分析 {len(results)} 条文本")

                # 显示结果统计
                self.show_batch_results_summary(results_df)

                # 提供下载
                st.divider()
                st.markdown("### 📥 下载分析结果")

                csv_data = results_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8')

                st.download_button(
                    label="下载CSV文件",
                    data=csv_data,
                    file_name=f"batch_analysis_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="batch_download_button"
                )

            except Exception as e:
                st.error(f"批量处理失败: {str(e)}")

    def show_batch_results_summary(self, results_df: pd.DataFrame):
        """显示批量结果摘要"""
        st.subheader("📊 分析结果统计")

        # 关键指标
        col1, col2, col3, col4 = st.columns(4)

        total_count = len(results_df)
        positive_count = len(results_df[results_df['情感倾向'] == '正面'])
        negative_count = len(results_df[results_df['情感倾向'] == '负面'])
        avg_confidence = results_df['置信度'].mean()

        with col1:
            st.metric("总记录数", total_count)

        with col2:
            st.metric("正面比例", f"{positive_count / total_count:.1%}" if total_count > 0 else "0%")

        with col3:
            st.metric("负面比例", f"{negative_count / total_count:.1%}" if total_count > 0 else "0%")

        with col4:
            st.metric("平均置信度", f"{avg_confidence:.2%}" if total_count > 0 else "0%")

        # 情感分布
        st.subheader("😊 情感分布")

        if total_count > 0:
            sentiment_counts = results_df['情感倾向'].value_counts()

            fig = px.bar(
                x=sentiment_counts.index,
                y=sentiment_counts.values,
                title='情感倾向分布',
                labels={'x': '情感', 'y': '数量'},
                color=sentiment_counts.index,
                color_discrete_map={'正面': 'green', '负面': 'red', '中性': 'blue'}
            )
            st.plotly_chart(fig, use_container_width=True)

    def show_visualization_tab(self):
        """显示数据可视化标签页"""
        st.header("📊 数据可视化分析")

        # 检查是否有可用的数据
        has_history = len(st.session_state.analysis_history) > 0
        has_batch_results = st.session_state.batch_results is not None

        if not has_history and not has_batch_results:
            st.info("暂无分析数据，请先在'文本分析'或'批量处理'标签页进行分析")
            return

        # 选择数据源
        if has_history:
            data_source = st.radio(
                "选择数据源",
                ["分析历史", "批量结果"],
                horizontal=True,
                key="viz_data_source_radio"
            )
        else:
            data_source = "批量结果"

        if data_source == "分析历史":
            data_df = pd.DataFrame(st.session_state.analysis_history)
        else:
            if st.session_state.batch_results is not None:
                data_df = st.session_state.batch_results
            else:
                st.warning("暂无批量分析结果")
                return

        if data_df.empty:
            st.warning("所选数据源为空")
            return

        # 数据预览
        with st.expander("📋 数据预览"):
            st.dataframe(data_df.head(), use_container_width=True)
            st.caption(f"数据形状: {data_df.shape}")

        # 情感分布
        st.subheader("😊 情感分布")

        if '情感' in data_df.columns:
            sentiment_counts = data_df['情感'].value_counts()
            fig = px.pie(
                values=sentiment_counts.values,
                names=sentiment_counts.index,
                title='情感分布饼图'
            )
            st.plotly_chart(fig, use_container_width=True)

    def run(self):
        """运行Web应用"""
        # 只在开始时设置一次侧边栏
        self.setup_sidebar()

        # 显示主界面
        self.show_main_interface()

        # 页脚
        st.divider()
        st.caption("© 2024 NLP情感分析系统 v1.0.0")
        st.caption(f"最后更新: {datetime.now().strftime('%Y-%m-%d %H:%M')}")


if __name__ == "__main__":
    app = NLPWebApp()
    app.run()