#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""简化版Web界面"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import time
# 设置页面配置
st.set_page_config(
    page_title="NLP情感分析系统",
    page_icon="📊",
    layout="wide"
)
# 标题
st.title("📊 NLP情感分析系统")
st.markdown("---")
# 侧边栏
with st.sidebar:
    st.title("⚙️ 设置")
    # 分析模式
    analysis_mode = st.radio(
        "分析模式",
        ["快速分析", "详细分析"],
        index=0,
        key="mode_001"
    )
    st.divider()
    st.title("ℹ️ 信息")
    st.caption(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    if st.button("🔄 刷新", key="refresh_001"):
        st.rerun()
# 主界面
tab1, tab2 = st.tabs(["📝 文本分析", "📊 示例"])
with tab1:
    st.header("文本情感分析")
    # 文本输入
    text_input = st.text_area(
        "输入要分析的文本:",
        "这个产品太棒了，我非常喜欢！",
        height=150,
        key="text_001"
    )
    if st.button("🚀 开始分析", type="primary", key="analyze_001"):
        with st.spinner("分析中..."):
            time.sleep(1)
            # 模拟分析结果
            if "好" in text_input or "棒" in text_input or "喜欢" in text_input:
                sentiment = "正面"
                confidence = 85.5
            elif "差" in text_input or "坏" in text_input or "讨厌" in text_input:
                sentiment = "负面"
                confidence = 75.0
            else:
                sentiment = "中性"
                confidence = 50.0
            # 显示结果
            col1, col2 = st.columns(2)
            with col1:
                st.metric("情感倾向", sentiment, f"{confidence:.1f}%")
            with col2:
                st.metric("处理时间", "1.0秒")
            st.success("✅ 分析完成！")
with tab2:
    st.header("示例分析结果")
    # 示例数据
    example_data = pd.DataFrame({
        '文本': [
            "这个产品太棒了，我非常喜欢！",
            "今天的天气真好，心情愉快。",
            "公司业绩下滑，投资者担忧。",
            "服务态度很差，非常不满意。",
            "性价比高，推荐购买。"
        ],
        '情感': ['正面', '正面', '负面', '负面', '正面'],
        '置信度': [85.5, 78.2, 92.1, 88.3, 76.4],
        '类别': ['产品', '生活', '财经', '服务', '产品']
    })
    st.dataframe(example_data)
    # 统计
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总记录数", len(example_data))
    with col2:
        positive = len(example_data[example_data['情感'] == '正面'])
        st.metric("正面数", positive)
    with col3:
        st.metric("平均置信度", f"{example_data['置信度'].mean():.1f}%")
# 页脚
st.markdown("---")
st.caption("© 2024 NLP单日项目 | 情感分析系统 v1.0")
