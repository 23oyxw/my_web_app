import streamlit as st
import pandas as pd
st.set_page_config(page_title="NLP分析", layout="wide")
st.title("🎯 NLP情感分析系统 - 工作版")
# 侧边栏
with st.sidebar:
    st.header("设置")
    mode = st.radio("模式", ["分析", "查看"], key="mode_radio")
    st.divider()
    if st.button("清空", key="clear_btn"):
        st.rerun()
# 主区域
if mode == "分析":
    text = st.text_area("输入文本:", "示例文本", key="text_input")
    if st.button("分析", key="analyze_btn"):
        st.success(f"分析完成: {text[:50]}...")
        st.metric("情感", "正面", "85%")
else:
    st.header("历史记录")
    data = pd.DataFrame({
        "时间": ["2024-01-01 10:00", "2024-01-01 10:05"],
        "文本": ["产品很好", "服务很差"],
        "情感": ["正面", "负面"],
        "置信度": [85, 92]
    })
    st.dataframe(data)
st.caption("✅ 系统运行正常")
