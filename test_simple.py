import streamlit as st
st.set_page_config(page_title="测试应用", page_icon="✅")
st.title("✅ Streamlit 测试")
st.write("如果能看到这个页面，说明Streamlit工作正常")
text = st.text_input("输入一些文本:")
if text:
    st.success(f"你输入了: {text}")
st.button("点击我")
