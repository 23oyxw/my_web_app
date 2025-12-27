#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""运行Web应用"""
import os
import sys
from pathlib import Path
# 设置环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# 添加项目路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))
def main():
    """主函数"""
    print("🚀 启动NLP情感分析系统...")
    try:
        # 导入并运行Web应用
        from web_app import NLPWebApp
        app = NLPWebApp()
        print("✅ Web应用初始化成功")
        print("📊 访问地址: http://localhost:8501")
        app.run()
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        print("\n🔧 故障排除:")
        print("1. 确保Transformers已安装: pip install transformers")
        print("2. 确保Streamlit已安装: pip install streamlit")
        print("3. 尝试运行: streamlit run web_app.py")
if __name__ == "__main__":
    main()
