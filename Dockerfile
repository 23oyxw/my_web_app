FROM python:3.9-slim

# 设置工作目录为/app
WORKDIR /app

# 复制所有项目文件到容器中
COPY . /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 创建必要的目录
RUN mkdir -p data models models/transformers_cache uploads

# 安装Python依赖（使用清华镜像加速）
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 设置环境变量
ENV PYTHONPATH=/app
ENV TRANSFORMERS_CACHE=/app/models/transformers_cache
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0

# 暴露端口
EXPOSE 8501

# 启动Streamlit应用
CMD ["streamlit", "run", "run_web.py"]