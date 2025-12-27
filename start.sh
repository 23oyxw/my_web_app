#!/bin/bash
echo "🚀 启动情感分析系统..."

# 检查Docker是否运行
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker未运行，请先启动Docker Desktop"
    exit 1
fi

# 构建并启动容器
echo "🔨 正在构建Docker镜像..."
docker-compose build

echo "🚀 正在启动服务..."
docker-compose up -d

echo "⏳ 等待服务启动..."
sleep 15

# 显示访问信息
echo ""
echo "🎉 启动完成！"
echo "========================"
echo "🌐 访问地址: http://localhost:8501"
echo "📊 查看日志: docker-compose logs -f"
echo "🛑 停止服务: docker-compose down"
echo "========================"