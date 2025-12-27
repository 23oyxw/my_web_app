@echo off
title 🐳 Docker 部署助手 - NLP情感分析系统
echo ========================================
echo 🚀 NLP情感分析系统 Docker 部署
echo ========================================
echo.

:check_docker
echo [1/5] 检查Docker环境...
docker --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Docker未运行，请先启动Docker Desktop
    echo.
    echo 请：
    echo 1. 双击桌面Docker图标启动
    echo 2. 等待Docker Desktop启动完成
    echo 3. 重新运行此脚本
    echo.
    pause
    exit /b 1
)
echo ✅ Docker已就绪: 
docker --version

:check_files
echo.
echo [2/5] 检查项目文件...
if not exist "Dockerfile" (
    echo ❌ 缺少Dockerfile文件
    goto create_dockerfile
)
if not exist "requirements.txt" (
    echo ❌ 缺少requirements.txt文件
    goto create_requirements
)
if not exist "run_web.py" (
    echo ❌ 缺少run_web.py文件
    echo 请确保有Web入口文件
    pause
    exit /b 1
)
echo ✅ 项目文件完整

:build_image
echo.
echo [3/5] 构建Docker镜像...
echo 这可能需要几分钟，请耐心等待...
docker build -t nlp-sentiment .
if errorlevel 1 (
    echo ❌ 镜像构建失败，请检查错误信息
    pause
    exit /b 1
)
echo ✅ 镜像构建完成

:stop_old_container
echo.
echo [4/5] 清理旧容器...
docker stop nlp-web 2>nul
docker rm nlp-web 2>nul
echo ✅ 清理完成

:run_container
echo.
echo [5/5] 启动Web应用...
docker run -d ^
  --name nlp-web ^
  -p 8501:8501 ^
  -v "%cd%\data:/app/data" ^
  -v "%cd%\models:/app/models" ^
  -v "%cd%\uploads:/app/uploads" ^
  -e PYTHONPATH=/app ^
  -e TRANSFORMERS_CACHE=/app/models/transformers_cache ^
  --restart unless-stopped ^
  nlp-sentiment

if errorlevel 1 (
    echo ❌ 容器启动失败
    pause
    exit /b 1
)

:wait_start
echo.
echo ⏳ 等待应用启动（约15秒）...
timeout /t 15 /nobreak >nul

:show_result
echo 📋 容器状态:
docker ps --filter "name=nlp-web"

echo.
echo ========================================
echo 🎉 部署完成！
echo.
echo 🌐 访问地址: http://localhost:8501
echo.
echo 📋 常用命令:
echo   查看日志: docker logs -f nlp-web
echo   停止应用: docker stop nlp-web
echo   重启应用: docker restart nlp-web
echo   删除应用: docker rm -f nlp-web
echo ========================================
echo.
pause
exit

:create_dockerfile
echo 正在创建Dockerfile...
echo FROM python:3.9-slim > Dockerfile
echo WORKDIR /app >> Dockerfile
echo COPY requirements.txt . >> Dockerfile
echo RUN pip install -r requirements.txt >> Dockerfile
echo COPY . . >> Dockerfile
echo CMD ["streamlit", "run", "run_web.py"] >> Dockerfile
echo ✅ Dockerfile已创建，请重新运行此脚本
pause
exit /b 1

:create_requirements
echo 正在创建requirements.txt...
echo streamlit>=1.28.0 > requirements.txt
echo pandas>=2.0.0 >> requirements.txt
echo transformers>=4.34.0 >> requirements.txt
echo torch>=2.0.0 >> requirements.txt
echo requests>=2.31.0 >> requirements.txt
echo ✅ requirements.txt已创建，请重新运行此脚本
pause
exit /b 1