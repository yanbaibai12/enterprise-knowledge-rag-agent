"""
测试前端页面的简单脚本
"""
import uvicorn
from main import app

if __name__ == "__main__":
    print("启动前端测试服务器...")
    print("访问地址: http://127.0.0.1:8000")
    print("按 Ctrl+C 停止服务器")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)