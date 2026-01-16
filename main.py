"""终端交互主程序"""

import os
import sys
import json
from dotenv import load_dotenv
from agent import ChatBIAgent

load_dotenv()


def print_banner():
    """打印欢迎横幅"""
    banner = """
    ╔═══════════════════════════════════════════════════════════╗
    ║                       OptimaxChatBI                       ║
    ╚═══════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_help():
    """打印帮助信息"""
    help_text = """
    使用说明：
    - 输入自然语言问题，智能体会自动分析意图并执行相应操作
    - 支持数据库查询、数据可视化、联网搜索等功能
    - 输入 'quit' 或 'exit' 退出程序
    - 输入 'help' 显示此帮助信息
    
    示例问题：
    - "查询所有客户信息"
    - "统计每个产品类别的销售数量，并用柱状图展示"
    - "最近一个月的订单总额是多少？"
    - "什么是人工智能？"（联网搜索）
    """
    print(help_text)


def save_echarts_config(config: dict, filename: str = None):
    """保存 ECharts 配置到文件"""
    if filename is None:
        filename = f"echarts_config_{len(os.listdir('outputs')) + 1 if os.path.exists('outputs') else 1}.json"
    
    os.makedirs("outputs", exist_ok=True)
    filepath = os.path.join("outputs", filename)
    
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    return filepath


def main():
    """主函数"""
    print_banner()
    
    # 检查环境变量
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("GOOGLE_API_KEY") and not os.getenv("DASHSCOPE_API_KEY"):
        print("❌ 错误: 请配置 OPENAI_API_KEY、GOOGLE_API_KEY 或 DASHSCOPE_API_KEY")
        print("   请在 .env 文件中配置 API 密钥")
        sys.exit(1)
    
    # 检查数据库
    db_path = os.getenv("DATABASE_PATH", "./data/example.db")
    if not os.path.exists(db_path):
        print(f"⚠️  警告: 数据库文件不存在: {db_path}")
        print("   正在创建示例数据库...")
        try:
            import subprocess
            import sys
            script_path = os.path.join(os.path.dirname(__file__), "data", "init_database.py")
            subprocess.run([sys.executable, script_path], check=True)
            if os.path.exists(db_path):
                print(f"✅ 示例数据库已创建: {db_path}")
            else:
                raise Exception("数据库文件未创建")
        except Exception as e:
            print(f"❌ 创建数据库失败: {str(e)}")
            print("   请运行: python data/init_database.py")
            sys.exit(1)
    
    # 初始化智能体
    try:
        print("🚀 正在初始化智能体...")
        # 用户指定是否使用网页搜索工具，默认关闭
        agent = ChatBIAgent(database_path=db_path, useWebSearch=False)
        print("✅ 智能体初始化成功！\n")
    except Exception as e:
        print(f"❌ 初始化智能体失败: {str(e)}")
        sys.exit(1)
    
    print_help()
    print("=" * 60)
    
    # 交互循环
    while True:
        try:
            user_input = input("\n💬 您: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ["quit", "exit", "退出"]:
                print("\n👋 再见！")
                break
            
            if user_input.lower() in ["help", "帮助"]:
                print_help()
                continue
            
            print("\n🤔 正在处理您的问题...")
            print("-" * 60)
            
            # 运行智能体
            response = agent.run(user_input)
            
            print("-" * 60)
            print(f"\n🤖 助手: {response}")
            
            # 检查响应中是否包含 ECharts 配置
            if "echarts" in response.lower() or "图表" in response.lower():
                # 尝试从响应中提取 JSON 配置
                try:
                    # 简单的 JSON 提取（实际应用中可能需要更复杂的解析）
                    if "{" in response and "}" in response:
                        start_idx = response.find("{")
                        end_idx = response.rfind("}") + 1
                        json_str = response[start_idx:end_idx]
                        config = json.loads(json_str)
                        if "series" in config or "xAxis" in config:
                            filepath = save_echarts_config(config)
                            print(f"\n📊 ECharts 配置已保存到: {filepath}")
                except:
                    pass
            
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {str(e)}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
