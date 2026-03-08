import os
import autogen
from dotenv import load_dotenv

# 1. 配置环境
# 加载 .env 文件
load_dotenv(override=True)

# 构建 AutoGen 的配置列表
# AutoGen 可以自动从 json 文件加载，也可以像这样直接构建
llm_config = {
    "config_list": [{
        "model": os.getenv("LLM_MODEL_ID", "gpt-3.5-turbo"),
        "api_key": os.getenv("LLM_API_KEY"),
        "base_url": os.getenv("LLM_BASE_URL"),
    }],
    "temperature": 0,  # 代码生成通常需要较低的温度
}

# 2. 定义智能体 (Agents)

# 用户代理 (UserProxy)：代表用户，负责下达指令和执行代码
user_proxy = autogen.UserProxyAgent(
    name="UserProxy",
    human_input_mode="TERMINATE", # 在需要人类反馈时（如遇到ERROR）请求输入，或者在TERMINATE时停止
    max_consecutive_auto_reply=10,
    is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE"),
    code_execution_config={
        "work_dir": "coding", # 代码执行目录
        "use_docker": False,  # 本地开发通常设为 False, 生产环境建议 True
    },
    llm_config=False, # 用户代理通常不需要 LLM，它只是执行者和发令者
    system_message="""Reply TERMINATE if the task has been solved to full satisfaction.
Otherwise, reply CONTINUE, or the reason why the task is not solved yet."""
)

# 产品经理 (ProductManager)：负责定义需求
product_manager = autogen.AssistantAgent(
    name="ProductManager",
    llm_config=llm_config,
    system_message="""你是一位经验丰富的产品经理。
你的职责是：
1. 分析用户需求。
2. 将需求转化为清晰的功能列表。
3. 审核工程师完成的代码是否符合需求。
如果不符合，提出具体的修改意见。"""
)

# 工程师 (Engineer)：负责编写代码
engineer = autogen.AssistantAgent(
    name="Engineer",
    llm_config=llm_config,
    system_message="""你是一位熟练的 Python 工程师。
你的职责是：
1. 根据产品经理的需求编写代码。
2. 你能编写 Python 脚本，并将其放在 markdown 代码块中，例如：
```python
print('hello')
```
3. 如果代码运行报错，你需要根据报错信息修复代码。
4. 完成所有功能后，请输出完整的最终代码。"""
)

# 3. 定义群聊 (GroupChat)
# 将所有智能体拉入同一个群组
groupchat = autogen.GroupChat(
    agents=[user_proxy, product_manager, engineer], 
    messages=[], 
    max_round=12 # 防止死循环，设置最大对话轮次
)

# 4. 定义群聊管理器 (Manager)
# 管理器负责从群里选择下一个发言人
manager = autogen.GroupChatManager(groupchat=groupchat, llm_config=llm_config)

# 5. 开始协作
# 用户发起任务
if __name__ == "__main__":
    task = "请帮我写一个简单的贪吃蛇游戏（Snake Game），使用 Python 的 pygame 库。"
    
    print(f"🚀 发起任务: {task}")
    user_proxy.initiate_chat(
        manager,
        message=task,
    )
