# 异常体系

# HelloAgents基础异常类
class HelloAgentsException(Exception):
    pass

# LLM相关异常类
class LLMException(Exception):
    pass

# Agent相关异常类
class AgentException(Exception):
    pass

# Config配置异常类
class ConfigException(Exception):
    pass

# 工具相关异常类
class ToolException(Exception):
    pass