# 工具注册表

from typing import Optional, Any, Callable
from .base import Tool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._functions: dict[str, dict[str, Any]] = {}

    # 注册Tool对象
    def register_tool(self, tool: Tool, auto_expand: bool = True):
        # 检查工具是否可展开
        if auto_expand and hasattr(tool, "expandable") and tool.expandable:
            expanded_tools = tool.get_expanded_tools()
            if expanded_tools:
                for sub_tool in expanded_tools:
                    if sub_tool.name in self._tools:
                        print(f"警告：工具 {sub_tool.name} 已存在，将被覆盖")
                    self._tools[sub_tool.name] = sub_tool
                print(f"工具 {tool.name} 已展开为 {len(expanded_tools)} 个独立工具")
                return

        # 普通工具或不可展开的工具
        if tool.name in self._tools:
            print(f"警告：工具 {tool.name} 已存在，将被覆盖")

        self._tools[tool.name] = tool
        print(f"工具 {tool.name} 已注册")

    # 直接注册函数作为工具
    def register_function(self, name: str, description: str, function: Callable[[str], str]):
        if name in self._functions:
            print(f"警告：工具 {name} 已存在，将被覆盖")

        self._functions[name] = {
            "description": description,
            "function": function
        }
        print(f"工具 {name} 已注册")

    # 注销工具
    def unregister(self, name: str):
        if name in self._tools:
            del self._tools[name]
            print(f"工具 '{name}' 已注销。")
        elif name in self._functions:
            del self._functions[name]
            print(f"工具 '{name}' 已注销。")
        else:
            print(f"⚠️工具 '{name}' 不存在。")

    # 获取Tool对象
    def get_tool(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    # 获取工具函数
    def get_function(self, name: str) -> Optional[Callable]:
        func_info = self._functions.get(name)
        return func_info["func"] if func_info else None

    # 执行工具
    def execute_tool(self, name: str, input_text: str) -> str:
        # 优先查找Tool对象
        if name in self._tools:
            tool = self._tools[name]
            try:
                # 简化参数传递，直接传入字符串
                return tool.run({"input": input_text})
            except Exception as e:
                return f"错误：执行工具 '{name}' 时发生异常: {str(e)}"

        # 查找函数工具
        elif name in self._functions:
            func = self._functions[name]["func"]
            try:
                return func(input_text)
            except Exception as e:
                return f"错误：执行工具 '{name}' 时发生异常: {str(e)}"

        else:
            return f"错误：未找到名为 '{name}' 的工具。"

    # 获取所有可用工具的格式化描述字符串
    def get_tools_description(self) -> str:
        descriptions = []

        # Tool对象描述
        for tool in self._tools.values():
            descriptions.append(f"- {tool.name}: {tool.description}")

        # 函数工具描述
        for name, info in self._functions.items():
            descriptions.append(f"- {name}: {info['description']}")

        return "\n".join(descriptions) if descriptions else "暂无可用工具"

    def list_tools(self) -> list[str]:
        return list(self._tools.keys()) + list(self._functions.keys())

    def get_all_tools(self) -> list[Tool]:
        return list(self._tools.values())

    # 清空所有工具
    def clear(self):
        self._tools.clear()
        self._functions.clear()
        print("所有工具已清空。")

# 全局工具注册表
global_registry = ToolRegistry()