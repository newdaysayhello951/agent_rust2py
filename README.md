# EP06 · MCP 与记账 API

观察 Agent 如何发现记账工具，以及如何用 UUID 定位一笔账目。

本标签是从 Python 迁移代码整理的教学快照。[项目总览和完整配置](https://github.com/newdaysayhello951/agent_rust2py/blob/main/README.md)。

## 运行

首次运行时，从 [配置模板](.env.example) 创建 `.env` 并填写模型凭据。已有配置可继续使用。

```powershell
python -m agent_port ep06 mcp
```

在另一个终端运行 `python -m agent_port.expense_api --port 3000`，再体验真实账目操作。

阅读 [本集实现](agent_port/ep06.py) 和 [本集测试](tests/test_ep06.py)。用 `git diff ep05 ep06` 对照上一集。

```powershell
python -m unittest discover -s tests -p test_ep06.py -v
```
