# EP14 · 多 Agent 工作流与交接

让调度员把计算问题交给数学专家，再用 trace 查看交接和计算结果。

本标签是从 Python 迁移代码整理的教学快照。[项目总览和完整配置](https://github.com/newdaysayhello951/agent_rust2py/blob/main/README.md)。

## 运行

首次运行时，从 [配置模板](.env.example) 创建 `.env` 并填写模型凭据。已有配置可继续使用。

```powershell
python -m agent_port ep14 transfer --trace
```

阅读 [本集实现](agent_port/ep14.py) 和 [本集测试](tests/test_ep14.py)。用 `git diff ep13 ep14` 对照上一集。

```powershell
python -m unittest discover -s tests -p test_ep14.py -v
```
