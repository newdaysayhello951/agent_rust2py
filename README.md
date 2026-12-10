# EP10 · 多轮会话与工具确认

在终端里连续追问，并观察删除操作执行前的确认。

本标签是从 Python 迁移代码整理的教学快照。[项目总览和完整配置](https://github.com/newdaysayhello951/agent_rust2py/blob/main/README.md)。

## 运行

首次运行时，从 [配置模板](.env.example) 创建 `.env` 并填写模型凭据。已有配置可继续使用。

```powershell
python -m agent_port ep10 chat
```

阅读 [本集实现](agent_port/ep10.py) 和 [本集测试](tests/test_ep10.py)。用 `git diff ep09 ep10` 对照上一集。

```powershell
python -m unittest discover -s tests -p test_ep10.py -v
```
