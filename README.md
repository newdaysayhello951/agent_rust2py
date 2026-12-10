# EP11 · 长期任务记忆

把完成任务的方法提炼后存入 SQLite，再用向量检索相关经验。

本标签是从 Python 迁移代码整理的教学快照。[项目总览和完整配置](https://github.com/newdaysayhello951/agent_rust2py/blob/main/README.md)。

## 运行

首次运行时，从 [配置模板](.env.example) 创建 `.env` 并填写模型凭据。已有配置可继续使用。

```powershell
python -m agent_port ep11 agent "请计算 19 × 23" --remember
```

阅读 [本集实现](agent_port/ep11.py) 和 [本集测试](tests/test_ep11.py)。用 `git diff ep10 ep11` 对照上一集。

```powershell
python -m unittest discover -s tests -p test_ep11.py -v
```
