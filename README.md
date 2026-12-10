# EP12 · 计划、反思与重新规划

观察搜索失败后的反思、更新计划和最终回答。

本标签是从 Python 迁移代码整理的教学快照。[项目总览和完整配置](https://github.com/newdaysayhello951/agent_rust2py/blob/main/README.md)。

## 运行

首次运行时，从 [配置模板](.env.example) 创建 `.env` 并填写模型凭据。已有配置可继续使用。

```powershell
python -m agent_port ep12 research "查找 Python pathlib 的使用说明。" --trace
```

阅读 [本集实现](agent_port/ep12.py) 和 [本集测试](tests/test_ep12.py)。用 `git diff ep11 ep12` 对照上一集。

```powershell
python -m unittest discover -s tests -p test_ep12.py -v
```
