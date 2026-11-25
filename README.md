# pairwise-kart-drift-boost

## 领域

游戏、图形与多媒体

## 主题

卡丁车漂移蓄力分级

## 说明

输入归一化、加速延后一步与接触冲量摩擦。

初始状态下 `gameplay/kart_drift_boost.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
