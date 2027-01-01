# LangGraph Checkpointer 恢复实验

排查恢复失败时，先对照下面这张表。

| 现象 | 最可能的原因 | 怎么确认 | 处理 |
| --- | --- | --- | --- |
| 重试后重复扣款 / 重复发货 | 没有 checkpointer，或换了 `thread_id` 后重新传了原始输入 | 看 `get_state(config).next` 是否指向失败节点 | 沿用同一 `thread_id`，用 `invoke(None, config)` 恢复（实验 1、8） |
| 恢复时抛 `No checkpointer set` | 编译图时没有传 checkpointer | `graph.checkpointer` 是否为 `None` | `compile(checkpointer=...)`（实验 8） |
| 恢复时抛 `Checkpointer requires ... 'configurable' keys` | 配置里缺少 `thread_id` | 检查 `config["configurable"]` | 每次调用都带 `thread_id`（实验 8） |
| 进程重启后恢复不了 | 使用了 `InMemorySaver` | 看 checkpointer 类型 | 换成持久化后端（实验 2） |
| 重启后恢复，已完成的步骤又被执行 | 把 `thread_id` 写成随机值，重启后对不上 | 对比崩溃前后使用的 `thread_id` | `thread_id` 用业务主键（如订单号）派生（实验 2） |
| 恢复后同一个节点的副作用重复了 | 失败的节点会被重跑，副作用不幂等 | 在副作用接口侧查重复记录 | 加幂等键（实验 4） |
| 人工审批后邮件发了两次 | `interrupt()` 之前有副作用 | 看节点里 `interrupt()` 之前的代码 | 副作用移到 `interrupt()` 之后或拆成独立节点（实验 5） |
| 超时之后没有自动重试 | `RetryPolicy` 默认不重试 `TimeoutError` | 在 `retry_on` 里加上该类型 | 显式写 `retry_on=TimeoutError`（实验 7） |
| 重放历史 checkpoint 后出现新的副作用 | 重放会重新执行后续节点 | 看重放前后的账本 | 在隔离环境重放，或先让副作用幂等（实验 6） |

## 失败与回滚

- **回滚方式：** checkpoint 不会“撤销”副作用，只能让流程不再前进。真正的回滚要靠业务侧的补偿动作（退款、撤销发货），并且补偿动作自己也要幂等。
- **清理：** 已经确认放弃的线程，在持久化后端里按 `thread_id` 删除对应数据，避免数据库无限增长。官方 Checkpointers 页面介绍了 `delete_thread` / `adelete_thread` 接口。
- **上线前测试：** 为每个有副作用的节点写一条测试——在它返回之前注入一次失败，恢复之后断言外部系统里只有一份结果。实验 4 就是这个测试的最小形态。
- **不要依赖文中的数字：** 版本升级可能改变默认值（例如 `RetryPolicy` 的默认策略），请在当前版本下重新跑一遍对应实验。
