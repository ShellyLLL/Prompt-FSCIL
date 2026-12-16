# 实验 01：官方全会话原型中心数对比

前一轮伪 S0–S2 验证不用于本实验或确定默认 M。这里每组用已有 `train.py`，从正式 S0 开始，使用原始训练集、正式会话索引和官方测试集。不开中途分数门槛，不提前结束；不更换骨干、Prompt、校准器或检查点选择规则。

| 数据集 | 会话 | 传给 train.py 的训练数据根 |
|---|---|---|
| CUB-200 | S0–S10 | `/data/lx/fscil/data/CUB_200_2011` |
| CIFAR-100 | S0–S8 | `/data/lx/fscil/data/CIFAR_100` |
| miniImageNet | S0–S8 | `/data/lx/fscil/data` |

每个数据集分别从头训练 M=2、4、8、16、32、64，共 18 组，不共享模型或校准检查点。默认统一 Base 20 epoch、每个增量会话 10 epoch、种子 1；用 EB/additive 校准，校准 200 个 episode，Support/Reference/Query 为 5/10/5，方差匹配及两个历史约束权重均为 0.1。保持其它原分支设置一致。

```bash
# 在 feature/prompt-test 的仓库根目录运行
python run_script/prompt_m_official.py \
  --dataroot /data/lx/fscil/data \
  --out ./runs/prompt_m_official_seed1 \
  --dataset all --m 2 4 8 16 32 64 \
  --epochs-base 20 --epochs-new 10 --seed 1 --gpu 0
```

支持 `--index-list-root`（默认是数据总目录下的 `index_list`），以及 `--batch-size`。可改共同 epoch 设置，但不要把不同设置的结果混在同一张敏感性表中。`--plan-only` 只写命令，不检查真实数据，也不训练。输出目录必须是新目录；单组失败后会继续后续组，批次最终返回非零退出码，可用 `--dataset` 和 `--m` 指定失败组到新目录重跑。

- 顶层 `official_matrix.csv`：逐会话准确率、AA、PD、末会话准确率、原型存储、校准选中步数、运行状态和日志位置，逐组更新。
- 每组保存 `console.log`、`command.json`、`matrix_result.json`，同时保留训练器逐会话 CSV/JSON、校准诊断、配置和检查点。缺任一官方会话的任务不会标成完成。
- 这是官方测试集上的完整敏感性对比。若根据该表选 M，不应将同一批测试结果称为对所选 M 的独立验证。选中校准步为 0 时照实记录，不强制使用非零步。
