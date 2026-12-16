# 实验 01：类内原型中心数 M（小规模验证）

> 已废弃：本页的短程伪验证及其结果不用于实验 01 或确定默认 M。请使用[官方全会话实验](PROMPT_M_OFFICIAL.md)。

## 问题与不变项

用同一方法、同一数据划分比较 **M = 2、4、8、16、32、64**。每个数据集单种子 6 组，共 **18 次独立训练**。每组从头运行伪 S0，再拟合校准器和更新 S1、S2 的 Prompt；不复用其他 M 的模型状态。保留冻结的 ImageNet-21K ViT-B/16、双分支原型、EB/additive 校准和原有历史保持机制。方差匹配、位置保持、关系保持三个权重都固定为 0.1。验证脚本仅复用训练器，正式 `train.py` 的默认入口和协议不变。

## 从训练侧构造验证协议

| 数据集 | 可采样池 | 伪 S0 | 伪 S1 / S2 | 每个新类 |
|---|---:|---:|---:|---:|
| CUB-200 | 正式 S0 的 100 个训练类 | 50 类 | 各 10 类 | 5 Support + 5 Query |
| CIFAR-100 | 正式 S0 的 60 个训练类 | 30 类 | 各 5 类 | 5 Support + 5 Query |
| miniImageNet | 正式 S0 的 60 个训练类 | 30 类 | 各 5 类 | 5 Support + 5 Query |

只读训练图片或 CIFAR 官方训练文件；不调用正式测试数据集、会话索引或测试指标。每个伪基类留 5 张 Query，另外抽最多 25 张用于伪 S0 训练；至少保留 20 张，以容纳校准内部每类互不重叠的 5 Support / 10 Reference / 5 Query。官方训练/测试的 CUB 划分元数据仅用于筛训练样本。miniImageNet 类序来自 train.csv；CIFAR 使用原始 fine labels。伪增量类别在伪 S0 和校准拟合、校准模型选择中完全不出现；一律只在所属会话用 5 张 Support 学习，外部 Query 只做评价。旧类的固定 Query 会在后续会话继续计入全类评价。每个数据集在所有 M 上复用同一 split seed、类别顺序和样本清单。

## 运行

在仓库根目录、具备原分支依赖和预训练权重的训练服务器运行。`--dataroot /data/lx/fscil/data` 可直接识别服务器上的目录：

- CUB: `/data/lx/fscil/data/CUB_200_2011/CUB_200_2011/`，其中含 `images/` 和标注文件。
- CIFAR: `/data/lx/fscil/data/CIFAR_100/cifar-100-python/train`。
- miniImageNet: `/data/lx/fscil/data/miniimagenet/`，优先读取 `train.csv`，也支持 `split/train.csv`。

单跑 CUB 或 CIFAR 时，`--dataroot` 也可分别指向 `/data/lx/fscil/data/CUB_200_2011` 或 `/data/lx/fscil/data/CIFAR_100`。无需移动或重命名数据。

```bash
git fetch origin feature/prompt-test
git switch --track origin/feature/prompt-test  # 已有本地分支时改用 git switch feature/prompt-test

# 数据、类别和划分预检；不加载模型。
python run_script/prompt_m_sensitivity.py \
  --dataroot /data/lx/fscil/data --out ./runs/prompt_m_plan --plan-only

# 可选：三数据集各做一个极短端到端检查（不用于选参）。
python run_script/prompt_m_sensitivity.py \
  --dataroot /data/lx/fscil/data --out ./runs/prompt_m_smoke --m 16 --gpu 0 --smoke

# 正式的训练侧小规模验证：三个数据集、六档 M。
python run_script/prompt_m_sensitivity.py \
  --dataroot /data/lx/fscil/data --out ./runs/prompt_m_validation_seed1 \
  --dataset all --m 2 4 8 16 32 64 --seed 1 --split-seed 1 --gpu 0
```

输出根目录须为新目录，避免覆盖。如果某组失败，批量任务继续、最终返回非零退出码；用新目录配合 `--dataset` / `--m` 单独重跑。重跑保持 split seed、训练种子及其它训练设置一致，核对划分清单相同。GPU 显存紧张时可用 `--batch-size 32`，同一轮所有 M 保持一致。

## 日志与选值

- 顶层：`matrix_config.json`（Git commit、种子、网格）、每个数据集的 `*_split.json`（原始类/重映射类、逐样本角色）、`validation_matrix.csv`（S0/S1/S2、AA、PD、原型存储、耗时、状态）。
- 每组独立目录：`command.json`、`console.log`、`validation_result.json`；训练器另保存 config、JSONL、逐会话 CSV/JSON、校准诊断、混淆矩阵和检查点。
- 以伪 S0–S2 全已见类的宏平均 AA 为主要指标，同时看 S2、PD、新旧类精度及存储。若三数据集共用一个 M，先预先约定以三个验证 AA 的等权平均为主；接近时复核第二个划分/种子，并比较内存。不要从一次单种子小验证直接宣称普适最优。
- 此处的 AA/PD 都是伪会话验证结果，不是正式 FSCIL 主表成绩。锁定 M 后，使用原 `train.py` 从正式 S0 重新训练，再按完整协议评估。
