# 深度学习量化交易系统 — 架构设计文档

> **版本**: v1.0  
> **目标**: 从 LightGBM 多因子选股逐步演进到 LSTM 时序预测、RL 仓位管理，最终接入港股数据的完整量化系统  
> **技术栈**: Qlib · LightGBM · PyTorch (LSTM) · FinRL · FutuOpenD  

---

## 0. 系统全景

```
┌─────────────────────────────────────────────────────────────────────┐
│                         统一调度层 (Orchestrator)                     │
│   config.yaml  ──▶  Pipeline Runner  ──▶  日志 / 报告 / 告警         │
└────────┬──────────────────┬──────────────────┬──────────────────┬────┘
         │                  │                  │                  │
   ┌─────▼─────┐     ┌─────▼─────┐     ┌─────▼──────┐    ┌─────▼─────┐
   │ Phase 1   │     │ Phase 2   │     │ Phase 3    │    │ Phase 4   │
   │ LightGBM  │     │ LSTM      │     │ FinRL      │    │ OpenD     │
   │ 多因子     │     │ 时序模型   │     │ RL 仓位    │    │ 港股扩展   │
   │ (Qlib)    │     │ (PyTorch) │     │ 管理       │    │ (Futu)    │
   └─────┬─────┘     └─────┬─────┘     └─────┬──────┘    └─────┬─────┘
         │                  │                  │                  │
   ┌─────▼──────────────────▼──────────────────▼──────────────────▼────┐
   │                      数据层 (Data Layer)                          │
   │  Qlib A股数据  │  自定义因子库  │  FutuOpenD 港股  │  统一存储      │
   └──────────────────────────────────────────────────────────────────┘
```

---

## 1. 项目结构

```
dl-quant/
├── config/
│   ├── base.yaml              # 全局参数（回测区间、资金、手续费）
│   ├── phase1_lgbm.yaml       # LightGBM 超参
│   ├── phase2_lstm.yaml       # LSTM 超参
│   ├── phase3_rl.yaml         # RL 环境与智能体参数
│   └── phase4_hk.yaml         # 港股数据源配置
│
├── data/
│   ├── raw/                   # 原始行情数据
│   ├── processed/             # 清洗 & 对齐后数据
│   ├── factors/               # 因子矩阵（pkl / parquet）
│   └── hk/                    # 港股增量数据
│
├── src/
│   ├── data_layer/
│   │   ├── qlib_provider.py   # Qlib 数据接口
│   │   ├── futu_provider.py   # FutuOpenD 数据接口
│   │   ├── factor_engine.py   # 因子计算引擎
│   │   └── universe.py        # 股票池管理（A股 + 港股）
│   │
│   ├── phase1_lgbm/
│   │   ├── features.py        # 因子工程（Alpha158 + 自定义）
│   │   ├── model.py           # LightGBM 训练 & 推理
│   │   ├── signal.py          # 信号生成（IC/IR 分析）
│   │   └── strategy.py        # TopK 选股策略
│   │
│   ├── phase2_lstm/
│   │   ├── dataset.py         # 时序样本构建（滑窗）
│   │   ├── model.py           # LSTM / GRU / Transformer
│   │   ├── trainer.py         # 训练循环 + 早停
│   │   └── signal.py          # 时序信号 → 排序
│   │
│   ├── phase3_rl/
│   │   ├── env.py             # 交易环境（Gym 接口）
│   │   ├── agent.py           # PPO / A2C / SAC 智能体
│   │   ├── reward.py          # 奖励函数设计
│   │   └── portfolio.py       # 仓位管理模块
│   │
│   ├── phase4_hk/
│   │   ├── connector.py       # OpenD 连接 & 订阅
│   │   ├── sync.py            # A+H 数据对齐
│   │   └── ah_premium.py      # AH 溢价因子
│   │
│   ├── backtest/
│   │   ├── engine.py          # 回测引擎
│   │   ├── analyzer.py        # 绩效分析
│   │   └── risk.py            # 风险控制模块
│   │
│   └── utils/
│       ├── logger.py
│       ├── metrics.py         # Sharpe / MaxDD / Calmar
│       └── visualize.py       # 净值曲线 & 因子分析图
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_factor_analysis.ipynb
│   ├── 03_model_comparison.ipynb
│   └── 04_rl_training.ipynb
│
├── tests/
│   ├── test_factors.py
│   ├── test_backtest.py
│   └── test_env.py
│
├── scripts/
│   ├── init_qlib.sh           # 一键初始化 Qlib 数据
│   ├── run_phase1.py
│   ├── run_phase2.py
│   ├── run_phase3.py
│   └── run_phase4.py
│
├── requirements.txt
├── Makefile
└── README.md
```

---

## 2. Phase 1 — Qlib + LightGBM 多因子策略（1-2 周）

### 2.1 目标

用 Qlib 内置数据 + Alpha158 因子集，跑通一个完整的「因子 → 模型 → 信号 → 选股 → 回测」闭环，作为整个系统的 **baseline**。

### 2.2 环境初始化

```bash
# 安装核心依赖
pip install pyqlib lightgbm

# 下载 A 股日频数据（沪深300 + 中证500）
python -m qlib.run.get_data qlib_data --target_dir ~/.qlib/qlib_data/cn_data --region cn

# 初始化 Qlib
python -c "
import qlib
qlib.init(provider_uri='~/.qlib/qlib_data/cn_data', region_type='cn')
print('Qlib 初始化成功')
"
```

### 2.3 因子工程

```python
# src/phase1_lgbm/features.py

"""
因子体系分 5 大类，共 158+ 个因子 (Alpha158)
在此基础上可追加自定义因子
"""

ALPHA158_GROUPS = {
    "价量因子": [
        "KMID",    # (close-open)/open
        "KLEN",    # (high-low)/open
        "KMID2",   # (close-open)/(high-low)
        "KUP",     # (high-max(open,close))/(high-low)
        "KUP2",    # (high-max(open,close))/open
        "KLOW",    # (min(open,close)-low)/(high-low)
        "KSFT",    # (2*close-high-low)/open
        "KSFT2",   # (2*close-high-low)/(high-low)
    ],
    "收益率因子": [
        "ROC5", "ROC10", "ROC20", "ROC60",  # N日收益率
        "MA5/close", "MA10/close",           # 均线偏离
    ],
    "波动率因子": [
        "STD5", "STD10", "STD20", "STD60",  # N日波动率
        "VSTD5", "VSTD10", "VSTD20",        # 成交量波动率
    ],
    "换手率因子": [
        "TURN5", "TURN10", "TURN20",        # N日平均换手率
        "TURN5/TURN20",                      # 换手率变化
    ],
    "技术指标因子": [
        "RSI12", "RSI24",                   # RSI
        "MACD_DIFF", "MACD_DEA",            # MACD
        "BOLL_UP", "BOLL_DOWN",             # 布林带
    ],
}

CUSTOM_FACTORS = {
    "波动率调整动量": "ROC20 / STD20",
    "量价背离":       "CORR(close, volume, 10)",
    "资金流强度":     "(close - low) / (high - low) * volume",
    "日内振幅比":     "STD(high/low - 1, 20)",
}
```

### 2.4 模型配置

```yaml
# config/phase1_lgbm.yaml

data:
  instruments: "csi500"
  train_period: ["2015-01-01", "2020-12-31"]
  valid_period: ["2021-01-01", "2021-12-31"]
  test_period:  ["2022-01-01", "2023-12-31"]
  label:
    name: "Ref($close, -5) / $close - 1"   # 5日收益率
    horizon: 5

model:
  class: LGBMRegressor
  params:
    n_estimators: 2000
    learning_rate: 0.05
    max_depth: 8
    num_leaves: 128
    subsample: 0.8
    colsample_bytree: 0.8
    reg_alpha: 0.1
    reg_lambda: 1.0
    min_child_samples: 50
    early_stopping_rounds: 100

strategy:
  topk: 50                    # 持仓数量
  n_drop: 5                   # 每期最多换仓数
  rebalance_freq: "weekly"    # 调仓频率
  commission: 0.0015          # 单边手续费 0.15%
  slippage: 0.001             # 滑点 0.1%
```

### 2.5 核心训练流程

```python
# src/phase1_lgbm/model.py

import lightgbm as lgb
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import Alpha158

class LGBMAlphaModel:
    """LightGBM 多因子模型"""

    def __init__(self, config):
        self.config = config
        self.model = None

    def prepare_data(self):
        """利用 Qlib Handler 自动计算 Alpha158 因子"""
        handler = Alpha158(
            instruments=self.config["data"]["instruments"],
            start_time=self.config["data"]["train_period"][0],
            end_time=self.config["data"]["test_period"][1],
            label=self.config["data"]["label"],
        )
        dataset = DatasetH(handler,
            segments={
                "train": self.config["data"]["train_period"],
                "valid": self.config["data"]["valid_period"],
                "test":  self.config["data"]["test_period"],
            }
        )
        return dataset

    def train(self, dataset):
        """训练 LightGBM 模型"""
        train_data = dataset.prepare("train", col_set=["feature", "label"])
        valid_data = dataset.prepare("valid", col_set=["feature", "label"])

        X_train, y_train = train_data["feature"], train_data["label"]
        X_valid, y_valid = valid_data["feature"], valid_data["label"]

        dtrain = lgb.Dataset(X_train, label=y_train)
        dvalid = lgb.Dataset(X_valid, label=y_valid)

        params = self.config["model"]["params"]
        self.model = lgb.train(
            params,
            dtrain,
            valid_sets=[dvalid],
            callbacks=[
                lgb.early_stopping(params.pop("early_stopping_rounds", 100)),
                lgb.log_evaluation(period=50),
            ],
        )
        return self.model

    def predict(self, dataset, segment="test"):
        """生成预测信号"""
        test_data = dataset.prepare(segment, col_set=["feature", "label"])
        X_test = test_data["feature"]
        predictions = self.model.predict(X_test)
        return predictions

    def analyze_factors(self, dataset):
        """因子重要性 & IC 分析"""
        importance = self.model.feature_importance(importance_type="gain")
        feature_names = dataset.prepare("train", col_set=["feature"])["feature"].columns
        factor_importance = sorted(
            zip(feature_names, importance), key=lambda x: -x[1]
        )
        return factor_importance
```

### 2.6 选股策略与回测

```python
# src/phase1_lgbm/strategy.py

class TopKStrategy:
    """基于模型打分的 TopK 选股策略"""

    def __init__(self, config):
        self.topk = config["strategy"]["topk"]
        self.n_drop = config["strategy"]["n_drop"]
        self.rebalance_freq = config["strategy"]["rebalance_freq"]

    def generate_portfolio(self, predictions, current_holdings):
        """
        生成目标持仓:
        1. 按预测分数降序排列
        2. 保留已持有且排名仍在 topk+n_drop 内的
        3. 新增排名最高的补满 topk
        """
        ranked = predictions.sort_values(ascending=False)
        top_candidates = ranked.head(self.topk + self.n_drop).index.tolist()

        # 保留策略：减少不必要换手
        keep = [s for s in current_holdings if s in top_candidates]
        need = self.topk - len(keep)
        new_picks = [s for s in ranked.index if s not in keep][:need]

        target = keep + new_picks
        # 等权分配
        weights = {s: 1.0 / len(target) for s in target}
        return weights
```

### 2.7 Phase 1 验收标准

| 指标 | 基准要求 | 说明 |
|------|---------|------|
| IC 均值 | > 0.03 | 因子预测能力的基础门槛 |
| ICIR | > 0.3 | IC 的稳定性 |
| 年化收益 | 跑赢基准 5%+ | 相对 CSI500 的超额收益 |
| 最大回撤 | < 25% | 风控底线 |
| 换手率 | < 300% 年化 | 控制交易成本 |
| 回测完整性 | 无未来函数 | 严格时间切分，无数据泄漏 |

---

## 3. Phase 2 — LSTM 时序模型（1 个月）

### 3.1 目标

用 LSTM 捕捉因子序列的时间依赖关系，替换 LightGBM 成为信号生成模块。与 Phase 1 共用因子层和回测层。

### 3.2 时序样本构建

```python
# src/phase2_lstm/dataset.py

import torch
from torch.utils.data import Dataset, DataLoader

class TimeSeriesDataset(Dataset):
    """
    将每只股票的因子序列切成固定长度窗口
    输入: (batch, seq_len, n_features)
    标签: (batch, 1) — 未来 N 日收益率
    """

    def __init__(self, factor_df, label_series, seq_len=20):
        """
        factor_df:    MultiIndex DataFrame (datetime, instrument) → features
        label_series: 对齐的 label
        seq_len:      回看窗口天数
        """
        self.seq_len = seq_len
        self.samples = []
        self.labels = []

        for instrument in factor_df.index.get_level_values(1).unique():
            inst_data = factor_df.xs(instrument, level=1)
            inst_label = label_series.xs(instrument, level=1)

            # 时间对齐
            common_idx = inst_data.index.intersection(inst_label.index)
            inst_data = inst_data.loc[common_idx]
            inst_label = inst_label.loc[common_idx]

            values = inst_data.values   # shape: (T, F)
            labels = inst_label.values  # shape: (T,)

            for i in range(self.seq_len, len(values)):
                self.samples.append(values[i - self.seq_len : i])
                self.labels.append(labels[i])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = torch.FloatTensor(self.samples[idx])  # (seq_len, n_features)
        y = torch.FloatTensor([self.labels[idx]])  # (1,)
        return x, y


def create_dataloaders(factor_df, label_series, config):
    """按时间切分 train/valid/test，生成 DataLoader"""
    # 按日期切分，严禁打乱时间顺序
    train_mask = factor_df.index.get_level_values(0) <= config["train_end"]
    valid_mask = (
        (factor_df.index.get_level_values(0) > config["train_end"])
        & (factor_df.index.get_level_values(0) <= config["valid_end"])
    )
    test_mask = factor_df.index.get_level_values(0) > config["valid_end"]

    datasets = {
        "train": TimeSeriesDataset(factor_df[train_mask], label_series[train_mask], config["seq_len"]),
        "valid": TimeSeriesDataset(factor_df[valid_mask], label_series[valid_mask], config["seq_len"]),
        "test":  TimeSeriesDataset(factor_df[test_mask],  label_series[test_mask],  config["seq_len"]),
    }

    loaders = {
        k: DataLoader(v, batch_size=config["batch_size"],
                       shuffle=(k == "train"), num_workers=4, pin_memory=True)
        for k, v in datasets.items()
    }
    return loaders
```

### 3.3 模型架构

```python
# src/phase2_lstm/model.py

import torch
import torch.nn as nn

class LSTMAlphaModel(nn.Module):
    """
    双层 LSTM + Attention + 全连接
    输入: (batch, seq_len, n_features)
    输出: (batch, 1)  预测收益率
    """

    def __init__(self, n_features, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()

        # 特征标准化
        self.bn = nn.BatchNorm1d(n_features)

        # 双层 LSTM
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=False,
        )

        # 时间注意力
        self.attention = TemporalAttention(hidden_size)

        # 输出头
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        batch_size, seq_len, n_feat = x.shape

        # BatchNorm 要求 (batch, features) → 展开再折回
        x = x.reshape(-1, n_feat)
        x = self.bn(x)
        x = x.reshape(batch_size, seq_len, n_feat)

        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_size)

        # 注意力池化
        context = self.attention(lstm_out)  # (batch, hidden_size)

        # 预测
        out = self.head(context)  # (batch, 1)
        return out


class TemporalAttention(nn.Module):
    """对 LSTM 各时间步输出做加权汇聚"""

    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, lstm_out):
        # lstm_out: (batch, seq_len, hidden_size)
        scores = self.v(torch.tanh(self.W(lstm_out)))  # (batch, seq_len, 1)
        weights = torch.softmax(scores, dim=1)          # (batch, seq_len, 1)
        context = (weights * lstm_out).sum(dim=1)        # (batch, hidden_size)
        return context
```

### 3.4 训练配置

```yaml
# config/phase2_lstm.yaml

data:
  instruments: "csi500"
  train_end: "2020-12-31"
  valid_end: "2021-12-31"
  test_start: "2022-01-01"
  seq_len: 20          # 回看 20 个交易日
  batch_size: 512
  label_horizon: 5     # 预测 5 日收益率

model:
  n_features: 158       # Alpha158 因子数
  hidden_size: 128
  num_layers: 2
  dropout: 0.3

training:
  epochs: 100
  lr: 0.001
  weight_decay: 0.0001
  scheduler: "cosine"
  patience: 15          # 早停轮数
  loss: "mse"           # 可切换为 IC_loss
  gradient_clip: 1.0
  device: "cuda"
```

### 3.5 训练循环

```python
# src/phase2_lstm/trainer.py

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

class LSTMTrainer:
    def __init__(self, model, config):
        self.model = model.to(config["training"]["device"])
        self.device = config["training"]["device"]
        self.config = config

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["training"]["lr"],
            weight_decay=config["training"]["weight_decay"],
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=config["training"]["epochs"]
        )
        self.criterion = torch.nn.MSELoss()
        self.best_ic = -1
        self.patience_counter = 0

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            pred = self.model(x)
            loss = self.criterion(pred, y)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config["training"]["gradient_clip"]
            )
            self.optimizer.step()
            total_loss += loss.item()

        self.scheduler.step()
        return total_loss / len(loader)

    def evaluate(self, loader):
        self.model.eval()
        preds, actuals = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                pred = self.model(x)
                preds.extend(pred.cpu().numpy().flatten())
                actuals.extend(y.numpy().flatten())

        ic = np.corrcoef(preds, actuals)[0, 1]
        return ic

    def fit(self, train_loader, valid_loader):
        for epoch in range(self.config["training"]["epochs"]):
            loss = self.train_epoch(train_loader)
            val_ic = self.evaluate(valid_loader)

            print(f"Epoch {epoch+1:3d} | Loss: {loss:.6f} | Val IC: {val_ic:.4f}")

            # 早停
            if val_ic > self.best_ic:
                self.best_ic = val_ic
                self.patience_counter = 0
                torch.save(self.model.state_dict(), "best_lstm.pt")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config["training"]["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        self.model.load_state_dict(torch.load("best_lstm.pt"))
        return self.model
```

### 3.6 Phase 2 验收标准

| 指标 | 基准要求 | 对比 Phase 1 |
|------|---------|-------------|
| IC 均值 | > 0.04 | 应优于 LightGBM |
| Rank IC | > 0.05 | 排序稳定性 |
| 年化超额 | > 8% | 相对基准 |
| 训练时间 | < 2 小时/轮 | 单卡 GPU |
| 过拟合监控 | train/valid IC 差 < 0.02 | 泛化能力 |

---

## 4. Phase 3 — FinRL 强化学习仓位管理（2-3 个月）

### 4.1 目标

在 Phase 2 的选股信号基础上，引入强化学习智能体做**动态仓位分配**。选股由 LSTM 负责，RL 只管「选中的股票各分多少仓位」和「整体仓位高低」。

### 4.2 架构分层

```
LSTM 选股信号 (Phase 2)
       │
       ▼
  ┌──────────┐
  │ 候选池    │  Top50 股票 + 预测分数
  └────┬─────┘
       │
       ▼
  ┌──────────────────────────────┐
  │   RL 仓位管理 (Phase 3)      │
  │                              │
  │  State:  因子 + 持仓 + 市场   │
  │  Action: 各股权重 ∈ [0,1]    │
  │  Reward: 风险调整后收益       │
  └──────────────────────────────┘
       │
       ▼
  ┌──────────┐
  │ 执行层    │  下单 / 调仓
  └──────────┘
```

### 4.3 交易环境

```python
# src/phase3_rl/env.py

import gymnasium as gym
import numpy as np

class PortfolioEnv(gym.Env):
    """
    强化学习交易环境
    - 观测空间: 每只候选股的因子 + LSTM 打分 + 当前持仓 + 市场状态
    - 动作空间: 连续权重向量 ∈ [0, 1]^N，softmax 归一化
    - 奖励: 风险调整后收益
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config, stock_data, lstm_signals):
        super().__init__()

        self.config = config
        self.stock_data = stock_data      # DataFrame: (date, stock) → features
        self.lstm_signals = lstm_signals  # DataFrame: (date, stock) → score
        self.dates = sorted(stock_data.index.get_level_values(0).unique())

        self.n_stocks = config["n_stocks"]      # 候选池大小
        self.n_features = config["n_features"]  # 每只股票的特征数

        # 空间定义
        obs_dim = self.n_stocks * (self.n_features + 2) + 3
        #                         因子+信号+持仓        市场状态
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=0, high=1, shape=(self.n_stocks,), dtype=np.float32
        )

        # 状态
        self.current_step = 0
        self.portfolio_value = config["initial_cash"]
        self.holdings = np.zeros(self.n_stocks)
        self.cash = config["initial_cash"]

    def _get_observation(self):
        date = self.dates[self.current_step]

        # 当日候选股票的因子
        top_stocks = self._get_top_stocks(date)
        factors = self._get_factors(date, top_stocks)      # (n_stocks, n_features)
        signals = self._get_signals(date, top_stocks)       # (n_stocks, 1)
        positions = self.holdings.reshape(-1, 1)             # (n_stocks, 1)

        stock_obs = np.hstack([factors, signals, positions]) # (n_stocks, n_features+2)

        # 市场状态
        market_state = self._get_market_state(date)          # (3,)

        obs = np.concatenate([stock_obs.flatten(), market_state])
        return obs.astype(np.float32)

    def _get_market_state(self, date):
        """市场整体状态: 指数收益率、波动率、成交额变化"""
        # 简化示例
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

    def step(self, action):
        # 归一化权重
        weights = np.maximum(action, 0)
        weight_sum = weights.sum()
        if weight_sum > 0:
            weights = weights / weight_sum
        else:
            weights = np.ones(self.n_stocks) / self.n_stocks

        # 计算换手成本
        turnover = np.abs(weights - self.holdings).sum()
        cost = turnover * self.config["commission"]

        # 获取下一期收益
        date = self.dates[self.current_step]
        returns = self._get_returns(date)  # (n_stocks,)

        # 组合收益
        portfolio_return = np.dot(weights, returns) - cost

        # 更新状态
        self.portfolio_value *= (1 + portfolio_return)
        self.holdings = weights
        self.current_step += 1

        # 计算奖励
        reward = self._compute_reward(portfolio_return, weights)

        # 终止条件
        terminated = self.current_step >= len(self.dates) - 1
        truncated = self.portfolio_value < self.config["initial_cash"] * 0.7  # 爆仓线

        obs = self._get_observation() if not terminated else np.zeros(self.observation_space.shape)
        info = {
            "portfolio_value": self.portfolio_value,
            "turnover": turnover,
            "return": portfolio_return,
        }

        return obs, reward, terminated, truncated, info

    def _compute_reward(self, ret, weights):
        """
        奖励设计（核心）:
        reward = 收益 - λ1 * 波动惩罚 - λ2 * 换手惩罚 - λ3 * 集中度惩罚
        """
        volatility_penalty = self.config["lambda_vol"] * (ret ** 2)
        turnover_penalty = self.config["lambda_turn"] * np.abs(weights - self.holdings).sum()
        concentration = np.sum(weights ** 2)  # HHI
        concentration_penalty = self.config["lambda_conc"] * concentration

        reward = ret - volatility_penalty - turnover_penalty - concentration_penalty
        return reward

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.portfolio_value = self.config["initial_cash"]
        self.holdings = np.zeros(self.n_stocks)
        return self._get_observation(), {}
```

### 4.4 智能体配置

```yaml
# config/phase3_rl.yaml

env:
  n_stocks: 50
  n_features: 20        # 精选因子 (从 158 降维)
  initial_cash: 10000000 # 1000 万初始资金
  commission: 0.0015
  lambda_vol: 0.5        # 波动惩罚系数
  lambda_turn: 0.01      # 换手惩罚系数
  lambda_conc: 0.1       # 集中度惩罚系数

agent:
  algorithm: "PPO"       # 可选: PPO / SAC / A2C / TD3
  policy: "MlpPolicy"
  params:
    learning_rate: 0.0003
    n_steps: 2048
    batch_size: 256
    n_epochs: 10
    gamma: 0.99
    gae_lambda: 0.95
    clip_range: 0.2
    ent_coef: 0.01
    vf_coef: 0.5
    max_grad_norm: 0.5

training:
  total_timesteps: 1000000
  eval_freq: 10000
  n_eval_episodes: 5
  checkpoint_freq: 50000
  seed: 42

# RL 特有风控
risk_control:
  max_single_position: 0.10   # 单只最大仓位 10%
  max_sector_exposure: 0.30   # 单行业最大 30%
  min_cash_ratio: 0.05        # 最低现金比例 5%
  max_daily_turnover: 0.20    # 单日最大换手 20%
```

### 4.5 训练流程

```python
# src/phase3_rl/agent.py

from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv

class RLPortfolioManager:
    """RL 仓位管理器"""

    ALGO_MAP = {"PPO": PPO, "SAC": SAC, "A2C": A2C}

    def __init__(self, config, train_env, eval_env):
        self.config = config
        algo_cls = self.ALGO_MAP[config["agent"]["algorithm"]]

        self.model = algo_cls(
            config["agent"]["policy"],
            DummyVecEnv([lambda: train_env]),
            **config["agent"]["params"],
            verbose=1,
            tensorboard_log="./logs/rl/",
        )

        self.callbacks = [
            EvalCallback(
                DummyVecEnv([lambda: eval_env]),
                eval_freq=config["training"]["eval_freq"],
                n_eval_episodes=config["training"]["n_eval_episodes"],
                best_model_save_path="./models/rl_best/",
            ),
            CheckpointCallback(
                save_freq=config["training"]["checkpoint_freq"],
                save_path="./models/rl_checkpoints/",
            ),
        ]

    def train(self):
        self.model.learn(
            total_timesteps=self.config["training"]["total_timesteps"],
            callback=self.callbacks,
        )
        return self.model

    def predict(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        # 后处理：应用风控约束
        action = self._apply_risk_control(action)
        return action

    def _apply_risk_control(self, weights):
        """硬性风控约束"""
        rc = self.config["risk_control"]

        # 单只上限
        weights = np.clip(weights, 0, rc["max_single_position"])

        # 重新归一化（扣除最低现金）
        max_total = 1.0 - rc["min_cash_ratio"]
        weight_sum = weights.sum()
        if weight_sum > max_total:
            weights = weights * (max_total / weight_sum)

        return weights
```

### 4.6 Phase 3 验收标准

| 指标 | 基准要求 | 说明 |
|------|---------|------|
| Sharpe Ratio | > 1.5 | 核心风险调整指标 |
| Calmar Ratio | > 1.0 | 收益 / 最大回撤 |
| 最大回撤 | < 20% | RL 应能动态减仓控回撤 |
| 年化换手率 | < 200% | RL 应学会降低不必要换手 |
| 训练收敛 | reward 曲线平稳 | 无发散 |
| vs Phase 2 | Sharpe 提升 > 0.3 | RL 带来的增量价值 |

---

## 5. Phase 4 — OpenD 港股数据扩展（持续迭代）

### 5.1 目标

通过 FutuOpenD 接入港股行情，扩展投资宇宙至 A+H 市场。利用 AH 溢价等跨市场因子增强策略。

### 5.2 OpenD 连接

```python
# src/phase4_hk/connector.py

from futu import (
    OpenQuoteContext, OpenTradeContext,
    KLType, SubType, Market, SecurityFirm,
    RET_OK
)

class FutuDataProvider:
    """FutuOpenD 港股数据接口"""

    def __init__(self, config):
        self.host = config.get("host", "127.0.0.1")
        self.port = config.get("port", 11111)
        self.quote_ctx = None

    def connect(self):
        self.quote_ctx = OpenQuoteContext(host=self.host, port=self.port)
        print("FutuOpenD 连接成功")

    def disconnect(self):
        if self.quote_ctx:
            self.quote_ctx.close()

    def get_history_kline(self, code, start, end, ktype=KLType.K_DAY):
        """
        获取历史 K 线
        code: 'HK.00700' (腾讯) / 'HK.09988' (阿里)
        """
        ret, data, _ = self.quote_ctx.request_history_kline(
            code, start=start, end=end, ktype=ktype, max_count=1000
        )
        if ret != RET_OK:
            raise RuntimeError(f"获取K线失败: {data}")
        return data

    def get_plate_stocks(self, plate_code="HK.BK1911"):
        """获取板块成分股（如恒生科技指数）"""
        ret, data = self.quote_ctx.get_plate_stock(plate_code)
        if ret != RET_OK:
            raise RuntimeError(f"获取板块失败: {data}")
        return data

    def subscribe_realtime(self, codes, callback):
        """订阅实时行情（仅实盘使用）"""
        ret, err = self.quote_ctx.subscribe(codes, [SubType.QUOTE], subscribe_push=True)
        if ret != RET_OK:
            raise RuntimeError(f"订阅失败: {err}")
        self.quote_ctx.set_handler(callback)

    def get_ah_pairs(self):
        """获取 AH 股对照表"""
        # 常见 AH 股对照
        ah_pairs = {
            "SH.601318": "HK.02318",  # 中国平安
            "SH.600519": "HK.00519",  # 贵州茅台（示例）
            "SH.601398": "HK.01398",  # 工商银行
            "SZ.000858": "HK.06869",  # 五粮液（示例）
            # ... 完整列表约 140+ 对
        }
        return ah_pairs
```

### 5.3 AH 溢价因子

```python
# src/phase4_hk/ah_premium.py

import pandas as pd

class AHPremiumFactor:
    """
    AH 溢价因子
    premium = A股价格 / (H股价格 * 汇率) - 1
    
    策略逻辑:
    - 溢价过高 → A 股高估，做空信号
    - 溢价收窄 → A 股回归，做多信号
    - 溢价变化率 → 趋势信号
    """

    def __init__(self, a_data, h_data, fx_rate):
        """
        a_data: A 股行情 DataFrame
        h_data: H 股行情 DataFrame
        fx_rate: 人民币/港币汇率序列
        """
        self.a_data = a_data
        self.h_data = h_data
        self.fx_rate = fx_rate

    def compute_premium(self, ah_pairs):
        """计算 AH 溢价率"""
        premiums = {}
        for a_code, h_code in ah_pairs.items():
            a_close = self.a_data.loc[a_code, "close"]
            h_close = self.h_data.loc[h_code, "close"]
            fx = self.fx_rate

            # AH 溢价 = A价 / (H价 * 汇率) - 1
            premium = a_close / (h_close * fx) - 1
            premiums[a_code] = premium

        return pd.DataFrame(premiums)

    def generate_signals(self, premiums, lookback=60):
        """
        基于 AH 溢价生成交易信号:
        - premium_level:   当前溢价水平（分位数）
        - premium_zscore:  溢价的 z-score
        - premium_momentum: 溢价变化率
        """
        signals = pd.DataFrame(index=premiums.index)

        # 溢价水平分位数
        signals["premium_pct"] = premiums.rank(axis=1, pct=True)

        # Z-Score
        rolling_mean = premiums.rolling(lookback).mean()
        rolling_std = premiums.rolling(lookback).std()
        signals["premium_zscore"] = (premiums - rolling_mean) / rolling_std

        # 动量
        signals["premium_momentum"] = premiums.pct_change(5)

        return signals
```

### 5.4 数据对齐

```python
# src/phase4_hk/sync.py

class AHDataSynchronizer:
    """
    A 股与港股数据对齐
    需处理: 交易日历差异、汇率、时区、除权除息
    """

    def __init__(self):
        self.a_calendar = None
        self.h_calendar = None

    def align_calendars(self, a_dates, h_dates):
        """取交集日期，处理两地节假日差异"""
        common_dates = sorted(set(a_dates) & set(h_dates))
        return common_dates

    def adjust_for_fx(self, h_prices, fx_rates):
        """将港股价格转为人民币计价"""
        return h_prices * fx_rates

    def handle_suspension(self, data, method="ffill"):
        """处理停牌：前值填充"""
        return data.fillna(method=method)

    def merge_universe(self, a_factors, h_factors, common_dates):
        """
        合并 A+H 因子矩阵
        输出: 统一格式的 MultiIndex DataFrame
        """
        a_aligned = a_factors.loc[common_dates]
        h_aligned = h_factors.loc[common_dates]

        merged = pd.concat([a_aligned, h_aligned], axis=0)
        merged = merged.sort_index()
        return merged
```

### 5.5 Phase 4 验收标准

| 指标 | 基准要求 | 说明 |
|------|---------|------|
| 数据完整性 | > 99% | 港股 K 线无缺失 |
| AH 溢价因子 IC | > 0.02 | 跨市场因子有效性 |
| 合并策略 Sharpe | > 1.8 | A+H 应优于纯 A 股 |
| 数据延迟 | < 1 分钟 | 实时行情接入 |
| 回测一致性 | 误差 < 0.1% | A/H 数据对齐准确 |

---

## 6. 回测引擎（各 Phase 共用）

```python
# src/backtest/engine.py

import pandas as pd
import numpy as np

class BacktestEngine:
    """
    统一回测引擎
    支持: 日频/周频调仓、手续费、滑点、涨跌停限制
    """

    def __init__(self, config):
        self.initial_cash = config["initial_cash"]
        self.commission = config["commission"]
        self.slippage = config["slippage"]
        self.limit_threshold = config.get("limit_threshold", 0.095)  # 涨跌停

    def run(self, signals, price_data, rebalance_dates):
        """
        signals:         dict[date] → dict[stock] → weight
        price_data:      DataFrame (date, stock) → OHLCV
        rebalance_dates: 调仓日列表
        """
        portfolio_value = self.initial_cash
        holdings = {}  # stock → shares
        cash = self.initial_cash
        nav_history = []

        all_dates = sorted(price_data.index.get_level_values(0).unique())

        for date in all_dates:
            # 更新持仓市值
            portfolio_value = cash
            for stock, shares in holdings.items():
                price = price_data.loc[(date, stock), "close"]
                portfolio_value += shares * price

            nav_history.append({
                "date": date,
                "nav": portfolio_value,
                "cash": cash,
                "n_holdings": len(holdings),
            })

            # 调仓日
            if date in rebalance_dates and date in signals:
                target_weights = signals[date]
                holdings, cash = self._rebalance(
                    holdings, cash, portfolio_value,
                    target_weights, price_data, date
                )

        return pd.DataFrame(nav_history).set_index("date")

    def _rebalance(self, holdings, cash, total_value, target_weights, prices, date):
        """执行调仓"""
        # 卖出
        for stock in list(holdings.keys()):
            if stock not in target_weights or target_weights[stock] == 0:
                price = prices.loc[(date, stock), "close"]
                if not self._is_limit(prices, date, stock):
                    sell_value = holdings[stock] * price * (1 - self.commission - self.slippage)
                    cash += sell_value
                    del holdings[stock]

        # 买入 / 调整
        for stock, weight in target_weights.items():
            if weight <= 0:
                continue
            target_value = total_value * weight
            current_value = holdings.get(stock, 0) * prices.loc[(date, stock), "close"] if stock in holdings else 0
            diff = target_value - current_value

            if abs(diff) > total_value * 0.005:  # 忽略微小调整
                price = prices.loc[(date, stock), "close"]
                if not self._is_limit(prices, date, stock):
                    if diff > 0:  # 买入
                        cost = diff * (1 + self.commission + self.slippage)
                        if cost <= cash:
                            shares = diff / price
                            holdings[stock] = holdings.get(stock, 0) + shares
                            cash -= cost
                    else:  # 卖出部分
                        shares_to_sell = abs(diff) / price
                        holdings[stock] -= shares_to_sell
                        cash += abs(diff) * (1 - self.commission - self.slippage)

        return holdings, cash

    def _is_limit(self, prices, date, stock):
        """判断是否涨跌停"""
        # 简化逻辑
        try:
            today_close = prices.loc[(date, stock), "close"]
            prev_close = prices.loc[(date, stock), "pre_close"]
            change = abs(today_close / prev_close - 1)
            return change >= self.limit_threshold
        except KeyError:
            return False
```

---

## 7. 绩效分析

```python
# src/utils/metrics.py

import numpy as np
import pandas as pd

class PerformanceAnalyzer:
    """策略绩效分析器"""

    @staticmethod
    def compute_metrics(nav_series, benchmark_series=None, risk_free_rate=0.03):
        """
        nav_series:       净值序列 (DatetimeIndex)
        benchmark_series: 基准净值序列
        """
        returns = nav_series.pct_change().dropna()
        n_years = len(returns) / 252

        # 基础指标
        total_return = nav_series.iloc[-1] / nav_series.iloc[0] - 1
        annual_return = (1 + total_return) ** (1 / n_years) - 1
        annual_volatility = returns.std() * np.sqrt(252)
        sharpe = (annual_return - risk_free_rate) / annual_volatility

        # 回撤
        cummax = nav_series.cummax()
        drawdown = (nav_series - cummax) / cummax
        max_drawdown = drawdown.min()
        calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else np.inf

        # 胜率
        win_rate = (returns > 0).mean()

        metrics = {
            "总收益":      f"{total_return:.2%}",
            "年化收益":    f"{annual_return:.2%}",
            "年化波动率":  f"{annual_volatility:.2%}",
            "Sharpe":      f"{sharpe:.2f}",
            "最大回撤":    f"{max_drawdown:.2%}",
            "Calmar":      f"{calmar:.2f}",
            "日胜率":      f"{win_rate:.2%}",
        }

        # 超额收益
        if benchmark_series is not None:
            bench_returns = benchmark_series.pct_change().dropna()
            excess = returns - bench_returns
            annual_excess = excess.mean() * 252
            tracking_error = excess.std() * np.sqrt(252)
            info_ratio = annual_excess / tracking_error if tracking_error > 0 else 0

            metrics["年化超额"] = f"{annual_excess:.2%}"
            metrics["信息比率"] = f"{info_ratio:.2f}"

        return metrics
```

---

## 8. 风控模块

```python
# src/backtest/risk.py

class RiskManager:
    """
    多层风控体系
    Layer 1: 个股层面 — 单只仓位上限、涨跌停过滤
    Layer 2: 组合层面 — 行业集中度、Beta 暴露
    Layer 3: 系统层面 — 最大回撤止损、波动率择时
    """

    def __init__(self, config):
        self.max_position = config.get("max_single_position", 0.10)
        self.max_sector = config.get("max_sector_exposure", 0.30)
        self.max_drawdown_stop = config.get("max_drawdown_stop", 0.15)
        self.vol_lookback = config.get("vol_lookback", 20)

    def check_position_limits(self, weights):
        """Layer 1: 个股仓位限制"""
        for stock, w in weights.items():
            if w > self.max_position:
                weights[stock] = self.max_position
        # 重新归一化
        total = sum(weights.values())
        if total > 1.0:
            weights = {k: v / total for k, v in weights.items()}
        return weights

    def check_sector_limits(self, weights, stock_sectors):
        """Layer 2: 行业集中度限制"""
        sector_exposure = {}
        for stock, w in weights.items():
            sector = stock_sectors.get(stock, "unknown")
            sector_exposure[sector] = sector_exposure.get(sector, 0) + w

        for sector, exposure in sector_exposure.items():
            if exposure > self.max_sector:
                # 等比例压缩该行业权重
                scale = self.max_sector / exposure
                for stock, w in weights.items():
                    if stock_sectors.get(stock) == sector:
                        weights[stock] = w * scale
        return weights

    def check_drawdown_stop(self, nav_series):
        """
        Layer 3: 最大回撤止损
        当前回撤超过阈值 → 全部清仓
        """
        if len(nav_series) < 2:
            return False
        peak = max(nav_series)
        current = nav_series[-1]
        drawdown = (current - peak) / peak
        return drawdown < -self.max_drawdown_stop

    def volatility_scaling(self, returns, target_vol=0.15):
        """
        Layer 3: 波动率择时
        根据近期波动率动态调整总仓位
        """
        recent_vol = returns[-self.vol_lookback:].std() * np.sqrt(252)
        if recent_vol <= 0:
            return 1.0
        scale = target_vol / recent_vol
        return np.clip(scale, 0.3, 1.5)  # 仓位在 30%-150% 之间
```

---

## 9. 配置总控

```yaml
# config/base.yaml

project:
  name: "DL-Quant"
  version: "1.0"
  author: "your_name"

data:
  a_share:
    provider: "qlib"
    uri: "~/.qlib/qlib_data/cn_data"
    region: "cn"
  hk_share:
    provider: "futu"
    host: "127.0.0.1"
    port: 11111
  fx_rate:
    source: "manual"   # 或接口
    default: 0.9       # 人民币/港币

backtest:
  initial_cash: 10000000
  commission: 0.0015
  slippage: 0.001
  benchmark: "SH000905"  # 中证500

risk:
  max_single_position: 0.10
  max_sector_exposure: 0.30
  max_drawdown_stop: 0.15
  vol_target: 0.15

logging:
  level: "INFO"
  dir: "./logs"
  tensorboard: true

output:
  report_dir: "./reports"
  model_dir: "./models"
  checkpoint: true
```

---

## 10. 运行入口

```python
# scripts/run_all.py

"""
一键运行全 Pipeline:
  python scripts/run_all.py --phase 1        # 只跑 Phase 1
  python scripts/run_all.py --phase 1,2      # 跑 Phase 1+2
  python scripts/run_all.py --phase all       # 全部
"""

import argparse
import yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=str, default="1")
    parser.add_argument("--config", type=str, default="config/base.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        base_config = yaml.safe_load(f)

    phases = args.phase.split(",") if args.phase != "all" else ["1", "2", "3", "4"]

    if "1" in phases:
        print("=" * 60)
        print("Phase 1: LightGBM 多因子策略")
        print("=" * 60)
        from src.phase1_lgbm.model import LGBMAlphaModel
        with open("config/phase1_lgbm.yaml") as f:
            p1_config = yaml.safe_load(f)
        model = LGBMAlphaModel({**base_config, **p1_config})
        dataset = model.prepare_data()
        model.train(dataset)
        predictions = model.predict(dataset)
        # 回测 ...

    if "2" in phases:
        print("=" * 60)
        print("Phase 2: LSTM 时序模型")
        print("=" * 60)
        from src.phase2_lstm.model import LSTMAlphaModel
        from src.phase2_lstm.trainer import LSTMTrainer
        # ... 训练 LSTM

    if "3" in phases:
        print("=" * 60)
        print("Phase 3: RL 仓位管理")
        print("=" * 60)
        from src.phase3_rl.env import PortfolioEnv
        from src.phase3_rl.agent import RLPortfolioManager
        # ... 训练 RL

    if "4" in phases:
        print("=" * 60)
        print("Phase 4: 港股扩展")
        print("=" * 60)
        from src.phase4_hk.connector import FutuDataProvider
        # ... 接入港股数据

    print("Pipeline 完成")

if __name__ == "__main__":
    main()
```

---

## 11. 依赖清单

```txt
# requirements.txt

# === 核心框架 ===
pyqlib>=0.9.0
torch>=2.0.0
lightgbm>=4.0.0

# === RL ===
stable-baselines3>=2.0.0
gymnasium>=0.29.0
finrl>=0.3.0

# === 港股数据 ===
futu-api>=9.0

# === 数据处理 ===
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0

# === 可视化 ===
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.15.0

# === 工具 ===
pyyaml>=6.0
tensorboard>=2.14.0
tqdm>=4.65.0
loguru>=0.7.0
```

---

## 12. 实施时间表

```
Week 1-2:   ████████████████░░░░░░░░░░░░░░░░  Phase 1 — LightGBM 跑通
             ├─ Day 1-2:  Qlib 环境搭建 & 数据下载
             ├─ Day 3-5:  Alpha158 因子 + LightGBM 训练
             ├─ Day 6-8:  TopK 选股策略 + 回测引擎
             └─ Day 9-10: IC 分析 + 绩效报告

Week 3-6:   ░░░░░░░░░░░░░░░░████████████████  Phase 2 — LSTM 时序
             ├─ Week 3:   时序样本构建 + DataLoader
             ├─ Week 4:   LSTM+Attention 模型搭建
             ├─ Week 5:   训练调参 + 早停策略
             └─ Week 6:   对比 LightGBM + 信号融合

Week 7-14:  ░░░░░░░░░░░░░░░░░░░░░░░░████████  Phase 3 — RL 仓位
             ├─ Week 7-8:   Gym 环境设计 + 奖励函数
             ├─ Week 9-10:  PPO 训练 + 超参搜索
             ├─ Week 11-12: 风控集成 + 回测验证
             └─ Week 13-14: SAC/TD3 对比 + 最终选型

Week 15+:   ░░░░░░░░░░░░░░░░░░░░░░░░░░░░████  Phase 4 — 港股
             ├─ OpenD 接入 + AH 溢价因子
             ├─ A+H 数据对齐
             └─ 跨市场策略回测
```

---

## 13. 关键注意事项

**数据层面**：严格按时间切分 train/valid/test，任何因子计算均不得使用未来数据；对齐除权除息；处理 ST、停牌、新股。

**模型层面**：LightGBM 关注过拟合（train/test IC 差距）；LSTM 注意梯度爆炸（gradient clipping）和序列长度选择；RL 奖励函数设计是成败关键，避免 reward hacking。

**回测层面**：必须考虑手续费（双边 0.3%）、滑点（0.1%）、涨跌停无法交易、流动性约束（日成交额 < 500 万的剔除）。

**工程层面**：每个 Phase 都要有独立的验收标准和回退方案；模型版本管理用 MLflow 或 Weights & Biases；配置与代码分离，用 YAML 管理所有超参。

**RL 特别提醒**：先在简化环境（少量股票、短时间段）上验证收敛性，再放到全量数据；reward shaping 是调参的核心工作量；初期建议用 PPO（稳定），后期尝试 SAC（效果可能更好）。

---

> **文档维护**: 每完成一个 Phase 后更新本文档的验收结果和经验教训。
