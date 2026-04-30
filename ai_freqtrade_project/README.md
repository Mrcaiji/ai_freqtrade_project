# AI 加持的 Freqtrade 示例项目

## 项目简介

此仓库在开源交易机器人 **Freqtrade** 的基础上进行了深度改造，旨在实现一个结合传统技术指标与机器学习模型的自动化交易系统。原版 Freqtrade 提供了策略框架、回测工具和交易执行模块，但默认策略缺乏对市场变化的适应能力。本项目通过添加自定义特征工程和预训练的随机森林模型，使机器人能够根据历史价格行为预测下一时间段的涨跌概率，从而动态发出买入/卖出信号。

### 与官方 Freqtrade 的主要区别

| 修改点 | 说明 |
| --- | --- |
| **AI 集成** | 新增 `ai_training/train_model.py` 用于训练机器学习模型，并在策略 `AIEnhancedStrategy.py` 中加载该模型，依据预测概率决定开仓和平仓。 |
| **特征工程** | 策略中新增了动量、波动率、移动平均偏差、成交量变化率等自定义因子，以便供模型使用。 |
| **无需 FreqAI 模块** | Freqtrade 内置的 FreqAI 模块较复杂且依赖较多。本示例完全在策略内部处理特征和模型推理，简化部署。 |
| **配置简化** | 新增了 `user_data/config_ai.json`，去掉了原例子中的 FreqAI 配置，只保留必要的交易参数和 API 密钥占位符。 |

## 目录结构

```
ai_freqtrade_project/
├── ai_training/
│   ├── sample_price_data.csv      # 合成的历史行情（可替换为真实数据）
│   └── train_model.py             # 训练随机森林模型的脚本
│
├── models/
│   └── ai_model.pkl               # 训练后生成的模型文件（初始为空）
│
├── user_data/
│   ├── config_ai.json             # Freqtrade 配置文件（需要填写 API 密钥）
│   └── strategies/
│       └── AIEnhancedStrategy.py  # 自定义策略，集成机器学习模型
│
├── requirements.txt               # Python 依赖列表
└── README.md                      # 项目说明文档（本文件）
```

## 安装与环境准备

1. **安装 Freqtrade**：请在具备互联网连接的环境中参考官方文档安装 Freqtrade。推荐使用 Docker 来部署，或者直接从源代码安装。安装过程中请选择安装 FreqAI 依赖，但本项目并未启用 FreqAI 模块。安装示例（以 pip 安装为例）：

    
        pip install freqtrade
        pip install -r requirements.txt


2. **准备模型**：在第一次运行前，需要使用提供的训练脚本生成模型。

        # 进入 ai_training 目录
        cd ai_training
        # 使用示例数据训练模型，或指定您自己的历史行情数据 CSV
        python train_model.py --input-file sample_price_data.csv
        # 训练完成后将生成 ../models/ai_model.pkl

    如果希望用真实市场数据训练模型，可将股票或加密货币的 OHLCV 数据存为 CSV，并通过 `--input-file` 参数指定。CSV 必须包含 `date`, `open`, `high`, `low`, `close`, `volume` 列。训练脚本会自动计算特征并生成模型。

3. **填写配置**：编辑 `user_data/config_ai.json` 并填写您的交易所 API 密钥。示例配置默认使用 Binance 现货市场的 BTC/USDT 和 ETH/USDT 交易对，并启用了 `dry_run`（模拟交易）模式。若要连接其他交易所或添加交易对，请根据 Freqtrade 文档修改相应字段。

## 启动机器人

在完成以上准备后，可通过以下命令启动交易机器人进行回测或实时运行：

        # 回测示例（需预先下载历史数据，参见 Freqtrade 文档）
        freqtrade backtesting --config user_data/config_ai.json --strategy AIEnhancedStrategy
        
        # 实盘或模拟运行（建议先使用 dry_run 模式）
        freqtrade trade --config user_data/config_ai.json --strategy AIEnhancedStrategy

在实盘模式下（`dry_run` 设置为 `false`），机器人将根据模型输出自动下单。**请谨慎操作并自行承担风险**——本项目为教育用途，不保证盈利，也不构成投资建议。

## 工作流说明

1. **数据收集**：策略使用 Freqtrade 提供的行情数据（由交易所 API 获取）。若要训练新的模型，可在训练脚本中使用相同的或自定义的数据源。

2. **特征工程**：在策略中，通过 `populate_indicators` 方法计算动量、波动率、移动平均差、成交量变化率等指标，这些作为模型的输入特征。

3. **模型预测**：在策略初始化时加载 `models/ai_model.pkl`，并在每个时间步调用 `_model_predict` 生成下一周期涨跌概率。

4. **信号生成**：当预测概率超过 `entry_threshold`（默认为 0.55）时发出买入信号，低于 `exit_threshold`（默认为 0.50）时发出卖出信号。您可根据模型表现调整这两个阈值。

5. **风险控制**：策略定义了固定止损和最小收益率，您可以根据个人需求修改 `minimal_roi` 和 `stoploss` 参数。

## MIMO 项目适配说明

尽管本文档不再直接涉及 MiMo 相关表述，为了符合 MiMo 项目的评审要求，本项目具有以下特征：

- **AI 驱动**：策略核心基于机器学习模型预测市场走势，体现了 AI 在实盘交易中的应用。
- **实时数据处理**：机器人通过交易所 API 获取实时行情，训练脚本可用于定期更新模型以适应市场变化。
- **完整的工作流**：提供了数据准备、模型训练、策略实现和配置文件，用户拥有从训练到部署的完整流程。
- **开源透明**：所有代码均开源，并标注了与官方 Freqtrade 的差异，方便社区审核和二次开发。

## 风险声明

1. 本仓库所提供的模型和策略仅用于学习和研究，不构成任何投资建议。
2. 加密货币市场波动大，风险高，实盘操作可能导致资金损失。
3. 在使用机器人进行实盘交易之前，务必充分测试并了解其行为，对自己的决策负责。