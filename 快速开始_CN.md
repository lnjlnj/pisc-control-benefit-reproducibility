# 快速开始

本仓库提供非重复碰撞输入下控制收益评价的Python代码、仿真派生数据、固定实验配置和完整结果。

## 安装与检查

使用Python 3.11，在仓库根目录执行：

```sh
python -m pip install -r requirements.txt
python -B reproduce.py verify
python -B reproduce.py smoke --output outputs/smoke
python -B reproduce.py summary --output outputs/summary
```

每次运行请选择尚不存在的输出目录。`verify`检查文件哈希，`smoke`执行少量回放验证程序，`summary`从完整逐次记录重新汇总。

## 重新计算

```sh
python -B reproduce.py original --output outputs/regional --workers 3
python -B reproduce.py observed-validation --output outputs/intervals --workers 3
python -B reproduce.py exclusion --output outputs/exclusion --workers 3
python -B reproduce.py angular --output outputs/angular --workers 3
python -B reproduce.py generalization --output outputs/generalization --workers 3
python -B reproduce.py generalization-summary --output outputs/generalization_summary
python -B reproduce.py pooled --output outputs/pooled
python -B reproduce.py transfer --output outputs/transfer
python -B reproduce.py figures --output outputs/figures
python -B reproduce.py characterization --output outputs/characterization
python -B reproduce.py mass-inertia --output outputs/mass_inertia
```

- `original`：区域测量误差传播，先进行512次校准，再进行1024次验证。
- `observed-validation`：执行记录区间、同预算估计方法比较及测量误差敏感性分析。
- `exclusion`：配对排除与全样本拟合的比较。
- `angular`：峰值横摆角速度和侧偏角收益估计。
- `generalization`：保持原校准固定，在独立输入库上计算8种测量情景、两种目标权重及规定方法的完整结果。
- `generalization-summary`：重新汇总独立输入库的所有逐次记录。
- `pooled`与`transfer`：108执行结果的合并估计，以及96个来源结果加12个目标结果的车型/输入留出评价。
- `figures`、`characterization`与`mass-inertia`：结果绘图、输入因素及数值设置敏感性、质量与惯量敏感性分析。

独立输入评价保留覆盖不足及误差增大的结果。高速权重仅改变同一输入库的目标占比，每个工况仍抽取三个配对。各数据集的预算、目标和随机种子分别固定，详见[分析指南](docs/ANALYSES.md)和[数据字典](docs/DATA.md)。

统计复现使用仿真派生数据，无需CarSim。重新生成原生轨迹需要CarSim 2024.1及对应模型与实验设置；本仓库不包含商业求解器、许可证或完整原始仿真库。
