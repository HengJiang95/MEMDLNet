# MEMDLNet 框架对齐记录

仅调整 MEMDLNet；CMPANet 仅作参照。替换原训练、测试脚本，删除新入口不再可达的 Python 源码；非 Python 文件未改。旧代码在旁边的备份中可恢复。

## 前后对比

- 原版训练使用测试集选择最佳权重；新版训练读 Train/Valid，最终测试只读 Test。
- 原版模型接收单切片投影，零初值写死为 192×192；新版仍用同样的展开更新，零初值匹配所选几何。
- 原有 MSE、FDL、SSIM 组合和梯度裁剪保留。优化和日志沿用 CMPANet 框架；不等同于原实验训练协议。
- 原训练、测试入口与旧基线/消融脚本从活动项目移除，有本地备份。当前活跃模型的 MEMs、convnet 参数为旧权重兼容保留。

## 文件变更

### 新增（12）

- README.md
- data/__init__.py
- data/data_load.py
- eval.py
- evaluation/__init__.py
- evaluation/evaluation_metric.py
- loss/__init__.py
- loss/losses.py
- main.py
- train.py
- valid.py
- CHANGES.zh-CN.md

### 修改（5）

- model/MEMDLNet.py
- model/__init__.py
- model/config.py
- utils/__init__.py
- utils/utils.py

### 移出活动项目（含旧入口）（60）

- Dataload_My.py
- flops_and_params.py
- functions/pytorch_radon.py
- functions/total_variation_regularization.py
- metrics/calc_metrics.py
- metrics/metric_utils.py
- model/ADMMCSNet.py
- model/AdaptiveNet.py
- model/CSNet_Layers.py
- model/DBP.py
- model/DGLMp.py
- model/DGLMu.py
- model/DPPM.py
- model/DnCNN.py
- model/FBPCONVNet.py
- model/FISTANetPlus.py
- model/FRNUDNet _2_5D.py
- model/FRNUDNet _3198.py
- model/Losses_v1.py
- model/MEGDUNet.py
- model/MEGDUNet_FFT.py
- model/MEGDUNet_MSA.py
- model/MEGDUNet_v1.py
- model/MEGDUNet_v2.py
- model/MEGDUNet_v3.py
- model/MetaInvNet.py
- model/MoDL.py
- model/SpachTransformer.py
- model/SwinTransformer.py
- model/convmod.py
- model/eagle_loss.py
- model/fftc.py
- model/primal_dual_nets.py
- physics/ct.py
- physics/inpainting.py
- physics/radon/__init__.py
- physics/radon/filters.py
- physics/radon/radon.py
- physics/radon/stackgram.py
- physics/radon/utils.py
- real_data.py
- real_train_cp.py
- simu_data.py
- simu_data_2_5D.py
- simu_test.py
- simu_train_cp.py
- simu_train_ours.py
- test_fps.py
- test_ours.py
- train_ours.py
- utils/augments.py
- utils/real_utils/__init__.py
- utils/real_utils/real_args.py
- utils/real_utils/real_args_cp.py
- utils/simu_utils/__init__.py
- utils/simu_utils/eval_metrics.py
- utils/simu_utils/simu_args.py
- utils/simu_utils/simu_args_cp.py
- 备份/MEGDUNet_vf.py
- 备份/model.py

### 活跃源码中移除的定义

- model/MEMDLNet.py 原第 112 行：GateFusion
- model/MEMDLNet.py 原第 129 行：FsuionBlock
- model/MEMDLNet.py 原第 156 行：_init_weights
- model/MEMDLNet.py 原第 188 行：act_layer
- model/MEMDLNet.py 原第 207 行：GroupedAttentionGate
- model/MEMDLNet.py 原第 246 行：FeedForward
- model/MEMDLNet.py 原第 494 行：ELA
