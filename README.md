# MEMDLNet

以 CMPANet 的 `main.py / train.py / valid.py / eval.py` 组织方式运行。模型仍是 MEMDLNet：单切片低计数 PET 图像经原有 Torch Radon 投影后进入展开网络，损失仍为 MSE + FDL + 0.001×(1−SSIM)。

## 环境

需要支持 CUDA 的 PyTorch，以及支持 `torch_radon.ParallelBeam` 的 Torch Radon。其余依赖：`timm einops numpy scipy h5py tqdm tensorboard pytorch-msssim`。

## 数据

默认沿用 CMPANet 的 HDF5 命名，文件放在 `--data_dir`，HDF5 输入键为 `input`，参考键为 `label`：

| 用途 | 低计数输入 | 参考 |
| --- | --- | --- |
| 训练 | Train_inputD50.h5 | Train_label.h5 |
| 验证 | Valid_inputD50.h5 | Valid_label.h5 |
| 测试 | Test_inputD50.h5 | Test_label.h5 |

数组形状为 `[N,H,W]` 或 `[N,1,H,W]`，输入和参考须按相同切片顺序配对。以受试者为单位分开三组，不要用测试集补验证集。训练只读训练和验证文件，测试只读测试文件。切片尺寸由投影几何确定：

| --geometry | 图像 | 角度 × 径向 |
| --- | --- | --- |
| brainweb（默认，原实际启用） | 192×192 | 180×275 |
| sysu_child（原注释中的儿科配置） | 256×256 | 180×365 |
| cmpanet（与当前本地 CMPANet 相同） | 256×256 | 256×256 |

HDF5 默认按 CMPANet 的 PET 规则将强度截断至 [0,10] 并除以 10。对于已归一化的旧 `.npy` 输入，用相同文件名换成 `.npy` 和 `--data_format npy`（默认除数为 1，训练时不额外截断）。需要其他强度范围时明确设 `--pet_max`。剂量命名可改 `--dose`，例如 `D20` 对应 `Train_inputD20.h5`。

## 训练和测试

```powershell
python main.py --mode train --data_dir "F:\PET\D50" --geometry cmpanet --model_name MEMDLNet_10stg
python main.py --mode test --data_dir "F:\PET\D50" --geometry cmpanet --model_name MEMDLNet_10stg --test_model "results\cmpanet\D50\MEMDLNet_10stg\weights\Best.pkl"
```

训练使用 CMPANet 风格的 AdamW、warmup + cosine、TensorBoard 及权重目录。验证计算同一训练损失和 PSNR/RMSE；Best.pkl 只按验证 PSNR 选取。测试报告 PSNR、SSIM、RMSE 和模型前向耗时，导出 `result_image/results.mat`（`pred`、`truth` 均为 `[N,H,W]`）。评价恢复强度尺度并截断。参考为常量时 PSNR/SSIM 用明确的 `pet_max` 当动态范围。日志中的 RMSE 不等同于旧脚本的归一化误差。

新 `weights/model.pkl` 用 `--resume` 续训，保持相同数据、阶段数、几何和学习率设置。如果只是用旧 `.pth` 权重继续训练，传 `--pretrained_model`，不要用 `--resume`。旧裸 state_dict 也可以直接用于测试；阶段数必须对应。`MEMs` 和 `convnet` 虽未在当前前向执行，仍保留其权重键，避免破坏已有检查点。
