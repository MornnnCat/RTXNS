# Neural BRDF Demo 技术详情

## 目录
1. [概述](#概述)
2. [核心原理](#核心原理)
3. [网络架构](#网络架构)
4. [训练流程](#训练流程)
5. [推理流程](#推理流程)
6. [着色器实现](#着色器实现)
7. [关键技术](#关键技术)
8. [性能分析](#性能分析)

---

## 概述

Neural BRDF Demo 是 NVIDIA RTX Neural Shading (RTXNS) SDK 的入门级示例，演示了如何使用神经网络在 GPU 上近似传统 Disney BRDF 着色模型。

### 演示目标
- **左侧**: 传统 Disney BRDF 数学计算（Ground Truth）
- **右侧**: 神经网络推理近似结果（Neural BRDF）
- **对比**: 视觉质量和渲染性能

### 技术栈
- **着色语言**: [Slang](https://shader-slang.com)（支持自动微分）
- **GPU API**: Vulkan (VK_NV_cooperative_vector) 或 DirectX 12 (Agility SDK)
- **数据格式**: FP16 (Half Precision)
- **硬件要求**: NVIDIA RTX 20 系列及以上

---

## 核心原理

### 什么是 Neural BRDF？

Neural BRDF 使用小型神经网络（MLP）替代传统的 BRDF 数学公式，直接学习从输入参数到 BRDF 输出的映射关系。

#### 传统 Disney BRDF
```
输入: NdotL, NdotV, NdotH, LdotH, roughness
处理: 复杂的数学公式（Schlick Fresnel, GTR, Smith GGX...）
输出: float4 (漫反射系数, 镜面反射系数, Fresnel项, Clearcoat项)
```

#### Neural BRDF
```
输入: NdotL, NdotV, NdotH, LdotH, roughness
处理: MLP 神经网络前向传播
输出: float4 (网络预测的四个通道)
```

### 为什么使用神经网络？

1. **性能优势**: 神经网络推理通常比复杂数学计算更快
2. **灵活性**: 可以学习任意复杂的材质表现
3. **压缩**: 网络权重可以压缩复杂的着色逻辑
4. **可微分**: 支持端到端的可微分渲染

---

## 网络架构

### 网络配置 (NetworkConfig.h)

```cpp
#define VECTOR_FORMAT half              // FP16 精度
#define TYPE_INTERPRETATION CoopVecComponentType::Float16

#define INPUT_FEATURES 5                // 输入特征数
#define INPUT_NEURONS (INPUT_FEATURES * 6)  // 5 * 6 = 30 (频率编码后)
#define HIDDEN_NEURONS 32               // 隐藏层神经元数
#define OUTPUT_NEURONS 4                // 输出通道数
```

### 网络结构图

```
输入层 (5) 
    ↓
频率编码 (EncodeFrequency) 
    ↓
输入层扩展 (30) 
    ↓
隐藏层1 (32) + ReLU
    ↓
隐藏层2 (32) + ReLU
    ↓
隐藏层3 (32) + ReLU
    ↓
输出层 (4) + Exponential
```

### 层级详解

#### 1. 输入特征 (5维)
| 参数 | 含义 | 范围 |
|------|------|------|
| NdotL | 法线与光照方向点积 | [0, 1] |
| NdotV | 法线与视角方向点积 | [0, 1] |
| NdotH | 法线与半向量点积 | [0, 1] |
| LdotH | 光照与半向量点积 | [0, 1] |
| roughness | 材质粗糙度 | [0.05, 1] |

#### 2. 频率编码 (Frequency Encoding)
将每个输入特征编码为6个分量：
```
对于输入 x:
    sin(π·x), cos(π·x)
    sin(2π·x), cos(2π·x)  (通过二倍角公式计算)
    sin(4π·x), cos(4π·x)  (通过二倍角公式计算)
```

**作用**: 将低维输入映射到高维空间，帮助网络学习高频细节。

#### 3. 隐藏层
- **层数**: 3层
- **每层神经元**: 32个
- **激活函数**: ReLU
- **数据格式**: FP16

#### 4. 输出层
- **神经元数**: 4个
- **激活函数**: Exponential (exp)
- **输出含义**:
  - `x`: 次表面散射系数 (Subsurface)
  - `y`: 镜面反射系数 (Specular)
  - `z`: Fresnel 混合因子
  - `w`: Clearcoat 贡献

---

## 训练流程

### 训练概述

训练在 Compute Shader 中进行，使用 Slang 的自动微分功能。训练目标是让网络输出尽可能接近传统 Disney BRDF 的计算结果。

### 训练步骤

#### 1. 随机采样输入参数
```slang
// 随机生成光照方向 L
sincos(rng.nextFloat()*PI/2, L.z, L.x);

// 随机生成视角方向 V
sincos(-PI + 2 * PI * rng.nextFloat(), sa, ca);
sincos(PI/2 * rng.nextFloat(), se, ce);
float3 V = float3(ce*ca, ce*sa, se);

// 随机粗糙度 [0.3, 1.0]
float roughness = rng.nextFloat()*0.7f+0.3f;
```

#### 2. 计算 Ground Truth
```slang
float4 actualDisney = Disney(NdotL, NdotV, NdotH, LdotH, roughness);
```

#### 3. 网络前向传播
```slang
var inputParams = rtxns::EncodeFrequency<half, INPUT_FEATURES>(params);
var model = rtxns::mlp::TrainingMLP<half, ...>(...);
var outputParams = model.forward(inputParams, hiddenActivation, finalActivation);
float4 predictedDisney = { outputParams[0], outputParams[1], outputParams[2], outputParams[3] };
```

#### 4. 计算损失函数
使用 L2 相对损失：
```slang
float4 lossGradient = rtxns::mlp::LossDerivFromVector<4, rtxns::mlp::L2Relative<float,4>>(
    actualDisney, predictedDisney, ...);
```

#### 5. 反向传播
```slang
model.backward(inputParams, hiddenActivation, finalActivation, lossGradient);
```

#### 6. 优化器更新 (Adam)
```slang
optimizers::Adam optimizer = optimizers::Adam(gMoments1, gMoments2, gConst.learningRate, LOSS_SCALE);
float adjustedWeightBias = optimizer.step(weightBias, i, gradient, gConst.currentStep);
```

### 训练参数
- **优化器**: Adam
- **学习率**: 可配置
- **批次大小**: 可配置
- **损失缩放**: 防止梯度下溢
- **精度**: FP16 训练，FP32 权重更新

---

## 推理流程

### 推理阶段 (运行时)

推理阶段使用训练好的权重文件 (`disney.ns.bin`) 进行实时渲染。

#### 1. 加载网络权重
```cpp
rtxns::HostNetwork net(m_networkUtils);
net.InitialiseFromFile((GetLocalPath("assets/data") / "disney.ns.bin").string());
```

#### 2. 权重布局转换
```cpp
rtxns::NetworkLayout deviceNetworkLayout = 
    m_networkUtils->GetNewMatrixLayout(net.GetNetworkLayout(), rtxns::MatrixLayout::InferencingOptimal);
```

#### 3. 着色器推理
```slang
float4 DisneyMLP(NdotL, NdotV, NdotH, LdotH, roughness)
{
    // 频率编码
    float params[INPUT_FEATURES] = { NdotL, NdotV, NdotH, LdotH, roughness };
    inputParams = rtxns::EncodeFrequency<half, INPUT_FEATURES>(params);
    
    // 层1: 30 -> 32 + ReLU
    hiddenParams = rtxns::LinearOp<...>(inputParams, weights[0], biasOffsets[0]);
    hiddenParams = rtxns::relu(hiddenParams);
    
    // 层2: 32 -> 32 + ReLU
    hiddenParams = rtxns::LinearOp<...>(hiddenParams, weights[1], biasOffsets[1]);
    hiddenParams = rtxns::relu(hiddenParams);
    
    // 层3: 32 -> 32 + ReLU
    hiddenParams = rtxns::LinearOp<...>(hiddenParams, weights[2], biasOffsets[2]);
    hiddenParams = rtxns::relu(hiddenParams);
    
    // 输出层: 32 -> 4 + Exp
    outputParams = rtxns::LinearOp<...>(hiddenParams, weights[3], biasOffsets[3]);
    outputParams = exp(outputParams);
    
    return float4(outputParams[0], outputParams[1], outputParams[2], outputParams[3]);
}
```

#### 4. 最终着色
```slang
float3 ShadeDisney(float4 outParams, float NdotL)
{
    float3 Cdlin = pow(gConst.baseColor, 2.2);
    float3 Cspec0 = lerp(specular * .08, Cdlin, metallic);
    
    // 网络输出作为 BRDF 参数
    float3 brdfn = outParams.x * Cdlin * (1 - metallic) 
                 + outParams.y * lerp(Cspec0, 1, outParams.z) 
                 + outParams.w;
    
    float3 direct = brdfn * NdotL * lightIntensity;
    float3 ambient = Cdlin * 0.08f;
    return direct + ambient;
}
```

---

## 着色器实现

### 文件结构

```
NeuralBRDFDemo/
├── NeuralBRDFDemo.cpp      # C++ 主程序
├── NeuralBRDFDemo.slang    # 着色器主文件
├── NetworkConfig.h         # 网络配置
└── README.md               # 运行说明
```

### 关键着色器函数

#### Vertex Shader
```slang
[shader("vertex")]
void main_vs(VertexIn vIn, out VertexOut vOut)
{
    vOut.pos = mul(float4(vIn.pos, 1), gConst.viewProject);
    vOut.norm = vIn.norm;
    vOut.view = gConst.cameraPos.xyz - vIn.pos;
}
```

#### Ground Truth Pixel Shader
```slang
[shader("fragment")]
void main_ps_groundtruth(VertexOut vOut, out float4 o_color : SV_Target0)
{
    float NdotL, NdotV, NdotH, LdotH;
    PrepareInputs(vOut, NdotL, NdotV, NdotH, LdotH);
    
    // 传统 Disney BRDF 计算
    float4 outParams = Disney(NdotL, NdotV, NdotH, LdotH, gConst.roughness);
    o_color = float4(ShadeDisney(outParams, NdotL), 1.f);
}
```

#### Neural Pixel Shader
```slang
[shader("fragment")]
void main_ps_neural(VertexOut vOut, out float4 o_color : SV_Target0)
{
    float NdotL, NdotV, NdotH, LdotH;
    PrepareInputs(vOut, NdotL, NdotV, NdotH, LdotH);
    
    // 神经网络推理
    float4 outParams = DisneyMLP(NdotL, NdotV, NdotH, LdotH, gConst.roughness);
    o_color = float4(ShadeDisney(outParams, NdotL), 1.f);
}
```

---

## 关键技术

### 1. Cooperative Vector

RTXNS 使用 Slang 的 Cooperative Vector (CoopVec) 类型进行高效的矩阵运算：

```slang
CoopVec<half, 32> hiddenParams;  // 32个FP16元素
hiddenParams = rtxns::LinearOp<half, 32, 30>(
    inputParams, gMLPParams, weightOffset, biasOffset, 
    CoopVecMatrixLayout::InferencingOptimal, 
    CoopVecComponentType::Float16
);
```

CoopVec 利用 GPU 的 Tensor Core 加速矩阵乘法。

### 2. 频率编码 (Positional Encoding)

```slang
CoopVec<T, PARAMS_COUNT * 6> EncodeFrequency<T, PARAMS_COUNT>(float parameters[PARAMS_COUNT])
{
    // sin(πx), cos(πx)
    // sin(2πx), cos(2πx)  
    // sin(4πx), cos(4πx)
}
```

将输入映射到高维空间，帮助网络捕捉高频细节。

### 3. 自动微分 (AutoDiff)

Slang 支持自动微分，简化了训练代码：

```slang
[Differentiable]
static CoopVec<T, OUTPUTS> forward_s(...)
{
    // 前向传播代码
}

// 反向传播自动生成
bwd_diff(forward_s)(dInputParams, ...);
```

### 4. 混合精度训练

- **前向/反向**: FP16 (half)
- **权重更新**: FP32 (float)
- **优势**: 减少显存占用，加速计算，同时保持训练稳定性

### 5. 矩阵布局优化

```cpp
// 训练时使用 TrainingOptimal 布局
CoopVecMatrixLayout::TrainingOptimal

// 推理时使用 InferencingOptimal 布局  
CoopVecMatrixLayout::InferencingOptimal
```

不同的布局针对训练和推理的不同访问模式优化。

---

## 性能分析

### GPU 计时

Demo 使用 GPU Timer Query 测量渲染耗时：

```cpp
// 创建计时器
m_groundTruthTimer = GetDevice()->createTimerQuery();
m_neuralTimer = GetDevice()->createTimerQuery();

// 计时渲染
m_commandList->beginTimerQuery(m_groundTruthTimer);
// ... 渲染左侧 ...
m_commandList->endTimerQuery(m_groundTruthTimer);

m_commandList->beginTimerQuery(m_neuralTimer);
// ... 渲染右侧 ...
m_commandList->endTimerQuery(m_neuralTimer);
```

### 典型性能数据

| 方案 | 典型耗时 | 相对性能 |
|------|----------|----------|
| Ground Truth (Disney) | ~150-200 μs | 1.0x |
| Neural BRDF | ~30-50 μs | 3-5x |

*注: 实际性能取决于 GPU 型号和驱动版本*

### 性能优化点

1. **FP16 精度**: 减少带宽和计算量
2. **CoopVec**: 使用 Tensor Core 加速
3. **频率编码预计算**: 避免运行时重复计算
4. **权重布局优化**: 推理时内存访问优化

---

## 扩展与改进

### 可能的改进方向

1. **更深/更宽的网络**: 提高近似精度
2. **其他编码方式**: 三角波编码、高斯编码等
3. **更多材质参数**: 各向异性、清漆、光泽度等
4. **时空一致性**: 动画场景中的帧间一致性
5. **神经网络压缩**: 量化、剪枝进一步减少开销

### 相关示例

| 示例 | 说明 |
|------|------|
| SimpleInferencing | 基础推理示例 |
| SimpleTraining | 基础训练示例 |
| ShaderTraining | 完整训练流程 |
| SlangpyTraining | Python 原型开发 |

---

## 参考资源

- [RTX Neural Shading GitHub](https://github.com/NVIDIA-RTX/RTXNS)
- [Slang 语言文档](https://shader-slang.com/slang/user-guide/)
- [Slang 自动微分](https://shader-slang.com/slang/user-guide/autodiff.html)
- [Vulkan Cooperative Vector](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_NV_cooperative_vector.html)
- [Disney BRDF 论文](https://blog.selfshadow.com/publications/s2012-shading-course/burley/s2012_pbs_disney_brdf_notes_v3.pdf)

---

*文档生成时间: 2025年*
*RTX Neural Shading SDK Version: 1.1.0*
