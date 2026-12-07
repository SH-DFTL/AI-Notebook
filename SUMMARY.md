# 《vllm-ascend 架构详解与性能调优实战》

> 从昇腾硬件底层到推理框架，逐层剖析 vllm-ascend 的设计哲学与实现机制

## 前言

大语言模型（LLM）推理优化是当前AI基础设施领域最核心的技术挑战之一。vLLM凭借PagedAttention、动态批处理、Continuous Batching等创新技术，已成为业界最流行的LLM推理框架。vllm-ascend是vLLM官方社区维护的华为昇腾（Ascend）NPU硬件插件，让vLLM能够在昇腾芯片上高效运行。

本书从硬件底层出发，自下而上地剖析vllm-ascend的完整架构和工作机制，旨在帮助读者：
1. 系统性地理解vllm-ascend的分层架构
2. 掌握从硬件到框架的完整知识链条
3. 具备性能分析和调优的实战能力
4. 了解最新的技术演进方向

## 目录

### 第一篇：硬件与平台基础
- 第1章 昇腾AI处理器硬件架构
- 第2章 CANN软件栈详解
- 第3章 vllm-ascend项目概览与插件机制

### 第二篇：核心架构层
- 第4章 硬件抽象层：HardwareProfile与设备适配
- 第5章 工作线程（Worker）架构与生命周期
- 第6章 模型加载与执行引擎

### 第三篇：推理核心
- 第7章 注意力机制：从PagedAttention到FlashAttention
- 第8章 算子体系：自定义算子与高性能实现
- 第9章 编译优化：aclgraph与图融合
- 第10章 KV Cache管理：分配、放置与调度

### 第四篇：高级特性
- 第11章 分布式推理：TP、PP、EP与MoE
- 第12章 量化技术：FP8、MXFP与W8A8
- 第13章 高级特性：MLA、ENGram、Mamba、LoRA
- 第14章 可观测性与Profiling

### 第五篇：性能调优
- 第15章 性能分析方法论
- 第16章 内存优化与显存管理
- 第17章 调度器策略与Batch优化
- 第18章 aclgraph深度优化
- 第19章 实战：端到端性能调优案例
