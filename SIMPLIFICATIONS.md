# 简化说明

与原始代码库相比，每个单元中简化或存根处理的内容。
使用此清单逐步恢复真实实现。

> **提示**: 你可以要求编码助手（Claude Code、Cursor 等）扩展
> 下面的任何项目。指向原始项目和此速通教程，例如：
> "通过引用 ../llama.cpp/src/[文件] 在 unit-3 中恢复真实的 [功能]"

## 单元 1: 整体概览

- [ ] 完整模型加载 — 使用模拟模型存根，真实实现使用 GGUF 解析 (`src/llama-model-loader.cpp`)
- [ ] 真实分词 — 使用简单基于字符的分词器存根，真实实现使用 BPE/SentencePiece (`src/llama-vocab.cpp`)
- [ ] 完整推理图 — 使用单层存根，真实实现构建完整 transformer (`src/llama-graph.cpp`)
- [ ] GPU 后端 — 仅使用 CPU 后端，真实实现支持 CUDA/Metal/Vulkan (`ggml/src/ggml-cuda/`, `ggml-metal/`)
- [ ] KV 缓存管理 — 简化，真实实现有复杂的缓存策略 (`src/llama-kv-cache.cpp`)
- [ ] 错误处理 — 移除了大部分错误检查，真实实现有全面的错误处理

## 单元 2: GGML 张量

- [ ] 所有张量操作 — 仅展示基本操作，真实实现有 100+ 操作 (`ggml/src/ggml.c`)
- [ ] 后端抽象 — 简化，真实实现有完整的后端注册表 (`ggml/src/ggml-backend.cpp`)
- [ ] 量化 — 存根，真实实现支持 20+ 量化类型 (`ggml/src/ggml-quants.c`)
- [ ] 线程 — 简化，真实实现有复杂的线程池 (`ggml/src/ggml-threading.cpp`)
- [ ] 内存分配 — 简化，真实实现有自定义分配器 (`ggml/src/ggml-alloc.c`)

## 单元 3: 模型加载

- [ ] GGUF 解析 — 简化格式，真实实现完整 GGUF 规范 (`src/llama-model-loader.cpp`)
- [ ] 张量加载 — 存根，真实实现使用 mmap 从文件加载 (`src/llama-mmap.cpp`)
- [ ] 模型架构检测 — 简化，真实实现支持 100+ 架构 (`src/llama-arch.cpp`)
- [ ] 超参数 — 简化，真实实现有大量超参数 (`src/llama-hparams.cpp`)
- [ ] 多文件模型 — 未实现，真实实现支持分割模型

## 单元 4: 分词

- [ ] BPE 算法 — 简化，真实实现有完整 BPE (`src/llama-vocab.cpp`)
- [ ] SentencePiece — 未实现，真实实现支持 SPM 分词器
- [ ] WordPiece — 未实现，真实实现支持 WPM 分词器
- [ ] 特殊令牌处理 — 简化，真实实现有复杂的特殊令牌逻辑
- [ ] 令牌属性 — 存根，真实实现有每个令牌的属性

## 单元 5: 上下文创建

- [ ] 内存分配 — 简化，真实实现有复杂的内存管理 (`src/llama-memory.cpp`)
- [ ] 后端选择 — 简化，真实实现自动选择最优后端
- [ ] 线程池设置 — 简化，真实实现有复杂的线程池配置
- [ ] 图编译 — 简化，真实实现编译和优化图
- [ ] 分割模式 — 未实现，真实实现支持多 GPU 分割

## 单元 6: 推理图

- [ ] 完整 transformer — 仅展示注意力，真实实现有完整 transformer (`src/llama-graph.cpp`)
- [ ] 层类型 — 简化，真实实现支持多种层变体
- [ ] 激活函数 — 展示子集，真实实现有多种激活函数
- [ ] RoPE (旋转位置编码) — 简化，真实实现有完整 RoPE
- [ ] Flash Attention — 未实现，真实实现支持 Flash Attention

## 单元 7: 采样

- [ ] 采样器链 — 简化，真实实现有完整链 (`src/llama-sampler.cpp`)
- [ ] 温度采样 — 已展示，但真实实现有更多变体
- [ ] Top-k/Top-p 采样 — 已展示，真实实现有更复杂的版本
- [ ] 语法约束 — 未实现，真实实现支持语法 (`src/llama-grammar.cpp`)
- [ ] DRY 采样 — 未实现，真实实现有 DRY 惩罚
- [ ] 重复惩罚 — 未实现，真实实现有重复惩罚

## 单元 8: KV 缓存

- [ ] 缓存类型 — 简化，真实实现有多种缓存类型 (`src/llama-kv-cache.cpp`)
- [ ] ISWA (插槽间加权注意力) — 未实现，真实实现支持 ISWA (`src/llama-kv-cache-iswa.cpp`)
- [ ] 循环缓存 — 未实现，真实实现支持循环模型 (`src/llama-memory-recurrent.cpp`)
- [ ] 混合内存 — 未实现，真实实现有混合内存 (`src/llama-memory-hybrid.cpp`)
- [ ] 缓存驱逐 — 简化，真实实现有复杂的驱逐策略
- [ ] 状态保存/加载 — 未实现，真实实现支持保存/加载 (`src/llama-io.cpp`)
