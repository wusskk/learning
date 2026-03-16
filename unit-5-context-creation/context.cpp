/*
 * 单元 5: 上下文创建 - 为单元 1 导出
 *
 * 演示推理上下文设置和内存管理。
 */

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

// 其他单元的前向声明
class Model;

// 学习: 上下文参数
// 是什么: 上下文创建的配置
// 为什么: 控制内存使用和行为
struct ContextParams {
  uint32_t n_ctx = 512;    // 上下文窗口大小
  uint32_t n_batch = 512;  // 最大批次大小
  uint32_t n_ubatch = 512; // 微批次大小
  uint32_t n_seq_max = 1;  // 最大序列数
  bool no_perf = false;    // 禁用性能指标

  // 内存管理
  bool use_mmap = true;   // 使用内存映射
  bool use_mlock = false; // 锁定内存 (防止交换)
};

// 学习: 上下文类
// 类比: 运行推理的工作空间
// 是什么: 保存生成所需的所有状态
// 为什么: 封装推理状态
class Context {
public:
  // 学习: 上下文维度
  // 是什么: 此上下文的大小参数
  // 为什么: 确定内存分配
  uint32_t n_ctx = 0;   // 上下文长度
  uint32_t n_batch = 0; // 批次大小
  uint32_t n_embd = 0;  // 嵌入维度

  // 学习: 内存缓冲区
  // 是什么: 存储激活值和中间结果
  // 为什么: 可重复使用的内存以提高效率
  std::vector<float> embd_buffer;   // 词元嵌入
  std::vector<float> logits_buffer; // 输出 logits
  std::vector<float> kv_cache_k;    // 键缓存
  std::vector<float> kv_cache_v;    // 值缓存

  // 学习: 状态跟踪
  // 是什么: 序列中的当前位置
  // 为什么: 跟踪生成进度
  uint32_t n_past = 0; // 已处理的词元数
  uint32_t n_cur = 0;  // 当前位置

  // 学习: 模型引用
  // 是什么: 指向加载模型的指针
  // 为什么: 上下文需要模型权重
  Model *model = nullptr;

  // 学习: 初始化上下文
  // 是什么: 设置内存和状态
  // 为什么: 为推理做准备
  bool init(Model *m, const ContextParams &params);

  // 学习: 重置上下文
  // 是什么: 清除状态以开始新序列
  // 为什么: 重用上下文进行多次生成
  void reset();

  // 学习: 获取 logits
  // 是什么: 返回输出概率
  // 为什么: 用于采样下一个词元
  float *get_logits();

  // 学习: 获取嵌入
  // 是什么: 返回词元嵌入
  // 为什么: Transformer 的输入
  float *get_embeddings();
};

// 学习: 上下文初始化
// 是什么: 分配内存并设置状态
// 为什么: 推理前必须完成
bool Context::init(Model *m, const ContextParams &params) {
  model = m;
  n_ctx = params.n_ctx;
  n_batch = params.n_batch;

  // 获取模型维度 (简化 - 会查询实际模型)
  n_embd = 128; // 演示大小
  int n_vocab = 1000;
  int n_layers = 2;
  int n_heads = 4;
  (void)n_heads; // 简化版本中未使用

  // 分配嵌入缓冲区
  // [n_batch, n_embd]
  embd_buffer.resize(n_batch * n_embd);

  // 分配 logits 缓冲区
  // [n_batch, n_vocab]
  logits_buffer.resize(n_batch * n_vocab);

  // 分配 KV 缓存
  // [n_layers, n_ctx, n_embd] 用于 K 和 V
  kv_cache_k.resize(n_layers * n_ctx * n_embd);
  kv_cache_v.resize(n_layers * n_ctx * n_embd);

  // 初始化为零
  std::fill(embd_buffer.begin(), embd_buffer.end(), 0.0f);
  std::fill(logits_buffer.begin(), logits_buffer.end(), 0.0f);
  std::fill(kv_cache_k.begin(), kv_cache_k.end(), 0.0f);
  std::fill(kv_cache_v.begin(), kv_cache_v.end(), 0.0f);

  n_past = 0;
  n_cur = 0;

  return true;
}

// 学习: 重置上下文
// 是什么: 清除所有状态
// 为什么: 无需重新分配即可重新开始
void Context::reset() {
  n_past = 0;
  n_cur = 0;

  std::fill(embd_buffer.begin(), embd_buffer.end(), 0.0f);
  std::fill(logits_buffer.begin(), logits_buffer.end(), 0.0f);
  std::fill(kv_cache_k.begin(), kv_cache_k.end(), 0.0f);
  std::fill(kv_cache_v.begin(), kv_cache_v.end(), 0.0f);
}

float *Context::get_logits() { return logits_buffer.data(); }

float *Context::get_embeddings() { return embd_buffer.data(); }

// 学习: 上下文工厂
// 是什么: 创建和初始化上下文
// 为什么: 封装创建逻辑
class ContextFactory {
public:
  static std::unique_ptr<Context> create(Model *model,
                                         const ContextParams &params);
};

std::unique_ptr<Context> ContextFactory::create(Model *model,
                                                const ContextParams &params) {
  auto ctx = std::make_unique<Context>();
  if (!ctx->init(model, params)) {
    return nullptr;
  }
  return ctx;
}

// 学习: 为单元 1 导出函数
extern "C" {
void *context_create(void *model, uint32_t n_ctx, uint32_t n_batch);
void context_reset(void *context);
float *context_get_logits(void *context);
float *context_get_embeddings(void *context);
uint32_t context_get_n_past(void *context);
void context_set_n_past(void *context, uint32_t n_past);
void context_free(void *context);
}

// 实现
void *context_create(void *model, uint32_t n_ctx, uint32_t n_batch) {
  ContextParams params;
  params.n_ctx = n_ctx;
  params.n_batch = n_batch;

  auto ctx = std::make_unique<Context>();
  if (!ctx->init((Model *)model, params)) {
    return nullptr;
  }
  return ctx.release();
}

void context_reset(void *context) { ((Context *)context)->reset(); }

float *context_get_logits(void *context) {
  return ((Context *)context)->get_logits();
}

float *context_get_embeddings(void *context) {
  return ((Context *)context)->get_embeddings();
}

uint32_t context_get_n_past(void *context) {
  return ((Context *)context)->n_past;
}

void context_set_n_past(void *context, uint32_t n_past) {
  ((Context *)context)->n_past = n_past;
}

void context_free(void *context) { delete (Context *)context; }
