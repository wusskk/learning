/*
 * 单元 1: 整体概览 - 端到端 LLM 推理
 *
 * 本单元通过导入和协调所有其他单元，演示完整的 llama.cpp 推理流程。
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// 其他单元的前向声明
class Model;
class Tokenizer;
class Context;
class Sampler;
class KVCache;
struct ContextParams;
class ContextFactory;
struct Batch;
class GreedySampler;
class InferenceGraph;
class ModelLoader;

// 外部函数声明
extern "C" {
void *model_loader_create();
void *model_load(void *loader, const char *path);
const char *model_get_info(void *model);
int model_get_vocab_size(void *model);
int model_get_embedding_dim(void *model);
int model_get_num_layers(void *model);
int model_get_num_heads(void *model);
void model_free(void *model);

void *tokenizer_create();
void tokenizer_build_vocab(void *tokenizer);
int tokenizer_tokenize(void *tokenizer, const char *text, int *tokens,
                       int max_tokens);
const char *tokenizer_detokenize(void *tokenizer, const int *tokens,
                                 int n_tokens);
const char *tokenizer_token_to_piece(void *tokenizer, int token);
int tokenizer_is_eog(void *tokenizer, int token);
int tokenizer_vocab_size(void *tokenizer);
void tokenizer_free(void *tokenizer);

void *context_create(void *model, uint32_t n_ctx, uint32_t n_batch);
void context_reset(void *context);
float *context_get_logits(void *context);
uint32_t context_get_n_past(void *context);
void context_set_n_past(void *context, uint32_t n_past);
void context_free(void *context);

void *sampler_create_greedy();
int sampler_sample(void *sampler, const float *logits, int n_vocab);
void sampler_free(void *sampler);

void *kv_cache_create(int n_layers, int n_ctx, int n_embd, int n_heads);
void kv_cache_clear(void *cache);
size_t kv_cache_get_memory_size(void *cache);
float kv_cache_get_utilization(void *cache);
void kv_cache_free(void *cache);

void *batch_create(const int *tokens, int n_tokens);
void batch_free(void *batch);
int graph_decode(void *context, void *model, void *batch, float *logits);
}

// 学习: 完整的 LLM 流程
// 类比: 文本生成的流水线
// 是什么: 协调所有组件
// 为什么: 端到端推理
class LLMPipeline {
public:
  // 各单元的组件
  void *model = nullptr;     // 单元 3
  void *tokenizer = nullptr; // 单元 4
  void *context = nullptr;   // 单元 5
  void *sampler = nullptr;   // 单元 7
  void *kv_cache = nullptr;  // 单元 8

  int n_vocab = 0;
  int n_embd = 0;
  int n_layers = 0;
  int n_heads = 0;

  bool initialized = false;

  // 学习: 初始化流程
  // 是什么: 设置所有组件
  // 为什么: 为推理做准备
  bool init(const char *model_path);

  // 学习: 生成文本
  // 是什么: 主生成循环
  // 为什么: 从提示词生成输出
  void generate(const char *prompt, int max_tokens);

  // 学习: 处理单个词元
  // 是什么: 单次前向传播
  // 为什么: 核心生成步骤
  int process_token(int token_id);
};

bool LLMPipeline::init(const char *model_path) {
  printf("正在初始化 LLM 流程...\n\n");

  // 学习: 步骤 1 - 加载模型 (单元 3)
  // 类比: 用知识加载"大脑"
  // 是什么: 从文件加载模型权重
  // 为什么: 推理需要参数
  printf("[1/5] 正在加载模型: %s\n", model_path);
  void *loader = model_loader_create();
  model = model_load(loader, model_path);
  if (!model) {
    printf("      模型加载失败\n");
    return false;
  }

  n_vocab = model_get_vocab_size(model);
  n_embd = model_get_embedding_dim(model);
  n_layers = model_get_num_layers(model);
  n_heads = model_get_num_heads(model);

  printf("      模型已加载: %d 词表, %d 层, %d 维度\n", n_vocab, n_layers,
         n_embd);

  // 学习: 步骤 2 - 初始化分词器 (单元 4)
  // 类比: 设置翻译器
  // 是什么: 创建词表和分词功能
  // 为什么: 在文本和词元之间转换
  printf("[2/5] 正在初始化分词器...\n");
  tokenizer = tokenizer_create();
  tokenizer_build_vocab(tokenizer);
  printf("      词表大小: %d\n", tokenizer_vocab_size(tokenizer));

  // 学习: 步骤 3 - 创建上下文 (单元 5)
  // 类比: 准备工作空间
  // 是什么: 为推理分配内存
  // 为什么: 保存激活值和状态
  printf("[3/5] 正在创建推理上下文...\n");
  context = context_create(model, 512, 512);
  if (!context) {
    printf("      上下文创建失败\n");
    return false;
  }
  printf("      上下文已创建\n");

  // 学习: 步骤 4 - 初始化采样器 (单元 7)
  // 类比: 选择选择策略
  // 是什么: 设置词元采样
  // 为什么: 控制生成随机性
  printf("[4/5] 正在初始化采样器...\n");
  sampler = sampler_create_greedy();
  printf("      使用贪婪采样\n");

  // 学习: 步骤 5 - 设置 KV 缓存 (单元 8)
  // 类比: 准备记事本
  // 是什么: 分配注意力缓存
  // 为什么: 高效的注意力计算
  printf("[5/5] 正在设置 KV 缓存...\n");
  kv_cache = kv_cache_create(n_layers, 512, n_embd, n_heads);
  if (kv_cache) {
    float mem_mb = kv_cache_get_memory_size(kv_cache) / (1024.0f * 1024.0f);
    printf("      缓存大小: %.2f MB\n", mem_mb);
  }

  initialized = true;
  printf("\n流程初始化成功!\n\n");
  return true;
}

int LLMPipeline::process_token(int token_id) {
  // 创建包含单个词元的批次
  int tokens[1] = {token_id};
  void *batch = batch_create(tokens, 1);

  // 从上下文获取 logits 缓冲区
  float *logits = context_get_logits(context);

  // 运行推理 (单元 6)
  graph_decode(context, model, batch, logits);

  // 采样下一个词元 (单元 7)
  int next_token = sampler_sample(sampler, logits, n_vocab);

  // 更新位置
  uint32_t n_past = context_get_n_past(context);
  context_set_n_past(context, n_past + 1);

  batch_free(batch);

  return next_token;
}

void LLMPipeline::generate(const char *prompt, int max_tokens) {
  if (!initialized) {
    printf("错误: 流程未初始化\n");
    return;
  }

  printf("正在生成文本...\n");
  printf("提示词: \"%s\"\n", prompt);
  printf("最大词元数: %d\n\n", max_tokens);

  // 学习: 分词提示词 (单元 4)
  // 是什么: 将文本转换为词元 ID
  // 为什么: 模型操作的是词元
  printf("正在分词提示词...\n");
  int prompt_tokens[256];
  int n_prompt_tokens =
      tokenizer_tokenize(tokenizer, prompt, prompt_tokens, 256);
  printf("提示词词元: %d\n", n_prompt_tokens);

  // 学习: 处理提示词词元
  // 是什么: 通过模型前向传播
  // 为什么: 用提示词构建 KV 缓存
  printf("正在处理提示词...\n");

  for (int i = 0; i < n_prompt_tokens; i++) {
    // 处理每个提示词词元
    int single_token[1] = {prompt_tokens[i]};
    void *batch = batch_create(single_token, 1);

    float *logits = context_get_logits(context);
    graph_decode(context, model, batch, logits);

    uint32_t n_past = context_get_n_past(context);
    context_set_n_past(context, n_past + 1);

    batch_free(batch);
  }
  printf("提示词已处理, n_past = %d\n", context_get_n_past(context));

  // 学习: 生成新词元
  // 是什么: 自回归生成循环
  // 为什么: 逐个词元生成输出
  printf("\n正在生成回复:\n");
  printf("--------------------\n");

  // 打印提示词
  const char *prompt_text =
      tokenizer_detokenize(tokenizer, prompt_tokens, n_prompt_tokens);
  printf("%s", prompt_text);

  int prev_token = prompt_tokens[n_prompt_tokens - 1];

  for (int i = 0; i < max_tokens; i++) {
    // 处理最后一个词元以获取 logits
    int next_token = process_token(prev_token);

    // 检查是否生成结束
    if (tokenizer_is_eog(tokenizer, next_token)) {
      printf("\n[生成结束 - EOS 词元]\n");
      break;
    }

    // 将词元转换为文本并打印
    const char *piece = tokenizer_token_to_piece(tokenizer, next_token);
    printf("%s", piece);

    prev_token = next_token;

    // 演示的简单停止条件
    if (i >= max_tokens - 1) {
      printf("\n[达到最大词元数]\n");
    }
  }

  printf("\n--------------------\n");
  printf("\n生成了 %d 个词元\n", max_tokens);
  printf("最终 n_past = %d\n", context_get_n_past(context));
  if (kv_cache) {
    printf("KV 缓存利用率: %.1f%%\n", kv_cache_get_utilization(kv_cache));
  }
}

// 学习: 主入口点
// 是什么: 演示完整流程
// 为什么: 展示所有单元如何协同工作
int main(int argc, char **argv) {
  printf("========================================\n");
  printf("  llama.cpp 速通 - 单元 1: 整体概览\n");
  printf("========================================\n\n");

  // 学习: 这是完整流程:
  // 1. 加载模型 (单元 3)
  // 2. 初始化分词器 (单元 4)
  // 3. 创建上下文 (单元 5)
  // 4. 设置采样器 (单元 7)
  // 5. 初始化 KV 缓存 (单元 8)
  // 6. 分词输入 (单元 4)
  // 7. 运行推理图 (单元 6)
  // 8. 采样输出 (单元 7)
  // 9. 对每个词元重复 7-8

  LLMPipeline pipeline;

  // 使用模拟模型路径初始化
  const char *model_path = (argc > 1) ? argv[1] : "demo_model.gguf";
  if (!pipeline.init(model_path)) {
    printf("流程初始化失败\n");
    return 1;
  }

  // 生成文本
  const char *prompt = (argc > 2) ? argv[2] : "Hello my name is";
  int max_tokens = (argc > 3) ? atoi(argv[3]) : 10;

  pipeline.generate(prompt, max_tokens);

  // 清理
  if (pipeline.model)
    model_free(pipeline.model);
  if (pipeline.tokenizer)
    tokenizer_free(pipeline.tokenizer);
  if (pipeline.context)
    context_free(pipeline.context);
  if (pipeline.sampler)
    sampler_free(pipeline.sampler);
  if (pipeline.kv_cache)
    kv_cache_free(pipeline.kv_cache);

  printf("\n========================================\n");
  printf("流程演示完成!\n");
  printf("\n关键要点:\n");
  printf("- 模型加载提供权重\n");
  printf("- 分词器桥接文本和词元\n");
  printf("- 上下文保存推理状态\n");
  printf("- 推理图计算前向传播\n");
  printf("- 采样器选择下一个词元\n");
  printf("- KV 缓存实现高效生成\n");
  printf("\n查看其他单元以深入了解每个组件。\n");
  printf("========================================\n");

  return 0;
}
