/*
 * 单元 6: 推理图 - 为单元 1 导出
 *
 * 演示 Transformer 计算图构建。
 */

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

// 前向声明
class Model;
class Context;

// 学习: 批次结构
// 是什么: 保存要处理的输入词元
// 为什么: 批次处理提高效率
struct Batch {
  std::vector<int32_t> tokens;    // 词元 ID
  std::vector<int32_t> positions; // 序列中的位置
  int32_t n_tokens = 0;           // 词元数量

  // 学习: 从词元创建批次
  // 是什么: 打包词元用于推理
  // 为什么: 标准输入格式
  static Batch from_tokens(const std::vector<int32_t> &token_ids);
};

Batch Batch::from_tokens(const std::vector<int32_t> &token_ids) {
  Batch batch;
  batch.tokens = token_ids;
  batch.n_tokens = (int32_t)token_ids.size();
  batch.positions.resize(token_ids.size());
  for (size_t i = 0; i < token_ids.size(); i++) {
    batch.positions[i] = (int32_t)i;
  }
  return batch;
}

// 学习: 注意力计算
// 类比: 每个词元"关注"所有前面的词元
// 是什么: 计算缩放点积注意力
// 为什么: Transformer 架构的核心
class Attention {
public:
  // 学习: 前向传播
  // 是什么: 计算一层的注意力
  // 为什么: 更新隐藏状态
  static void forward(float *output,          // 输出嵌入 [n_tokens, n_embd]
                      const float *input,     // 输入嵌入 [n_tokens, n_embd]
                      const float *q_weights, // Q 投影权重
                      const float *k_weights, // K 投影权重
                      const float *v_weights, // V 投影权重
                      const float *o_weights, // 输出投影权重
                      float *kv_cache_k,      // 键缓存 [n_ctx, n_embd]
                      float *kv_cache_v,      // 值缓存 [n_ctx, n_embd]
                      int n_tokens,           // 批次中的词元数
                      int n_past,             // 已处理的词元数
                      int n_embd,             // 嵌入维度
                      int n_heads,            // 注意力头数
                      int n_ctx               // 上下文长度
  );
};

// 学习: 缩放点积注意力
// 是什么: attention(Q, K, V) = softmax(Q*K^T / sqrt(d_k)) * V
// 为什么: 允许词元相互"查看"
void Attention::forward(float *output, const float *input,
                        const float *q_weights, const float *k_weights,
                        const float *v_weights, const float *o_weights,
                        float *kv_cache_k, float *kv_cache_v, int n_tokens,
                        int n_past, int n_embd, int n_heads, int /*n_ctx*/) {
  int head_dim = n_embd / n_heads;
  int total_tokens = n_past + n_tokens;

  // 临时缓冲区
  std::vector<float> q(n_tokens * n_embd);
  std::vector<float> k(n_tokens * n_embd);
  std::vector<float> v(n_tokens * n_embd);

  // 计算 Q、K、V 投影
  // Q = input @ q_weights
  // K = input @ k_weights
  // V = input @ v_weights
  for (int t = 0; t < n_tokens; t++) {
    for (int e = 0; e < n_embd; e++) {
      float q_sum = 0, k_sum = 0, v_sum = 0;
      for (int i = 0; i < n_embd; i++) {
        float inp = input[t * n_embd + i];
        q_sum += inp * q_weights[i * n_embd + e];
        k_sum += inp * k_weights[i * n_embd + e];
        v_sum += inp * v_weights[i * n_embd + e];
      }
      q[t * n_embd + e] = q_sum;
      k[t * n_embd + e] = k_sum;
      v[t * n_embd + e] = v_sum;
    }
  }

  // 将 K、V 存储到缓存
  for (int t = 0; t < n_tokens; t++) {
    int cache_pos = n_past + t;
    for (int e = 0; e < n_embd; e++) {
      kv_cache_k[cache_pos * n_embd + e] = k[t * n_embd + e];
      kv_cache_v[cache_pos * n_embd + e] = v[t * n_embd + e];
    }
  }

  // 为每个头计算注意力
  std::vector<float> attn_output(n_tokens * n_embd);

  for (int h = 0; h < n_heads; h++) {
    int head_offset = h * head_dim;

    for (int t = 0; t < n_tokens; t++) {
      // 计算此词元的注意力分数
      std::vector<float> scores(total_tokens);

      for (int s = 0; s < total_tokens; s++) {
        float score = 0;
        for (int d = 0; d < head_dim; d++) {
          float q_val = q[t * n_embd + head_offset + d];
          float k_val = kv_cache_k[s * n_embd + head_offset + d];
          score += q_val * k_val;
        }
        scores[s] = score / sqrtf((float)head_dim);
      }

      // Softmax
      float max_score = scores[0];
      for (int s = 1; s < total_tokens; s++) {
        if (scores[s] > max_score)
          max_score = scores[s];
      }

      float sum_exp = 0;
      for (int s = 0; s < total_tokens; s++) {
        scores[s] = expf(scores[s] - max_score);
        sum_exp += scores[s];
      }

      for (int s = 0; s < total_tokens; s++) {
        scores[s] /= sum_exp;
      }

      // 值的加权和
      for (int d = 0; d < head_dim; d++) {
        float val = 0;
        for (int s = 0; s < total_tokens; s++) {
          val += scores[s] * kv_cache_v[s * n_embd + head_offset + d];
        }
        attn_output[t * n_embd + head_offset + d] = val;
      }
    }
  }

  // 输出投影
  // output = attn_output @ o_weights
  for (int t = 0; t < n_tokens; t++) {
    for (int e = 0; e < n_embd; e++) {
      float sum = 0;
      for (int i = 0; i < n_embd; i++) {
        sum += attn_output[t * n_embd + i] * o_weights[i * n_embd + e];
      }
      output[t * n_embd + e] = sum;
    }
  }
}

// 学习: 前馈网络
// 是什么: 位置-wise 全连接层
// 为什么: 添加非线性和容量
class FeedForward {
public:
  static void forward(float *output, const float *input,
                      const float *up_weights,   // [n_embd, n_ff]
                      const float *down_weights, // [n_ff, n_embd]
                      int n_tokens, int n_embd, int n_ff);
};

// 学习: SwiGLU 激活
// 是什么: Swish(x) = x * sigmoid(x)
// 为什么: 现代激活函数
static float swish(float x) { return x / (1.0f + expf(-x)); }

void FeedForward::forward(float *output, const float *input,
                          const float *up_weights, const float *down_weights,
                          int n_tokens, int n_embd, int n_ff) {
  std::vector<float> hidden(n_tokens * n_ff);

  // 上投影: hidden = input @ up_weights
  for (int t = 0; t < n_tokens; t++) {
    for (int f = 0; f < n_ff; f++) {
      float sum = 0;
      for (int e = 0; e < n_embd; e++) {
        sum += input[t * n_embd + e] * up_weights[e * n_ff + f];
      }
      // 应用激活
      hidden[t * n_ff + f] = swish(sum);
    }
  }

  // 下投影: output = hidden @ down_weights
  for (int t = 0; t < n_tokens; t++) {
    for (int e = 0; e < n_embd; e++) {
      float sum = 0;
      for (int f = 0; f < n_ff; f++) {
        sum += hidden[t * n_ff + f] * down_weights[f * n_embd + e];
      }
      output[t * n_embd + e] = sum;
    }
  }
}

// 学习: 层归一化
// 是什么: 跨特征维度归一化
// 为什么: 稳定训练和推理
static void layer_norm(float *output, const float *input, const float *weight,
                       int n_tokens, int n_embd) {
  for (int t = 0; t < n_tokens; t++) {
    // 计算均值
    float mean = 0;
    for (int e = 0; e < n_embd; e++) {
      mean += input[t * n_embd + e];
    }
    mean /= n_embd;

    // 计算方差
    float var = 0;
    for (int e = 0; e < n_embd; e++) {
      float diff = input[t * n_embd + e] - mean;
      var += diff * diff;
    }
    var /= n_embd;

    // 归一化
    float inv_std = 1.0f / sqrtf(var + 1e-5f);
    for (int e = 0; e < n_embd; e++) {
      output[t * n_embd + e] =
          (input[t * n_embd + e] - mean) * inv_std * weight[e];
    }
  }
}

// 学习: 推理图
// 是什么: 通过 Transformer 的完整前向传播
// 为什么: 从输入词元生成 logits
class InferenceGraph {
public:
  // 学习: 解码
  // 是什么: 为一个批次运行前向传播
  // 为什么: 核心推理操作
  static int decode(void *context, void *model, const Batch &batch,
                    float *logits);
};

// 简化的模型权重访问 (来自实际模型)
struct ModelWeightsPtr {
  float *token_embd;
  float *q_weights;
  float *k_weights;
  float *v_weights;
  float *o_weights;
  float *ffn_up;
  float *ffn_down;
  float *ln1_weight;
  float *ln2_weight;
  float *output_norm;
  float *output_weight;
  int n_embd;
  int n_heads;
  int n_ff;
  int n_layers;
  int n_vocab;
};

// 获取权重的模拟函数 (真实代码中来自 Model)
ModelWeightsPtr get_mock_weights();

ModelWeightsPtr get_mock_weights() {
  static std::vector<float> token_embd(1000 * 128);
  static std::vector<float> q_weights(128 * 128);
  static std::vector<float> k_weights(128 * 128);
  static std::vector<float> v_weights(128 * 128);
  static std::vector<float> o_weights(128 * 128);
  static std::vector<float> ffn_up(128 * 256);
  static std::vector<float> ffn_down(256 * 128);
  static std::vector<float> ln1_weight(128, 1.0f);
  static std::vector<float> ln2_weight(128, 1.0f);
  static std::vector<float> output_norm(128, 1.0f);
  static std::vector<float> output_weight(1000 * 128);

  // 用小的随机值初始化
  for (auto &w : token_embd)
    w = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
  for (auto &w : q_weights)
    w = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
  for (auto &w : k_weights)
    w = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
  for (auto &w : v_weights)
    w = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
  for (auto &w : o_weights)
    w = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
  for (auto &w : ffn_up)
    w = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
  for (auto &w : ffn_down)
    w = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;
  for (auto &w : output_weight)
    w = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;

  return {token_embd.data(),
          q_weights.data(),
          k_weights.data(),
          v_weights.data(),
          o_weights.data(),
          ffn_up.data(),
          ffn_down.data(),
          ln1_weight.data(),
          ln2_weight.data(),
          output_norm.data(),
          output_weight.data(),
          128,
          4,
          256,
          2,
          1000};
}

int InferenceGraph::decode(void *context, void *model, const Batch &batch,
                           float *logits) {
  (void)model; // 会使用实际模型
  (void)context;

  auto w = get_mock_weights();

  int n_tokens = batch.n_tokens;
  int n_embd = w.n_embd;
  int n_ff = w.n_ff;
  int n_heads = w.n_heads;
  int n_vocab = w.n_vocab;

  // 嵌入
  std::vector<float> embeddings(n_tokens * n_embd);
  for (int t = 0; t < n_tokens; t++) {
    int token_id = batch.tokens[t];
    for (int e = 0; e < n_embd; e++) {
      embeddings[t * n_embd + e] = w.token_embd[token_id * n_embd + e];
    }
  }

  // Transformer 层 (简化 - 仅一层)
  std::vector<float> layer_input = embeddings;
  std::vector<float> layer_output(n_tokens * n_embd);
  std::vector<float> attn_output(n_tokens * n_embd);
  std::vector<float> ffn_output(n_tokens * n_embd);

  // 模拟 KV 缓存 (来自上下文)
  static std::vector<float> kv_cache_k(512 * 128);
  static std::vector<float> kv_cache_v(512 * 128);
  static int n_past = 0;

  // 层归一化 1
  layer_norm(layer_output.data(), layer_input.data(), w.ln1_weight, n_tokens,
             n_embd);

  // 自注意力
  Attention::forward(attn_output.data(), layer_output.data(), w.q_weights,
                     w.k_weights, w.v_weights, w.o_weights, kv_cache_k.data(),
                     kv_cache_v.data(), n_tokens, n_past, n_embd, n_heads, 512);

  // 残差连接
  for (size_t i = 0; i < layer_input.size(); i++) {
    attn_output[i] += layer_input[i];
  }

  // 层归一化 2
  layer_norm(layer_output.data(), attn_output.data(), w.ln2_weight, n_tokens,
             n_embd);

  // 前馈
  FeedForward::forward(ffn_output.data(), layer_output.data(), w.ffn_up,
                       w.ffn_down, n_tokens, n_embd, n_ff);

  // 残差连接
  for (size_t i = 0; i < attn_output.size(); i++) {
    layer_output[i] = ffn_output[i] + attn_output[i];
  }

  // 最终层归一化
  layer_norm(layer_output.data(), layer_output.data(), w.output_norm, n_tokens,
             n_embd);

  // 输出投影: logits = layer_output @ output_weight
  for (int t = 0; t < n_tokens; t++) {
    for (int v = 0; v < n_vocab; v++) {
      float sum = 0;
      for (int e = 0; e < n_embd; e++) {
        sum += layer_output[t * n_embd + e] * w.output_weight[v * n_embd + e];
      }
      logits[t * n_vocab + v] = sum;
    }
  }

  n_past += n_tokens;

  return 0;
}

// 学习: 导出函数
extern "C" {
void *batch_create(const int *tokens, int n_tokens);
void batch_free(void *batch);
int graph_decode(void *context, void *model, void *batch, float *logits);
}

void *batch_create(const int *tokens, int n_tokens) {
  auto batch = std::make_unique<Batch>();
  batch->tokens.resize(n_tokens);
  batch->positions.resize(n_tokens);
  for (int i = 0; i < n_tokens; i++) {
    batch->tokens[i] = tokens[i];
    batch->positions[i] = i;
  }
  batch->n_tokens = n_tokens;
  return batch.release();
}

void batch_free(void *batch) { delete (Batch *)batch; }

int graph_decode(void *context, void *model, void *batch, float *logits) {
  return InferenceGraph::decode(context, model, *(Batch *)batch, logits);
}
