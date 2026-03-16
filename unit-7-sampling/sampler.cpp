/*
 * 单元 7: 采样 - 为单元 1 导出
 *
 * 演示词元采样策略。
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <vector>

// 学习: 词元数据
// 是什么: 带概率的词元 ID
// 为什么: 采样在概率上操作
struct TokenData {
  int id;
  float logit;
  float probability;
};

// 学习: 采样器接口
// 类比: 选择下一个词的策略
// 是什么: 采样方法的抽象基类
// 为什么: 不同用例的不同策略
class Sampler {
public:
  virtual ~Sampler() = default;

  // 学习: 采样
  // 是什么: 从 logits 中选择下一个词元
  // 为什么: 核心采样操作
  virtual int sample(const float *logits, int n_vocab) = 0;

  // 学习: 重置
  // 是什么: 清除任何内部状态
  // 为什么: 为新序列重新开始
  virtual void reset() {}
};

// 学习: 贪婪采样
// 是什么: 总是选择概率最高的词元
// 为什么: 确定性, 最适合测试
class GreedySampler : public Sampler {
public:
  int sample(const float *logits, int n_vocab) override {
    int best_id = 0;
    float best_logit = logits[0];

    for (int i = 1; i < n_vocab; i++) {
      if (logits[i] > best_logit) {
        best_logit = logits[i];
        best_id = i;
      }
    }

    return best_id;
  }
};

// 学习: 温度采样
// 是什么: softmax 前按温度缩放 logits
// 为什么: 控制随机性 (0=确定性, 1=正常, >1=更随机)
class TemperatureSampler : public Sampler {
public:
  float temperature;
  std::mt19937 rng;

  TemperatureSampler(float temp = 1.0f, unsigned seed = 42)
      : temperature(temp), rng(seed) {}

  int sample(const float *logits, int n_vocab) override {
    // 应用温度
    std::vector<float> scaled_logits(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
      scaled_logits[i] = logits[i] / temperature;
    }

    // Softmax
    float max_logit = scaled_logits[0];
    for (int i = 1; i < n_vocab; i++) {
      if (scaled_logits[i] > max_logit)
        max_logit = scaled_logits[i];
    }

    float sum = 0;
    std::vector<float> probs(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
      probs[i] = expf(scaled_logits[i] - max_logit);
      sum += probs[i];
    }

    for (int i = 0; i < n_vocab; i++) {
      probs[i] /= sum;
    }

    // 从分布中采样
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);

    float cumsum = 0;
    for (int i = 0; i < n_vocab; i++) {
      cumsum += probs[i];
      if (r <= cumsum) {
        return i;
      }
    }

    return n_vocab - 1;
  }
};

// 学习: Top-k 采样
// 是什么: 只考虑前 k 个词元
// 为什么: 防止采样非常不可能的词元
class TopKSampler : public Sampler {
public:
  int k;
  float temperature;
  std::mt19937 rng;

  TopKSampler(int k_val = 40, float temp = 1.0f, unsigned seed = 42)
      : k(k_val), temperature(temp), rng(seed) {}

  int sample(const float *logits, int n_vocab) override {
    // 创建词元数据
    std::vector<TokenData> tokens;
    tokens.reserve(n_vocab);

    for (int i = 0; i < n_vocab; i++) {
      tokens.push_back({i, logits[i] / temperature, 0.0f});
    }

    // 按 logit 排序 (降序)
    std::sort(tokens.begin(), tokens.end(),
              [](const TokenData &a, const TokenData &b) {
                return a.logit > b.logit;
              });

    // 只保留前 k 个
    if ((int)tokens.size() > k) {
      tokens.resize(k);
    }

    // 在前 k 个上 softmax
    float max_logit = tokens[0].logit;
    float sum = 0;
    for (auto &t : tokens) {
      t.probability = expf(t.logit - max_logit);
      sum += t.probability;
    }

    for (auto &t : tokens) {
      t.probability /= sum;
    }

    // 采样
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);

    float cumsum = 0;
    for (const auto &t : tokens) {
      cumsum += t.probability;
      if (r <= cumsum) {
        return t.id;
      }
    }

    return tokens.back().id;
  }
};

// 学习: Top-p (核) 采样
// 是什么: 从累积概率 >= p 的最小集合中采样
// 为什么: 基于置信度的动态词表大小
class TopPSampler : public Sampler {
public:
  float p;
  float temperature;
  std::mt19937 rng;

  TopPSampler(float p_val = 0.9f, float temp = 1.0f, unsigned seed = 42)
      : p(p_val), temperature(temp), rng(seed) {}

  int sample(const float *logits, int n_vocab) override {
    // 创建词元数据
    std::vector<TokenData> tokens;
    tokens.reserve(n_vocab);

    for (int i = 0; i < n_vocab; i++) {
      tokens.push_back({i, logits[i] / temperature, 0.0f});
    }

    // 按 logit 排序 (降序)
    std::sort(tokens.begin(), tokens.end(),
              [](const TokenData &a, const TokenData &b) {
                return a.logit > b.logit;
              });

    // Softmax
    float max_logit = tokens[0].logit;
    float sum = 0;
    for (auto &t : tokens) {
      t.probability = expf(t.logit - max_logit);
      sum += t.probability;
    }

    for (auto &t : tokens) {
      t.probability /= sum;
    }

    // 找到核
    float cumsum = 0;
    size_t cutoff = tokens.size();
    for (size_t i = 0; i < tokens.size(); i++) {
      cumsum += tokens[i].probability;
      if (cumsum >= p) {
        cutoff = i + 1;
        break;
      }
    }

    tokens.resize(cutoff);

    // 重新归一化
    sum = 0;
    for (const auto &t : tokens)
      sum += t.probability;
    for (auto &t : tokens)
      t.probability /= sum;

    // 采样
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);

    cumsum = 0;
    for (const auto &t : tokens) {
      cumsum += t.probability;
      if (r <= cumsum) {
        return t.id;
      }
    }

    return tokens.back().id;
  }
};

// 学习: 采样器链
// 是什么: 组合多个采样器
// 为什么: 按顺序应用多种策略
class SamplerChain : public Sampler {
public:
  std::vector<std::unique_ptr<Sampler>> samplers;

  void add(std::unique_ptr<Sampler> sampler) {
    samplers.push_back(std::move(sampler));
  }

  int sample(const float *logits, int n_vocab) override {
    // 简化: 只使用第一个采样器
    // 真实实现会链式调用
    if (!samplers.empty()) {
      return samplers[0]->sample(logits, n_vocab);
    }
    return 0;
  }

  void reset() override {
    for (auto &s : samplers) {
      s->reset();
    }
  }
};

// 学习: 导出函数
extern "C" {
void *sampler_create_greedy();
void *sampler_create_temperature(float temp);
void *sampler_create_top_k(int k, float temp);
void *sampler_create_top_p(float p, float temp);
void *sampler_chain_create();
void sampler_chain_add(void *chain, void *sampler);
int sampler_sample(void *sampler, const float *logits, int n_vocab);
void sampler_reset(void *sampler);
void sampler_free(void *sampler);
}

// 实现
void *sampler_create_greedy() { return new GreedySampler(); }

void *sampler_create_temperature(float temp) {
  return new TemperatureSampler(temp);
}

void *sampler_create_top_k(int k, float temp) {
  return new TopKSampler(k, temp);
}

void *sampler_create_top_p(float p, float temp) {
  return new TopPSampler(p, temp);
}

void *sampler_chain_create() { return new SamplerChain(); }

void sampler_chain_add(void *chain, void *sampler) {
  ((SamplerChain *)chain)->add(std::unique_ptr<Sampler>((Sampler *)sampler));
}

int sampler_sample(void *sampler, const float *logits, int n_vocab) {
  return ((Sampler *)sampler)->sample(logits, n_vocab);
}

void sampler_reset(void *sampler) { ((Sampler *)sampler)->reset(); }

void sampler_free(void *sampler) { delete (Sampler *)sampler; }
