/*
 * 单元 8: KV 缓存 - 为单元 1 导出
 *
 * 演示用于高效注意力的键值缓存。
 */

#include <cstring>
#include <memory>
#include <vector>

// 学习: KV 缓存
// 类比: 记住前面上下文的记事本
// 是什么: 存储前面词元的键和值向量
// 为什么: 避免重新计算过去词元的注意力
class KVCache {
public:
  // 学习: 缓存维度
  // 是什么: 缓存的大小参数
  // 为什么: 确定内存分配
  int n_layers = 0; // Transformer 层数
  int n_ctx = 0;    // 最大上下文长度
  int n_embd = 0;   // 嵌入维度
  int n_heads = 0;  // 注意力头数
  int head_dim = 0; // 每头维度

  // 学习: 缓存存储
  // 是什么: 实际的键和值张量
  // 为什么: 为每个位置存储计算的 K 和 V
  std::vector<float> k_cache; // [n_layers, n_ctx, n_embd]
  std::vector<float> v_cache; // [n_layers, n_ctx, n_embd]

  // 学习: 缓存状态
  // 是什么: 跟踪哪些位置已填充
  // 为什么: 知道缓存了多少历史
  int n_cached = 0; // 缓存中的词元数

  // 学习: 初始化缓存
  // 是什么: 为缓存分配内存
  // 为什么: 使用前必须完成
  bool init(int layers, int ctx, int embd, int heads);

  // 学习: 清除缓存
  // 是什么: 重置缓存为空
  // 为什么: 为新序列重新开始
  void clear();

  // 学习: 获取缓存指针
  // 是什么: 返回层的 K 和 V 指针
  // 为什么: 注意力从缓存读取
  float *get_k(int layer, int pos);
  float *get_v(int layer, int pos);

  // 学习: 存储 K、V
  // 是什么: 将 K 和 V 向量写入缓存
  // 为什么: 保存计算的值供将来使用
  void store_kv(int layer, int pos, const float *k, const float *v);

  // 学习: 获取缓存大小
  // 是什么: 返回内存使用量 (字节)
  // 为什么: 监控内存消耗
  size_t get_memory_size() const;

  // 学习: 获取缓存利用率
  // 是什么: 返回已使用缓存的百分比
  // 为什么: 监控缓存效率
  float get_utilization() const;
};

// 学习: 缓存初始化
// 是什么: 分配并清零缓存内存
// 为什么: 为使用做准备
bool KVCache::init(int layers, int ctx, int embd, int heads) {
  n_layers = layers;
  n_ctx = ctx;
  n_embd = embd;
  n_heads = heads;
  head_dim = embd / heads;

  // 分配缓存: [n_layers, n_ctx, n_embd]
  size_t cache_size = (size_t)n_layers * n_ctx * n_embd;
  k_cache.resize(cache_size);
  v_cache.resize(cache_size);

  // 初始化为零
  std::fill(k_cache.begin(), k_cache.end(), 0.0f);
  std::fill(v_cache.begin(), v_cache.end(), 0.0f);

  n_cached = 0;

  return true;
}

// 学习: 清除缓存
// 是什么: 重置所有缓存值
// 为什么: 无需重新分配即可重新开始
void KVCache::clear() {
  std::fill(k_cache.begin(), k_cache.end(), 0.0f);
  std::fill(v_cache.begin(), v_cache.end(), 0.0f);
  n_cached = 0;
}

// 学习: 获取 K 指针
// 是什么: 返回层、位置的 K 向量指针
// 为什么: 注意力读取缓存的 K 值
float *KVCache::get_k(int layer, int pos) {
  if (layer < 0 || layer >= n_layers || pos < 0 || pos >= n_ctx) {
    return nullptr;
  }
  return &k_cache[(layer * n_ctx + pos) * n_embd];
}

// 学习: 获取 V 指针
// 是什么: 返回层、位置的 V 向量指针
// 为什么: 注意力读取缓存的 V 值
float *KVCache::get_v(int layer, int pos) {
  if (layer < 0 || layer >= n_layers || pos < 0 || pos >= n_ctx) {
    return nullptr;
  }
  return &v_cache[(layer * n_ctx + pos) * n_embd];
}

// 学习: 存储 K、V
// 是什么: 将 K 和 V 向量复制到缓存
// 为什么: 保存计算的值
void KVCache::store_kv(int layer, int pos, const float *k, const float *v) {
  if (layer < 0 || layer >= n_layers || pos < 0 || pos >= n_ctx) {
    return;
  }

  float *k_dest = get_k(layer, pos);
  float *v_dest = get_v(layer, pos);

  if (k_dest && v_dest) {
    std::memcpy(k_dest, k, n_embd * sizeof(float));
    std::memcpy(v_dest, v, n_embd * sizeof(float));
  }

  if (pos >= n_cached) {
    n_cached = pos + 1;
  }
}

// 学习: 内存大小
// 是什么: 计算总内存使用量
// 为什么: 监控资源消耗
size_t KVCache::get_memory_size() const {
  return (k_cache.size() + v_cache.size()) * sizeof(float);
}

// 学习: 利用率
// 是什么: 计算已使用缓存的百分比
// 为什么: 监控效率
float KVCache::get_utilization() const {
  if (n_ctx == 0)
    return 0.0f;
  return 100.0f * n_cached / n_ctx;
}

// 学习: 缓存视图
// 是什么: 用于注意力的缓存只读视图
// 为什么: 注意力读取但不修改缓存
class KVCacheView {
public:
  const float *k_cache;
  const float *v_cache;
  int n_layers;
  int n_ctx;
  int n_embd;
  int n_cached;

  KVCacheView(const KVCache &cache)
      : k_cache(cache.k_cache.data()), v_cache(cache.v_cache.data()),
        n_layers(cache.n_layers), n_ctx(cache.n_ctx), n_embd(cache.n_embd),
        n_cached(cache.n_cached) {}

  // 获取层、位置的 K
  const float *get_k(int layer, int pos) const {
    return &k_cache[(layer * n_ctx + pos) * n_embd];
  }

  // 获取层、位置的 V
  const float *get_v(int layer, int pos) const {
    return &v_cache[(layer * n_ctx + pos) * n_embd];
  }
};

// 学习: 导出函数
extern "C" {
void *kv_cache_create(int n_layers, int n_ctx, int n_embd, int n_heads);
void kv_cache_clear(void *cache);
float *kv_cache_get_k(void *cache, int layer, int pos);
float *kv_cache_get_v(void *cache, int layer, int pos);
void kv_cache_store(void *cache, int layer, int pos, const float *k,
                    const float *v);
int kv_cache_get_n_cached(void *cache);
void kv_cache_set_n_cached(void *cache, int n);
size_t kv_cache_get_memory_size(void *cache);
float kv_cache_get_utilization(void *cache);
void kv_cache_free(void *cache);
}

// 实现
void *kv_cache_create(int n_layers, int n_ctx, int n_embd, int n_heads) {
  auto cache = std::make_unique<KVCache>();
  if (!cache->init(n_layers, n_ctx, n_embd, n_heads)) {
    return nullptr;
  }
  return cache.release();
}

void kv_cache_clear(void *cache) { ((KVCache *)cache)->clear(); }

float *kv_cache_get_k(void *cache, int layer, int pos) {
  return ((KVCache *)cache)->get_k(layer, pos);
}

float *kv_cache_get_v(void *cache, int layer, int pos) {
  return ((KVCache *)cache)->get_v(layer, pos);
}

void kv_cache_store(void *cache, int layer, int pos, const float *k,
                    const float *v) {
  ((KVCache *)cache)->store_kv(layer, pos, k, v);
}

int kv_cache_get_n_cached(void *cache) { return ((KVCache *)cache)->n_cached; }

void kv_cache_set_n_cached(void *cache, int n) {
  ((KVCache *)cache)->n_cached = n;
}

size_t kv_cache_get_memory_size(void *cache) {
  return ((KVCache *)cache)->get_memory_size();
}

float kv_cache_get_utilization(void *cache) {
  return ((KVCache *)cache)->get_utilization();
}

void kv_cache_free(void *cache) { delete (KVCache *)cache; }
