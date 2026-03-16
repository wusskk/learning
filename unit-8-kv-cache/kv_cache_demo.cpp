/*
 * 单元 8: KV 缓存演示
 */

#include "kv_cache.cpp"
#include <cstdio>
#include <vector>

int main() {
  printf("=== KV 缓存演示 ===\n\n");

  // 创建 KV 缓存
  int n_layers = 2;
  int n_ctx = 512;
  int n_embd = 128;
  int n_heads = 4;

  printf("创建 KV 缓存:\n");
  printf("  层数: %d\n", n_layers);
  printf("  上下文: %d\n", n_ctx);
  printf("  嵌入维度: %d\n", n_embd);
  printf("  头数: %d\n\n", n_heads);

  void *cache = kv_cache_create(n_layers, n_ctx, n_embd, n_heads);

  if (cache) {
    printf("缓存创建成功!\n");
    printf("内存大小: %.2f MB\n",
           kv_cache_get_memory_size(cache) / (1024.0f * 1024.0f));
    printf("初始利用率: %.1f%%\n", kv_cache_get_utilization(cache));

    // 模拟存储一些 K、V 值
    printf("\n存储 K、V 值...\n");
    std::vector<float> k_values(n_embd);
    std::vector<float> v_values(n_embd);

    for (int i = 0; i < n_embd; i++) {
      k_values[i] = (float)i * 0.01f;
      v_values[i] = (float)i * 0.02f;
    }

    // 存储在层 0, 位置 0
    kv_cache_store(cache, 0, 0, k_values.data(), v_values.data());
    printf("存储在层 0, 位置 0\n");

    // 存储在层 0, 位置 1
    kv_cache_store(cache, 0, 1, k_values.data(), v_values.data());
    printf("存储在层 0, 位置 1\n");

    // 存储在层 1, 位置 0
    kv_cache_store(cache, 1, 0, k_values.data(), v_values.data());
    printf("存储在层 1, 位置 0\n");

    printf("\n缓存利用率: %.1f%%\n", kv_cache_get_utilization(cache));

    // 检索值
    printf("\n从层 0, 位置 0 检索 K 值:\n");
    float *k_ptr = kv_cache_get_k(cache, 0, 0);
    if (k_ptr) {
      printf("  前 5 个值: ");
      for (int i = 0; i < 5 && i < n_embd; i++) {
        printf("%.2f ", k_ptr[i]);
      }
      printf("\n");
    }

    // 清除缓存
    printf("\n清除缓存...\n");
    kv_cache_clear(cache);
    printf("清除后, 利用率: %.1f%%\n", kv_cache_get_utilization(cache));

    kv_cache_free(cache);
  } else {
    printf("KV 缓存创建失败\n");
  }

  printf("\n=== 演示完成 ===\n");
  return 0;
}
