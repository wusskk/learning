/*
 * 单元 7: 采样演示
 */

#include "sampler.cpp"
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  printf("=== 采样演示 ===\n\n");

  // 创建模拟 logits
  const int n_vocab = 10;
  std::vector<float> logits(n_vocab);

  printf("创建模拟 logits:\n");
  for (int i = 0; i < n_vocab; i++) {
    logits[i] = (float)(n_vocab - i) * 0.5f; // 递减值
    printf("  logits[%d] = %.2f\n", i, logits[i]);
  }

  // 测试贪婪采样
  printf("\n--- 贪婪采样 ---\n");
  void *greedy = sampler_create_greedy();
  int token_greedy = sampler_sample(greedy, logits.data(), n_vocab);
  printf("贪婪选择词元: %d\n", token_greedy);
  sampler_free(greedy);

  // 测试温度采样
  printf("\n--- 温度采样 (temp=1.0) ---\n");
  void *temp_sampler = sampler_create_temperature(1.0f);
  printf("采样 5 个词元:\n");
  for (int i = 0; i < 5; i++) {
    int token = sampler_sample(temp_sampler, logits.data(), n_vocab);
    printf("  采样 %d: 词元 %d\n", i + 1, token);
  }
  sampler_free(temp_sampler);

  // 测试 top-k 采样
  printf("\n--- Top-k 采样 (k=3) ---\n");
  void *topk_sampler = sampler_create_top_k(3, 1.0f);
  printf("采样 5 个词元:\n");
  for (int i = 0; i < 5; i++) {
    int token = sampler_sample(topk_sampler, logits.data(), n_vocab);
    printf("  采样 %d: 词元 %d\n", i + 1, token);
  }
  sampler_free(topk_sampler);

  // 测试 top-p 采样
  printf("\n--- Top-p 采样 (p=0.9) ---\n");
  void *topp_sampler = sampler_create_top_p(0.9f, 1.0f);
  printf("采样 5 个词元:\n");
  for (int i = 0; i < 5; i++) {
    int token = sampler_sample(topp_sampler, logits.data(), n_vocab);
    printf("  采样 %d: 词元 %d\n", i + 1, token);
  }
  sampler_free(topp_sampler);

  printf("\n=== 演示完成 ===\n");
  return 0;
}
