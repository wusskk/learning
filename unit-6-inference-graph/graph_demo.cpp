/*
 * 单元 6: 推理图演示
 */

#include "graph.cpp"
#include <cstdio>
#include <vector>

int main() {
  printf("=== 推理图演示 ===\n\n");

  // 创建包含一些词元的批次
  int tokens[] = {1, 2, 3, 4, 5};
  printf("正在创建包含 %zu 个词元的批次\n", sizeof(tokens) / sizeof(tokens[0]));
  void *batch = batch_create(tokens, sizeof(tokens) / sizeof(tokens[0]));

  if (batch) {
    printf("批次创建成功\n");

    // 模拟上下文和模型
    void *context = nullptr;
    void *model = nullptr;

    // 分配 logits 缓冲区 (模拟)
    std::vector<float> logits(1000);

    printf("\n正在运行推理...\n");
    int result = graph_decode(context, model, batch, logits.data());

    if (result == 0) {
      printf("推理成功完成\n");
      printf("已为 %zu 个词元计算 logits\n",
             sizeof(tokens) / sizeof(tokens[0]));
    } else {
      printf("推理失败\n");
    }

    batch_free(batch);
  } else {
    printf("批次创建失败\n");
  }

  printf("\n=== 演示完成 ===\n");
  return 0;
}
