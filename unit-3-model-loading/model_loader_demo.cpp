/*
 * 单元 3: 模型加载演示
 */

#include "model_loader.cpp"
#include <cstdio>

int main() {
  printf("=== 模型加载演示 ===\n\n");

  // 创建模型加载器
  void *loader = model_loader_create();
  printf("已创建模型加载器\n");

  // 加载模型
  printf("正在加载模型...\n");
  void *model = model_load(loader, "demo.gguf");

  if (model) {
    printf("\n模型加载成功!\n");
    printf("%s\n", model_get_info(model));

    // 获取维度
    printf("维度:\n");
    printf("  词表大小: %d\n", model_get_vocab_size(model));
    printf("  嵌入维度: %d\n", model_get_embedding_dim(model));
    printf("  层数: %d\n", model_get_num_layers(model));
    printf("  注意力头数: %d\n", model_get_num_heads(model));

    model_free(model);
  } else {
    printf("模型加载失败\n");
  }

  printf("\n=== 演示完成 ===\n");
  return 0;
}
