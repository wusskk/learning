/*
 * 单元 5: 上下文创建演示
 */

#include "context.cpp"
#include <cstdio>

int main() {
  printf("=== 上下文创建演示 ===\n\n");

  // 创建模拟模型指针 (实际使用中是真实的)
  void *model = nullptr;

  // 创建上下文
  printf("正在创建上下文, n_ctx=512, n_batch=128...\n");
  void *context = context_create(model, 512, 128);

  if (context) {
    printf("上下文创建成功!\n");
    printf("初始 n_past: %d\n", context_get_n_past(context));

    // 模拟处理
    printf("\n模拟词元处理...\n");
    for (int i = 0; i < 5; i++) {
      uint32_t n_past = context_get_n_past(context);
      context_set_n_past(context, n_past + 1);
      printf("  已处理词元 %d, n_past = %d\n", i + 1,
             context_get_n_past(context));
    }

    // 重置上下文
    printf("\n重置上下文...\n");
    context_reset(context);
    printf("重置后, n_past = %d\n", context_get_n_past(context));

    context_free(context);
  } else {
    printf("上下文创建失败\n");
  }

  printf("\n=== 演示完成 ===\n");
  return 0;
}
