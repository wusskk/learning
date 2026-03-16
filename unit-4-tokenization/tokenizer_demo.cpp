/*
 * 单元 4: 分词演示
 */

#include "tokenizer.cpp"
#include <cstdio>
#include <cstring>

int main() {
  printf("=== 分词演示 ===\n\n");

  // 创建分词器
  void *tokenizer = tokenizer_create();
  printf("已创建分词器\n");

  // 构建词表
  printf("正在构建词表...\n");
  tokenizer_build_vocab(tokenizer);
  printf("词表大小: %d\n\n", tokenizer_vocab_size(tokenizer));

  // 测试分词
  const char *text = "Hello my name is";
  printf("输入文本: \"%s\"\n", text);

  int tokens[256];
  int n_tokens = tokenizer_tokenize(tokenizer, text, tokens, 256);

  printf("分词为 %d 个词元:\n", n_tokens);
  for (int i = 0; i < n_tokens; i++) {
    const char *piece = tokenizer_token_to_piece(tokenizer, tokens[i]);
    printf("  [%d] %d -> \"%s\"\n", i, tokens[i], piece);
  }

  // 测试反分词
  const char *reconstructed = tokenizer_detokenize(tokenizer, tokens, n_tokens);
  printf("\n重构: \"%s\"\n", reconstructed);

  tokenizer_free(tokenizer);

  printf("\n=== 演示完成 ===\n");
  return 0;
}
