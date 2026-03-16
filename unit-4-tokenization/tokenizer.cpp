/*
 * 单元 4: 分词 - 为单元 1 导出
 *
 * 演示文本到词元的转换。
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// 学习: 词元类型
// 是什么: 不同类别的词元
// 为什么: 特殊词元需要特殊处理
enum class TokenType {
  NORMAL,       // 常规词/子词词元
  UNKNOWN,      // 未知字符
  CONTROL,      // 控制词元 (BOS、EOS 等)
  USER_DEFINED, // 自定义词元
  UNUSED,       // 保留但未使用
  BYTE,         // 字节回退
};

// 学习: 词元 ID
// 是什么: 词元的整数表示
// 为什么: 模型操作的是数字, 不是字符串
typedef int32_t TokenId;

// 学习: 词表条目
// 是什么: 将词元文本映射到 ID 和元数据
// 为什么: 分词的查找表
struct VocabEntry {
  std::string text;
  TokenId id;
  TokenType type;
  float score; // 对于 BPE: 合并优先级
};

// 学习: 分词器类
// 类比: 文本和数字之间的翻译器
// 是什么: 将文本转换为词元 ID 并返回
// 为什么: 在人类语言和模型输入之间架桥
class Tokenizer {
public:
  // 学习: 词表存储
  // 是什么: 将词元文本映射到 ID
  // 为什么: 分词期间快速查找
  std::unordered_map<std::string, TokenId> token_to_id;
  std::unordered_map<TokenId, VocabEntry> id_to_token;

  // 特殊词元
  TokenId bos_token = 1; // 序列开始
  TokenId eos_token = 2; // 序列结束
  TokenId pad_token = 0; // 填充
  TokenId unk_token = 3; // 未知

  // 学习: 构建词表
  // 是什么: 从预定义词元创建词表
  // 为什么: 演示无需从文件加载
  void build_demo_vocab();

  // 学习: 分词
  // 是什么: 将文本转换为词元 ID
  // 为什么: 模型的输入
  std::vector<TokenId> tokenize(const std::string &text, bool add_bos = true,
                                bool add_eos = false);

  // 学习: 反分词
  // 是什么: 将词元 ID 转换回文本
  // 为什么: 解码模型输出
  std::string detokenize(const std::vector<TokenId> &tokens);

  // 学习: 词元到片段
  // 是什么: 将单个词元转换为字符串
  // 为什么: 增量解码
  std::string token_to_piece(TokenId token);

  // 学习: 检查特殊词元
  // 是什么: 测试词元是否为特殊词元
  // 为什么: 控制词元的特殊处理
  bool is_eog(TokenId token) const { return token == eos_token; }
  bool is_control(TokenId token) const;

  // 词表大小
  size_t vocab_size() const { return token_to_id.size(); }
};

// 学习: 构建演示词表
// 是什么: 创建小型词表用于演示
// 为什么: 无需大型模型文件
void Tokenizer::build_demo_vocab() {
  // 添加特殊词元
  token_to_id["<pad>"] = pad_token;
  token_to_id["<s>"] = bos_token;
  token_to_id["</s>"] = eos_token;
  token_to_id["<unk>"] = unk_token;

  id_to_token[pad_token] = {"<pad>", pad_token, TokenType::CONTROL, 0.0f};
  id_to_token[bos_token] = {"<s>", bos_token, TokenType::CONTROL, 0.0f};
  id_to_token[eos_token] = {"</s>", eos_token, TokenType::CONTROL, 0.0f};
  id_to_token[unk_token] = {"<unk>", unk_token, TokenType::CONTROL, 0.0f};

  // 添加一些常见单词和子词
  const char *common_tokens[] = {
      "the",     "a",     "is",    "are",  "was",   "were",    "hello", "world",
      "my",      "name",  "is",    "this", "that",  "these",   "those", "I",
      "you",     "he",    "she",   "it",   "we",    "they",    "good",  "bad",
      "big",     "small", "run",   "walk", "eat",   "sleep",   "cat",   "dog",
      "bird",    "fish",  "happy", "sad",  "angry", "excited", "in",    "on",
      "at",      "to",    "from",  "with", "and",   "or",      "but",   "so",
      "because", "what",  "where", "when", "why",   "how",     "one",   "two",
      "three",   "four",  "five",  "ing",  "ed",    "s",       "ly",    "er",
      "est",     "un",    "re",    "pre",  "dis",   " ",       ".",     ",",
      "!",       "?",     "'",     "\"",   "\n",    "\t",
  };

  TokenId next_id = 10;
  for (const auto &token : common_tokens) {
    if (token_to_id.find(token) == token_to_id.end()) {
      token_to_id[token] = next_id;
      id_to_token[next_id] = {token, next_id, TokenType::NORMAL, 0.0f};
      next_id++;
    }
  }

  // 添加字符级回退
  for (char c = 'a'; c <= 'z'; c++) {
    std::string s(1, c);
    if (token_to_id.find(s) == token_to_id.end()) {
      token_to_id[s] = next_id;
      id_to_token[next_id] = {s, next_id, TokenType::BYTE, 0.0f};
      next_id++;
    }
  }
  for (char c = 'A'; c <= 'Z'; c++) {
    std::string s(1, c);
    if (token_to_id.find(s) == token_to_id.end()) {
      token_to_id[s] = next_id;
      id_to_token[next_id] = {s, next_id, TokenType::BYTE, 0.0f};
      next_id++;
    }
  }
  for (char c = '0'; c <= '9'; c++) {
    std::string s(1, c);
    if (token_to_id.find(s) == token_to_id.end()) {
      token_to_id[s] = next_id;
      id_to_token[next_id] = {s, next_id, TokenType::BYTE, 0.0f};
      next_id++;
    }
  }
}

// 学习: 简单分词
// 是什么: 贪婪最长匹配分词
// 为什么: 演示简单但有效
std::vector<TokenId> Tokenizer::tokenize(const std::string &text, bool add_bos,
                                         bool add_eos) {
  std::vector<TokenId> tokens;

  // 添加 BOS 词元
  if (add_bos) {
    tokens.push_back(bos_token);
  }

  // 简单贪婪分词
  size_t pos = 0;
  while (pos < text.size()) {
    // 首先尝试最长匹配
    bool found = false;
    for (size_t len = std::min((size_t)20, text.size() - pos); len > 0; len--) {
      std::string substr = text.substr(pos, len);
      auto it = token_to_id.find(substr);
      if (it != token_to_id.end()) {
        tokens.push_back(it->second);
        pos += len;
        found = true;
        break;
      }
    }

    // 未找到匹配 - 使用字节回退
    if (!found) {
      std::string substr = text.substr(pos, 1);
      auto it = token_to_id.find(substr);
      if (it != token_to_id.end()) {
        tokens.push_back(it->second);
      } else {
        tokens.push_back(unk_token);
      }
      pos++;
    }
  }

  // 添加 EOS 词元
  if (add_eos) {
    tokens.push_back(eos_token);
  }

  return tokens;
}

// 学习: 反分词
// 是什么: 将词元转换回文本
// 为什么: 人类可读的输出
std::string Tokenizer::detokenize(const std::vector<TokenId> &tokens) {
  std::string text;
  for (TokenId id : tokens) {
    auto it = id_to_token.find(id);
    if (it != id_to_token.end()) {
      // 输出中跳过特殊词元
      if (it->second.type != TokenType::CONTROL) {
        text += it->second.text;
      }
    }
  }
  return text;
}

// 学习: 单个词元到字符串
// 是什么: 将一个词元转换为文本
// 为什么: 生成期间的增量解码
std::string Tokenizer::token_to_piece(TokenId token) {
  auto it = id_to_token.find(token);
  if (it != id_to_token.end()) {
    return it->second.text;
  }
  return "";
}

bool Tokenizer::is_control(TokenId token) const {
  auto it = id_to_token.find(token);
  if (it != id_to_token.end()) {
    return it->second.type == TokenType::CONTROL;
  }
  return false;
}

// 学习: 为单元 1 导出函数
extern "C" {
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
}

// 实现
void *tokenizer_create() { return new Tokenizer(); }

void tokenizer_build_vocab(void *tokenizer) {
  ((Tokenizer *)tokenizer)->build_demo_vocab();
}

int tokenizer_tokenize(void *tokenizer, const char *text, int *tokens,
                       int max_tokens) {
  Tokenizer *tok = (Tokenizer *)tokenizer;
  auto result = tok->tokenize(text, true, false);

  int n = std::min((int)result.size(), max_tokens);
  for (int i = 0; i < n; i++) {
    tokens[i] = result[i];
  }
  return n;
}

const char *tokenizer_detokenize(void *tokenizer, const int *tokens,
                                 int n_tokens) {
  Tokenizer *tok = (Tokenizer *)tokenizer;
  std::vector<TokenId> vec(tokens, tokens + n_tokens);

  static std::string result;
  result = tok->detokenize(vec);
  return result.c_str();
}

const char *tokenizer_token_to_piece(void *tokenizer, int token) {
  Tokenizer *tok = (Tokenizer *)tokenizer;

  static std::string result;
  result = tok->token_to_piece(token);
  return result.c_str();
}

int tokenizer_is_eog(void *tokenizer, int token) {
  return ((Tokenizer *)tokenizer)->is_eog(token) ? 1 : 0;
}

int tokenizer_vocab_size(void *tokenizer) {
  return (int)((Tokenizer *)tokenizer)->vocab_size();
}

void tokenizer_free(void *tokenizer) { delete (Tokenizer *)tokenizer; }
