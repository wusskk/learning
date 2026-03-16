/*
 * 单元 2: GGML 张量演示
 *
 * 本演示展示 GGML 中的基本张量操作:
 * - 创建张量
 * - 基本操作 (加法、乘法、矩阵乘法)
 * - 构建计算图
 * - 执行计算图
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// 学习: GGML 类型定义
// 类比: 这些是电子表格单元格的"数据类型"
// 是什么: 定义我们可以存储的数字类型 (float32、int8 等)
// 为什么: 不同的精度在准确性与内存/速度之间权衡
enum ggml_type {
  GGML_TYPE_F32 = 0,  // 32 位浮点数 (最精确, 内存最大)
  GGML_TYPE_F16 = 1,  // 16 位浮点数 (一半内存, GPU 友好)
  GGML_TYPE_Q4_0 = 2, // 4 位量化 (1/8 内存, 用于推理)
  GGML_TYPE_Q8_0 = 8, // 8 位量化 (1/4 内存, 良好平衡)
  GGML_TYPE_COUNT,
};

// 学习: 张量结构
// 类比: 一个带有内容元数据的文件柜
// 是什么: 存储张量的形状、类型、数据以及如何导航它
// 为什么: 多维数组需要元数据才能正确访问元素
typedef struct ggml_tensor {
  enum ggml_type type; // 数据类型 (F32、F16 等)
  int64_t ne[4];       // 每个维度的元素数量 (形状)
  size_t nb[4];        // 每个维度的步长 (字节)
  void *data;          // 指向实际数据的指针
  const char *name;    // 可选的调试名称
} ggml_tensor;

// 学习: 上下文结构
// 类比: 我们构建计算的工作空间
// 是什么: 管理张量和操作的内存
// 为什么: 集中式内存管理允许优化
typedef struct ggml_context {
  void *mem_buffer; // 所有分配的内存缓冲区
  size_t mem_size;  // 缓冲区总大小
  size_t mem_used;  // 当前使用量
} ggml_context;

// 学习: 计算图节点
// 类比: 食谱中的一个步骤
// 是什么: 表示一个操作 (加法、乘法等)
// 为什么: 构建图允许在执行前进行优化
typedef enum ggml_op {
  GGML_OP_NONE = 0,
  GGML_OP_DUP,
  GGML_OP_ADD,
  GGML_OP_MUL,
  GGML_OP_MATMUL,
  GGML_OP_COUNT,
} ggml_op;

typedef struct ggml_node {
  ggml_op op;               // 操作类型
  struct ggml_node *src[2]; // 输入节点 (最多 2 个)
  ggml_tensor *tensor;      // 输出张量
} ggml_node;

// 学习: 计算图
// 类比: 包含所有步骤的完整食谱
// 是什么: 按执行顺序排列的操作集合
// 为什么: 将定义与执行分离以便优化
typedef struct ggml_cgraph {
  ggml_node *nodes; // 节点数组
  int n_nodes;      // 节点数量
  int n_nodes_max;  // 容量
} ggml_cgraph;

// 辅助函数: 获取类型的元素大小
static size_t ggml_type_size(enum ggml_type type) {
  switch (type) {
  case GGML_TYPE_F32:
    return sizeof(float);
  case GGML_TYPE_F16:
    return sizeof(uint16_t);
  case GGML_TYPE_Q4_0:
    return sizeof(uint8_t) / 2; // 4 位
  case GGML_TYPE_Q8_0:
    return sizeof(uint8_t);
  default:
    return sizeof(float);
  }
}

// 辅助函数: 获取类型名称
static const char *ggml_type_name(enum ggml_type type) {
  switch (type) {
  case GGML_TYPE_F32:
    return "F32";
  case GGML_TYPE_F16:
    return "F16";
  case GGML_TYPE_Q4_0:
    return "Q4_0";
  case GGML_TYPE_Q8_0:
    return "Q8_0";
  default:
    return "UNKNOWN";
  }
}

// 学习: 上下文初始化
// 类比: 设置一个具有固定桌面空间的工作空间
// 是什么: 创建具有预分配内存的上下文
// 为什么: 预分配避免了运行时分配开销
ggml_context *ggml_init(size_t mem_size) {
  ggml_context *ctx = (ggml_context *)malloc(sizeof(ggml_context));
  ctx->mem_buffer = malloc(mem_size);
  ctx->mem_size = mem_size;
  ctx->mem_used = 0;
  return ctx;
}

void ggml_free(ggml_context *ctx) {
  if (ctx) {
    free(ctx->mem_buffer);
    free(ctx);
  }
}

// 学习: 张量创建
// 类比: 创建具有特定维度的新电子表格
// 是什么: 分配具有给定形状和类型的张量
// 为什么: 所有计算都在张量上操作
ggml_tensor *ggml_new_tensor_2d(ggml_context *ctx, enum ggml_type type,
                                int64_t ne0, int64_t ne1) {
  // 计算所需大小
  size_t type_size = ggml_type_size(type);
  size_t data_size = ne0 * ne1 * type_size;
  size_t total_size = sizeof(ggml_tensor) + data_size;

  if (ctx->mem_used + total_size > ctx->mem_size) {
    fprintf(stderr, "错误: 内存不足\n");
    return NULL;
  }

  // 分配张量结构
  ggml_tensor *tensor =
      (ggml_tensor *)((char *)ctx->mem_buffer + ctx->mem_used);
  ctx->mem_used += sizeof(ggml_tensor);

  // 设置张量元数据
  tensor->type = type;
  tensor->ne[0] = ne0;
  tensor->ne[1] = ne1;
  tensor->ne[2] = 1;
  tensor->ne[3] = 1;
  tensor->nb[0] = type_size;
  tensor->nb[1] = ne0 * type_size;
  tensor->nb[2] = ne0 * ne1 * type_size;
  tensor->nb[3] = ne0 * ne1 * type_size;
  tensor->name = NULL;

  // 分配数据
  tensor->data = (char *)ctx->mem_buffer + ctx->mem_used;
  ctx->mem_used += data_size;

  // 初始化为零
  memset(tensor->data, 0, data_size);

  return tensor;
}

// 学习: 设置张量值
// 类比: 填写电子表格单元格
// 是什么: 设置张量中的单个元素
// 为什么: 计算前需要初始化数据
void ggml_set_f32(ggml_tensor *tensor, int64_t i0, int64_t i1, float value) {
  if (tensor->type != GGML_TYPE_F32) {
    fprintf(stderr, "错误: 只能直接设置 F32 张量\n");
    return;
  }

  int64_t idx = i1 * tensor->ne[0] + i0;
  float *data = (float *)tensor->data;
  data[idx] = value;
}

// 学习: 获取张量值
// 类比: 从电子表格读取值
// 是什么: 从张量检索单个元素
// 为什么: 计算后需要读取结果
float ggml_get_f32_1d(const ggml_tensor *tensor, int64_t i) {
  if (tensor->type != GGML_TYPE_F32) {
    fprintf(stderr, "错误: 只能直接获取 F32 张量\n");
    return 0.0f;
  }

  float *data = (float *)tensor->data;
  return data[i];
}

// 学习: 元素数量
// 类比: 计算电子表格中的总单元格数
// 是什么: 返回张量中的总元素数
// 为什么: 用于迭代和内存计算
int64_t ggml_nelements(const ggml_tensor *tensor) {
  return tensor->ne[0] * tensor->ne[1] * tensor->ne[2] * tensor->ne[3];
}

// 学习: 逐元素加法
// 类比: 两个电子表格逐单元格相加
// 是什么: 计算 c = a + b 逐元素
// 为什么: 神经网络的基本构建块
ggml_tensor *ggml_add_impl(ggml_context *ctx, ggml_tensor *a, ggml_tensor *b) {
  // 检查形状匹配
  if (a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1]) {
    fprintf(stderr, "错误: 加法中形状不匹配\n");
    return NULL;
  }

  // 创建结果张量
  ggml_tensor *result = ggml_new_tensor_2d(ctx, a->type, a->ne[0], a->ne[1]);

  // 为此演示立即执行
  // (在真正的 GGML 中, 这只是构建图)
  int64_t n = ggml_nelements(a);
  float *a_data = (float *)a->data;
  float *b_data = (float *)b->data;
  float *r_data = (float *)result->data;

  for (int64_t i = 0; i < n; i++) {
    r_data[i] = a_data[i] + b_data[i];
  }

  return result;
}

// 学习: 逐元素乘法
// 类比: 两个电子表格逐单元格相乘
// 是什么: 计算 c = a * b 逐元素
// 为什么: 用于激活、掩码和缩放
ggml_tensor *ggml_mul_impl(ggml_context *ctx, ggml_tensor *a, ggml_tensor *b) {
  if (a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1]) {
    fprintf(stderr, "错误: 乘法中形状不匹配\n");
    return NULL;
  }

  ggml_tensor *result = ggml_new_tensor_2d(ctx, a->type, a->ne[0], a->ne[1]);

  int64_t n = ggml_nelements(a);
  float *a_data = (float *)a->data;
  float *b_data = (float *)b->data;
  float *r_data = (float *)result->data;

  for (int64_t i = 0; i < n; i++) {
    r_data[i] = a_data[i] * b_data[i];
  }

  return result;
}

// 学习: 矩阵乘法
// 类比: 通过矩阵代数组合两个电子表格
// 是什么: 计算 c = a @ b^T (矩阵乘法)
// 为什么: 神经网络中的核心操作 (层就是矩阵乘法)
ggml_tensor *ggml_matmul_impl(ggml_context *ctx, ggml_tensor *a,
                              ggml_tensor *b) {
  // 对于矩阵乘法: [M, K] @ [K, N] = [M, N]
  // 这里我们计算: [M, K] @ [N, K]^T = [M, N]
  if (a->ne[0] != b->ne[0]) {
    fprintf(stderr, "错误: 矩阵乘法中内部维度必须匹配\n");
    return NULL;
  }

  int64_t M = a->ne[1]; // a 的行数
  int64_t K = a->ne[0]; // a 的列数 / b 的行数
  int64_t N = b->ne[1]; // b 的列数

  ggml_tensor *result = ggml_new_tensor_2d(ctx, a->type, N, M);

  float *a_data = (float *)a->data;
  float *b_data = (float *)b->data;
  float *r_data = (float *)result->data;

  // 执行矩阵乘法: result[i,j] = sum_k(a[i,k] * b[j,k])
  for (int64_t i = 0; i < M; i++) {
    for (int64_t j = 0; j < N; j++) {
      float sum = 0.0f;
      for (int64_t k = 0; k < K; k++) {
        sum += a_data[i * K + k] * b_data[j * K + k];
      }
      r_data[i * N + j] = sum;
    }
  }

  return result;
}

// 辅助函数: 打印张量
void print_tensor(const char *name, const ggml_tensor *t) {
  printf("%s (形状=[%lld, %lld], 类型=%s):\n", name, t->ne[0], t->ne[1],
         ggml_type_name(t->type));

  for (int64_t i1 = 0; i1 < t->ne[1] && i1 < 4; i1++) {
    printf("  [");
    for (int64_t i0 = 0; i0 < t->ne[0] && i0 < 4; i0++) {
      float val = ggml_get_f32_1d(t, i1 * t->ne[0] + i0);
      printf("%6.2f", val);
      if (i0 < t->ne[0] - 1 && i0 < 3)
        printf(", ");
    }
    if (t->ne[0] > 4)
      printf(", ...");
    printf("]\n");
  }
  if (t->ne[1] > 4)
    printf("  ...\n");
  printf("\n");
}

// 主演示
int main(void) {
  printf("=== GGML 张量演示 ===\n\n");

  // 学习: 初始化上下文
  // 类比: 设置一个具有 1MB 内存的工作空间
  // 是什么: 创建用于所有张量操作的上下文
  // 为什么: 所有张量必须在上下文内创建
  size_t mem_size = 1024 * 1024; // 1MB
  ggml_context *ctx = ggml_init(mem_size);

  printf("1. 创建张量:\n");
  printf("   上下文已初始化, 大小 %zu 字节\n\n", mem_size);

  // 学习: 创建张量
  // 类比: 创建两个 3x2 的电子表格
  // 是什么: 为 2D 张量分配内存
  // 为什么: 这些将保存我们的输入数据
  int64_t ne0 = 3; // 列数
  int64_t ne1 = 2; // 行数

  ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
  ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);

  printf("   已创建张量 a: 形状=[%lld, %lld], 类型=%s\n", a->ne[0], a->ne[1],
         ggml_type_name(a->type));
  printf("   已创建张量 b: 形状=[%lld, %lld], 类型=%s\n\n", b->ne[0], b->ne[1],
         ggml_type_name(b->type));

  // 学习: 初始化张量值
  // 类比: 用数字填写电子表格
  // 是什么: 将每个元素设置为特定值
  // 为什么: 张量需要数据才能进行计算
  printf("2. 设置值:\n");

  // 用顺序值填充 a
  for (int64_t i = 0; i < ggml_nelements(a); i++) {
    ((float *)a->data)[i] = (float)(i + 1);
  }

  // 用分数值填充 b
  for (int64_t i = 0; i < ggml_nelements(b); i++) {
    ((float *)b->data)[i] = (float)(i + 1) * 0.1f;
  }

  print_tensor("   a", a);
  print_tensor("   b", b);

  // 学习: 逐元素加法
  // 类比: 两个电子表格逐单元格相加
  // 是什么: 结果中的每个元素 = a[i] + b[i]
  // 为什么: 偏置加法、残差连接的基本操作
  printf("3. 逐元素加法 (a + b):\n");
  ggml_tensor *add_result = ggml_add_impl(ctx, a, b);
  print_tensor("   a + b", add_result);

  // 学习: 逐元素乘法
  // 类比: 两个电子表格逐单元格相乘
  // 是什么: 结果中的每个元素 = a[i] * b[i]
  // 为什么: 用于激活、门控和缩放
  printf("4. 逐元素乘法 (a * b):\n");
  ggml_tensor *mul_result = ggml_mul_impl(ctx, a, b);
  print_tensor("   a * b", mul_result);

  // 学习: 矩阵乘法
  // 类比: 线性代数矩阵乘积
  // 是什么: result[i,j] = sum_k(a[i,k] * b[j,k])
  // 为什么: 神经网络层中的核心操作
  printf("5. 矩阵乘法 (a @ a^T):\n");
  ggml_tensor *matmul_result = ggml_matmul_impl(ctx, a, a);
  print_tensor("   a @ a^T", matmul_result);

  // 学习: 内存使用
  // 类比: 检查我们使用了多少桌面空间
  // 是什么: 显示张量消耗的内存
  // 为什么: 管理大型模型时很重要
  printf("6. 内存使用:\n");
  printf("   已使用: %zu 字节 / %zu 字节 (%.1f%%)\n\n", ctx->mem_used,
         ctx->mem_size, 100.0 * ctx->mem_used / ctx->mem_size);

  // 学习: 张量元数据
  // 类比: 理解电子表格结构
  // 是什么: 显示形状、步长和类型
  // 为什么: 调试形状不匹配时必不可少
  printf("7. 张量元数据 (a):\n");
  printf("   类型: %s\n", ggml_type_name(a->type));
  printf("   形状: [%lld, %lld, %lld, %lld]\n", a->ne[0], a->ne[1], a->ne[2],
         a->ne[3]);
  printf("   步长: [%zu, %zu, %zu, %zu] 字节\n", a->nb[0], a->nb[1], a->nb[2],
         a->nb[3]);
  printf("   元素数: %lld\n", ggml_nelements(a));
  printf("   数据大小: %zu 字节\n\n",
         ggml_nelements(a) * ggml_type_size(a->type));

  // 清理
  ggml_free(ctx);

  printf("=== 演示完成 ===\n");
  printf("\n关键要点:\n");
  printf("- 张量是带元数据的多维数组\n");
  printf("- GGML 支持多种数据类型 (F32、F16、量化)\n");
  printf("- 基本操作: 加法、乘法、矩阵乘法\n");
  printf("- 上下文管理所有张量的内存\n");
  printf("- 步长定义如何导航多维数据\n");

  return 0;
}
