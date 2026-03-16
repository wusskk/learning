/*
 * GGML 包装器 - 为单元 1 导出
 *
 * 本文件提供清晰的 C++ 接口来访问 GGML 功能,
 * 可以被单元 1 (整体流程) 导入。
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// 学习: 跨平台兼容的导出宏
// 是什么: 处理共享库的符号可见性
// 为什么: 确保函数在被其他单元导入时可见
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// 学习: 简化的张量类型枚举
// 是什么: 定义支持的数据类型
// 为什么: 不同类型在精度与内存/速度之间权衡
enum class TensorType {
  F32,  // 32 位浮点数 - 完整精度
  F16,  // 16 位浮点数 - 一半内存, GPU 友好
  Q8_0, // 8 位量化 - 四分之一内存
  Q4_0, // 4 位量化 - 八分之一内存
};

// 学习: 张量类
// 类比: 一个管理自己内存的智能电子表格
// 是什么: 带 RAII 的张量数据 C++ 包装器
// 为什么: 提供内存安全和方便的接口
class EXPORT Tensor {
public:
  // 学习: 构造函数
  // 是什么: 创建具有给定形状和类型的张量
  // 为什么: RAII 模式确保正确初始化
  Tensor(const std::vector<int64_t> &shape, TensorType type);

  // 学习: 析构函数
  // 是什么: 释放张量内存
  // 为什么: 自动清理防止内存泄漏
  ~Tensor();

  // 学习: 拷贝和移动语义
  // 是什么: 控制张量如何被拷贝/移动
  // 为什么: 防止大型张量的意外深拷贝
  Tensor(const Tensor &) = delete; // 禁止拷贝 (昂贵)
  Tensor &operator=(const Tensor &) = delete;
  Tensor(Tensor &&) noexcept; // 允许移动 (廉价)
  Tensor &operator=(Tensor &&) noexcept;

  // 访问器
  const std::vector<int64_t> &shape() const { return shape_; }
  TensorType type() const { return type_; }
  size_t num_elements() const { return num_elements_; }
  void *data() { return data_; }
  const void *data() const { return data_; }

  // 学习: 类型化数据访问
  // 是什么: 返回具有正确类型的数据指针
  // 为什么: 张量操作的类型安全
  float *data_f32() {
    return type_ == TensorType::F32 ? (float *)data_ : nullptr;
  }

  // 学习: 元素访问
  // 是什么: 获取/设置单个元素
  // 为什么: 调试和初始化的方便访问
  float get(int64_t idx) const;
  void set(int64_t idx, float value);
  float get(int64_t i0, int64_t i1) const;
  void set(int64_t i0, int64_t i1, float value);

  // 学习: 形状工具
  // 是什么: 形状操作的辅助方法
  // 为什么: 神经网络中的常见操作
  int64_t dim(int d) const { return d < (int)shape_.size() ? shape_[d] : 1; }
  int ndim() const { return (int)shape_.size(); }

private:
  std::vector<int64_t> shape_;
  TensorType type_;
  size_t num_elements_;
  void *data_;
  size_t data_size_;
};

// 学习: 张量实现
// 是什么: 创建张量并分配内存
// 为什么: 封装内存管理
Tensor::Tensor(const std::vector<int64_t> &shape, TensorType type)
    : shape_(shape), type_(type), data_(nullptr) {

  // 计算总元素数
  num_elements_ = 1;
  for (auto s : shape_) {
    num_elements_ *= s;
  }

  // 根据类型计算数据大小
  size_t type_size = 0;
  switch (type_) {
  case TensorType::F32:
    type_size = 4;
    break;
  case TensorType::F16:
    type_size = 2;
    break;
  case TensorType::Q8_0:
    type_size = 1;
    break;
  case TensorType::Q4_0:
    type_size = 1;
    break; // 实际上是 0.5, 但我们使用 1
  }

  data_size_ = num_elements_ * type_size;
  data_ = malloc(data_size_); // 内存分配
  std::memset(data_, 0, data_size_);
}

Tensor::~Tensor() {
  if (data_) {
    std::free(data_);
    data_ = nullptr;
  }
}

Tensor::Tensor(Tensor &&other) noexcept
    : shape_(std::move(other.shape_)), type_(other.type_),
      num_elements_(other.num_elements_), data_(other.data_),
      data_size_(other.data_size_) {
  other.data_ = nullptr;
  other.num_elements_ = 0;
}

Tensor &Tensor::operator=(Tensor &&other) noexcept {
  if (this != &other) {
    if (data_)
      std::free(data_);
    shape_ = std::move(other.shape_);
    type_ = other.type_;
    num_elements_ = other.num_elements_;
    data_ = other.data_;
    data_size_ = other.data_size_;
    other.data_ = nullptr;
    other.num_elements_ = 0;
  }
  return *this;
}

float Tensor::get(int64_t idx) const {
  if (!data_ || idx >= (int64_t)num_elements_)
    return 0.0f;
  if (type_ == TensorType::F32) {
    return ((float *)data_)[idx];
  }
  // 简化: 仅支持 F32 直接访问
  return 0.0f;
}

void Tensor::set(int64_t idx, float value) {
  if (!data_ || idx >= (int64_t)num_elements_)
    return;
  if (type_ == TensorType::F32) {
    ((float *)data_)[idx] = value;
  }
}

float Tensor::get(int64_t i0, int64_t i1) const {
  if (shape_.size() < 2)
    return get(i0);
  return get(i1 * shape_[0] + i0);
}

void Tensor::set(int64_t i0, int64_t i1, float value) {
  if (shape_.size() < 2) {
    set(i0, value);
    return;
  }
  set(i1 * shape_[0] + i0, value);
}

// 学习: 张量操作
// 类比: 电子表格上的数学操作
// 是什么: 在张量上操作的函数
// 为什么: 神经网络的构建块

// 学习: 逐元素加法
// 是什么: result[i] = a[i] + b[i]
// 为什么: 偏置加法、残差连接
EXPORT std::unique_ptr<Tensor> tensor_add(const Tensor &a, const Tensor &b);

// 学习: 逐元素乘法
// 是什么: result[i] = a[i] * b[i]
// 为什么: 激活、门控
EXPORT std::unique_ptr<Tensor> tensor_mul(const Tensor &a, const Tensor &b);

// 学习: 矩阵乘法
// 是什么: result = a @ b^T
// 为什么: 神经网络层
EXPORT std::unique_ptr<Tensor> tensor_matmul(const Tensor &a, const Tensor &b);

// 学习: Softmax
// 是什么: softmax(x)_i = exp(x_i) / sum_j(exp(x_j))
// 为什么: 将 logits 转换为概率
EXPORT std::unique_ptr<Tensor> tensor_softmax(const Tensor &x);

// 学习: 转置
// 是什么: 交换张量的维度
// 为什么: 操作的形状操作
EXPORT std::unique_ptr<Tensor> tensor_transpose(const Tensor &a, int dim0,
                                                int dim1);

// 学习: 重塑
// 是什么: 不改变数据的情况下改变张量形状
// 为什么: 用不同维度查看相同数据
EXPORT std::unique_ptr<Tensor>
tensor_reshape(const Tensor &a, const std::vector<int64_t> &new_shape);

// 操作实现
std::unique_ptr<Tensor> tensor_add(const Tensor &a, const Tensor &b) {
  if (a.shape() != b.shape()) {
    return nullptr; // 形状不匹配
  }

  auto result = std::make_unique<Tensor>(a.shape(), TensorType::F32);

  for (size_t i = 0; i < a.num_elements(); i++) {
    result->set(i, a.get(i) + b.get(i));
  }

  return result;
}

std::unique_ptr<Tensor> tensor_mul(const Tensor &a, const Tensor &b) {
  if (a.shape() != b.shape()) {
    return nullptr;
  }

  auto result = std::make_unique<Tensor>(a.shape(), TensorType::F32);

  for (size_t i = 0; i < a.num_elements(); i++) {
    result->set(i, a.get(i) * b.get(i));
  }

  return result;
}

std::unique_ptr<Tensor> tensor_matmul(const Tensor &a, const Tensor &b) {
  // a: [M, K], b: [N, K], result: [M, N]
  if (a.ndim() != 2 || b.ndim() != 2 || a.dim(0) != b.dim(0)) {
    return nullptr;
  }

  int64_t M = a.dim(1);
  int64_t K = a.dim(0);
  int64_t N = b.dim(1);

  auto result =
      std::make_unique<Tensor>(std::vector<int64_t>{N, M}, TensorType::F32);

  for (int64_t i = 0; i < M; i++) {
    for (int64_t j = 0; j < N; j++) {
      float sum = 0.0f;
      for (int64_t k = 0; k < K; k++) {
        sum += a.get(k, i) * b.get(k, j);
      }
      result->set(j, i, sum);
    }
  }

  return result;
}

std::unique_ptr<Tensor> tensor_softmax(const Tensor &x) {
  auto result = std::make_unique<Tensor>(x.shape(), TensorType::F32);

  // 为数值稳定性找到最大值
  float max_val = x.get(0);
  for (size_t i = 1; i < x.num_elements(); i++) {
    max_val = std::max(max_val, x.get(i));
  }

  // 计算 exp 和 sum
  float sum = 0.0f;
  for (size_t i = 0; i < x.num_elements(); i++) {
    float exp_val = std::exp(x.get(i) - max_val);
    result->set(i, exp_val);
    sum += exp_val;
  }

  // 归一化
  for (size_t i = 0; i < x.num_elements(); i++) {
    result->set(i, result->get(i) / sum);
  }

  return result;
}

std::unique_ptr<Tensor> tensor_transpose(const Tensor &a, int dim0, int dim1) {
  // 简化: 仅支持 2D 转置
  if (a.ndim() != 2)
    return nullptr;

  auto new_shape = a.shape();
  std::swap(new_shape[dim0], new_shape[dim1]);

  auto result = std::make_unique<Tensor>(new_shape, TensorType::F32);

  for (int64_t i = 0; i < a.dim(1); i++) {
    for (int64_t j = 0; j < a.dim(0); j++) {
      result->set(i, j, a.get(j, i));
    }
  }

  return result;
}

std::unique_ptr<Tensor> tensor_reshape(const Tensor &a,
                                       const std::vector<int64_t> &new_shape) {
  // 计算总元素数
  size_t new_elements = 1;
  for (auto s : new_shape)
    new_elements *= s;

  if (new_elements != a.num_elements()) {
    return nullptr; // 无法重塑 - 元素数量不匹配
  }

  auto result = std::make_unique<Tensor>(new_shape, TensorType::F32);

  // 拷贝数据
  for (size_t i = 0; i < a.num_elements(); i++) {
    result->set(i, a.get(i));
  }

  return result;
}

// 学习: 工具函数
// 是什么: 张量创建的辅助函数
// 为什么: 构建模型的便利性

// 创建填充零的张量
EXPORT std::unique_ptr<Tensor> tensor_zeros(const std::vector<int64_t> &shape) {
  return std::make_unique<Tensor>(shape, TensorType::F32);
}

// 创建填充一的张量
EXPORT std::unique_ptr<Tensor> tensor_ones(const std::vector<int64_t> &shape) {
  auto t = std::make_unique<Tensor>(shape, TensorType::F32);
  for (size_t i = 0; i < t->num_elements(); i++) {
    t->set(i, 1.0f);
  }
  return t;
}

// 创建具有随机值的张量
EXPORT std::unique_ptr<Tensor> tensor_randn(const std::vector<int64_t> &shape,
                                            unsigned seed = 42);

// 实现
#include <random>

std::unique_ptr<Tensor> tensor_randn(const std::vector<int64_t> &shape,
                                     unsigned seed) {
  auto t = std::make_unique<Tensor>(shape, TensorType::F32);

  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);

  for (size_t i = 0; i < t->num_elements(); i++) {
    t->set(i, dist(gen));
  }

  return t;
}

// 学习: 打印张量
// 是什么: 格式化张量以显示
// 为什么: 调试和可视化
EXPORT void tensor_print(const Tensor &t, const std::string &name = "");

void tensor_print(const Tensor &t, const std::string &name) {
  if (!name.empty()) {
    printf("%s ", name.c_str());
  }
  printf("形状=[");
  for (size_t i = 0; i < t.shape().size(); i++) {
    printf("%lld", t.shape()[i]);
    if (i < t.shape().size() - 1)
      printf(", ");
  }
  printf("], 元素数=%zu\n", t.num_elements());

  // 打印前几个元素
  printf("  数据=[");
  size_t max_print = std::min(t.num_elements(), (size_t)10);
  for (size_t i = 0; i < max_print; i++) {
    printf("%.3f", t.get(i));
    if (i < max_print - 1)
      printf(", ");
  }
  if (t.num_elements() > 10)
    printf(", ...");
  printf("]\n");
}
