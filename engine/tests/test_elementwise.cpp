// GoogleTest cases for the executor-level element-wise and layout ops
// (Sub / Mul / Div broadcasting, Clip, Transpose) plus executor
// regressions that only show up through run_inference / check_model.
// Numerical parity with ONNX Runtime is covered by
// engine/tests/python/test_parity.py; these pin the exact semantics.

#include "crucible/executor.hpp"
#include "crucible/onnx_parser.hpp"
#include "crucible/tensor.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using crucible::Attribute;
using crucible::GraphNode;
using crucible::Model;
using crucible::RunOptions;
using crucible::Tensor;
using crucible::check_model;
using crucible::run_inference;

namespace {

using Inputs = std::unordered_map<std::string, Tensor>;

// One-node model: every name in `runtime_inputs` is a graph input, the
// node's output is "Y".
Model single_node(const std::string& op, std::vector<std::string> node_inputs,
                  std::vector<std::string> runtime_inputs, int64_t opset = 0) {
    Model m;
    m.input_names = std::move(runtime_inputs);
    m.output_names = {"Y"};
    m.graph.opset = opset;
    GraphNode n;
    n.op_type = op;
    n.name = op + "_node";
    n.inputs = std::move(node_inputs);
    n.outputs = {"Y"};
    m.graph.node = {n};
    return m;
}

Attribute float_attr(float v) {
    Attribute a;
    a.type = Attribute::Type::Float;
    a.f = v;
    return a;
}

Attribute ints_attr(std::vector<int64_t> v) {
    Attribute a;
    a.type = Attribute::Type::IntArray;
    a.ints = std::move(v);
    return a;
}

void expect_data(const Tensor& t, const std::vector<float>& expected) {
    ASSERT_EQ(t.size(), static_cast<int64_t>(expected.size()));
    for (int64_t i = 0; i < t.size(); ++i) {
        EXPECT_FLOAT_EQ(t.data()[i], expected[static_cast<std::size_t>(i)]) << "i=" << i;
    }
}

}  // namespace

// -----------------------------------------------------------------------
// Sub / Mul / Div: multidirectional broadcasting shared with Add
// -----------------------------------------------------------------------

TEST(BinaryOps, SubMulDivBroadcastBothOperands) {
    // [2,1] op [1,3] -> [2,3]
    const Tensor A({2, 1}, {10, 20});
    const Tensor B({1, 3}, {1, 2, 4});
    const Inputs in{{"A", A}, {"B", B}};

    Tensor sub = run_inference(single_node("Sub", {"A", "B"}, {"A", "B"}), in);
    EXPECT_EQ(sub.shape(), (std::vector<int64_t>{2, 3}));
    expect_data(sub, {9, 8, 6, 19, 18, 16});

    Tensor mul = run_inference(single_node("Mul", {"A", "B"}, {"A", "B"}), in);
    expect_data(mul, {10, 20, 40, 20, 40, 80});

    Tensor div = run_inference(single_node("Div", {"A", "B"}, {"A", "B"}), in);
    expect_data(div, {10, 5, 2.5f, 20, 10, 5});
}

TEST(BinaryOps, OperandOrderMattersForSubAndDiv) {
    // Scalar on the LEFT: 1 - x and 1 / x, not x - 1.
    Model m = single_node("Sub", {"one", "X"}, {"X"});
    m.weights["one"] = Tensor({}, std::vector<float>{1.0f});
    const Inputs in{{"X", Tensor({3}, {1, 2, 4})}};
    expect_data(run_inference(m, in), {0, -1, -3});

    m.graph.node[0].op_type = "Div";
    expect_data(run_inference(m, in), {1, 0.5f, 0.25f});
}

TEST(BinaryOps, DivisionByZeroFollowsIeee) {
    Model m = single_node("Div", {"A", "B"}, {"A", "B"});
    Tensor Y = run_inference(m, {{"A", Tensor({3}, {1, -1, 0})},
                                 {"B", Tensor({3}, {0, 0, 0})}});
    EXPECT_TRUE(std::isinf(Y.data()[0]) && Y.data()[0] > 0);
    EXPECT_TRUE(std::isinf(Y.data()[1]) && Y.data()[1] < 0);
    EXPECT_TRUE(std::isnan(Y.data()[2]));
}

TEST(BinaryOps, ZeroSizedDimensionBroadcasts) {
    // numpy: (0,3) * (1,3) -> (0,3); a 0 dim only pairs with 0 or 1.
    Model m = single_node("Mul", {"A", "B"}, {"A", "B"});
    Tensor Y = run_inference(m, {{"A", Tensor({0, 3})}, {"B", Tensor({1, 3}, 1.0f)}});
    EXPECT_EQ(Y.shape(), (std::vector<int64_t>{0, 3}));
    EXPECT_EQ(Y.size(), 0);
    EXPECT_THROW(run_inference(m, {{"A", Tensor({0, 3})}, {"B", Tensor({2, 3}, 1.0f)}}),
                 std::invalid_argument);
}

TEST(BinaryOps, IncompatibleShapesNameTheOp) {
    Model m = single_node("Mul", {"A", "B"}, {"A", "B"});
    try {
        run_inference(m, {{"A", Tensor({2, 3}, 1.0f)}, {"B", Tensor({4}, 1.0f)}});
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("Mul"), std::string::npos) << e.what();
    }
}

TEST(BinaryOps, OutputCountsAgainstTensorBudget) {
    // [N,1] * [1,N] materialises N*N elements from two N-element inputs.
    Model m = single_node("Mul", {"A", "B"}, {"A", "B"});
    RunOptions opts;
    opts.max_tensor_elements = 1000;
    EXPECT_THROW(run_inference(m, {{"A", Tensor({100, 1}, 1.0f)},
                                   {"B", Tensor({1, 100}, 1.0f)}}, opts),
                 crucible::ResourceLimitError);
}

// -----------------------------------------------------------------------
// Clip
// -----------------------------------------------------------------------

TEST(Clip, Opset6UsesAttributes) {
    Model m = single_node("Clip", {"X"}, {"X"}, 6);
    m.graph.node[0].attributes["min"] = float_attr(-1.0f);
    m.graph.node[0].attributes["max"] = float_attr(2.0f);
    expect_data(run_inference(m, {{"X", Tensor({4}, {-5, 0.5f, 2, 9})}}), {-1, 0.5f, 2, 2});
}

TEST(Clip, AbsentBoundsAreFloatLowestAndMax) {
    // Spec / ONNX Runtime: missing bounds are numeric_limits lowest()/max(),
    // so infinities are clamped and NaN propagates.
    const float inf = std::numeric_limits<float>::infinity();
    const float fmax = std::numeric_limits<float>::max();
    for (int64_t opset : {6, 13}) {
        Model m = single_node("Clip", {"X"}, {"X"}, opset);
        Tensor Y = run_inference(m, {{"X", Tensor({3}, {-inf, inf, std::nanf("")})}});
        EXPECT_EQ(Y.data()[0], -fmax) << "opset " << opset;
        EXPECT_EQ(Y.data()[1], fmax) << "opset " << opset;
        EXPECT_TRUE(std::isnan(Y.data()[2])) << "opset " << opset;
    }
}

TEST(Clip, Opset13BoundsFromInitializerAndRuntimeInput) {
    // min is an initializer, max a runtime scalar input.
    Model m = single_node("Clip", {"X", "lo", "hi"}, {"X", "hi"}, 13);
    m.weights["lo"] = Tensor({}, std::vector<float>{-1.0f});
    Tensor Y = run_inference(m, {{"X", Tensor({4}, {-5, 0, 1, 9})},
                                 {"hi", Tensor({}, std::vector<float>{0.5f})}});
    expect_data(Y, {-1, 0, 0.5f, 0.5f});
}

TEST(Clip, EmptyNameSkipsMinAndMinAboveMaxYieldsMax) {
    Model m = single_node("Clip", {"X", "", "hi"}, {"X"}, 13);
    m.weights["hi"] = Tensor({}, std::vector<float>{1.0f});
    expect_data(run_inference(m, {{"X", Tensor({3}, {-100, 0, 5})}}), {-100, 0, 1});

    Model inv = single_node("Clip", {"X", "lo", "hi"}, {"X"}, 13);
    inv.weights["lo"] = Tensor({}, std::vector<float>{2.0f});
    inv.weights["hi"] = Tensor({}, std::vector<float>{1.0f});
    expect_data(run_inference(inv, {{"X", Tensor({3}, {-5, 1.5f, 5})}}), {1, 1, 1});
}

TEST(Clip, NonScalarBoundIsRejectedNamingTheNode) {
    // Initializer bound: caught statically by check_model too.
    Model m = single_node("Clip", {"X", "lo"}, {"X"}, 13);
    m.weights["lo"] = Tensor({2}, {0.0f, 1.0f});
    const auto problems = check_model(m);
    ASSERT_EQ(problems.size(), 1u);
    EXPECT_NE(problems[0].find("Clip_node"), std::string::npos) << problems[0];
    EXPECT_NE(problems[0].find("scalar"), std::string::npos) << problems[0];
    EXPECT_THROW(run_inference(m, {{"X", Tensor({2}, 1.0f)}}), std::runtime_error);

    // Runtime bound: only known at run time.
    Model rt = single_node("Clip", {"X", "lo"}, {"X", "lo"}, 13);
    EXPECT_TRUE(check_model(rt).empty());
    try {
        run_inference(rt, {{"X", Tensor({2}, 1.0f)}, {"lo", Tensor({2}, 0.0f)}});
        FAIL() << "expected a non-scalar min to be rejected";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("Clip_node"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("scalar"), std::string::npos) << e.what();
    }

    // A one-element 1-D bound is accepted, as ONNX Runtime does.
    m.weights["lo"] = Tensor({1}, {0.5f});
    EXPECT_TRUE(check_model(m).empty());
    expect_data(run_inference(m, {{"X", Tensor({2}, {0.0f, 1.0f})}}), {0.5f, 1.0f});
}

TEST(Clip, OpsetMismatchedBoundFormsAreRejected) {
    // Attributes were removed in opset 11; inputs did not exist before it.
    Model attrs = single_node("Clip", {"X"}, {"X"}, 13);
    attrs.graph.node[0].attributes["min"] = float_attr(0.0f);
    EXPECT_FALSE(check_model(attrs).empty());

    Model inputs = single_node("Clip", {"X", "lo"}, {"X"}, 6);
    inputs.weights["lo"] = Tensor({}, std::vector<float>{0.0f});
    EXPECT_FALSE(check_model(inputs).empty());
}

// -----------------------------------------------------------------------
// Transpose
// -----------------------------------------------------------------------

TEST(Transpose, DefaultReversesDims) {
    Model m = single_node("Transpose", {"X"}, {"X"});
    Tensor Y = run_inference(m, {{"X", Tensor({2, 3}, {1, 2, 3, 4, 5, 6})}});
    EXPECT_EQ(Y.shape(), (std::vector<int64_t>{3, 2}));
    expect_data(Y, {1, 4, 2, 5, 3, 6});
}

TEST(Transpose, ExplicitPermOnRank3) {
    // X[i][j][k] = 100i + 10j + k, shape [2,3,2]; perm [1,2,0] -> [3,2,2]
    // with Y[j][k][i] = X[i][j][k].
    std::vector<float> data;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 2; ++k) data.push_back(static_cast<float>(100 * i + 10 * j + k));
    Model m = single_node("Transpose", {"X"}, {"X"});
    m.graph.node[0].attributes["perm"] = ints_attr({1, 2, 0});
    Tensor Y = run_inference(m, {{"X", Tensor({2, 3, 2}, data)}});
    EXPECT_EQ(Y.shape(), (std::vector<int64_t>{3, 2, 2}));
    for (int64_t j = 0; j < 3; ++j)
        for (int64_t k = 0; k < 2; ++k)
            for (int64_t i = 0; i < 2; ++i)
                EXPECT_FLOAT_EQ(Y.at({j, k, i}), static_cast<float>(100 * i + 10 * j + k));
}

TEST(Transpose, InvalidPermIsRejected) {
    Model dup = single_node("Transpose", {"X"}, {"X"});
    dup.graph.node[0].attributes["perm"] = ints_attr({0, 0});
    EXPECT_FALSE(check_model(dup).empty());
    EXPECT_THROW(run_inference(dup, {{"X", Tensor({2, 2}, 1.0f)}}), std::runtime_error);

    // A valid permutation of the wrong length only fails against the input.
    Model len = single_node("Transpose", {"X"}, {"X"});
    len.graph.node[0].attributes["perm"] = ints_attr({1, 0});
    EXPECT_TRUE(check_model(len).empty());
    EXPECT_THROW(run_inference(len, {{"X", Tensor({2, 2, 2}, 1.0f)}}), std::runtime_error);
}

// -----------------------------------------------------------------------
// Regressions
// -----------------------------------------------------------------------

TEST(ExecutorRegression, UnaryOpOnScalarKeepsItsValue) {
    // A rank-0 tensor holds one element; activations used to allocate a
    // data-less output for it and return garbage.
    Model m = single_node("Relu", {"X"}, {"X"});
    Tensor Y = run_inference(m, {{"X", Tensor({}, std::vector<float>{-2.0f})}});
    EXPECT_TRUE(Y.shape().empty());
    expect_data(Y, {0.0f});
    m.graph.node[0].op_type = "Sigmoid";
    expect_data(run_inference(m, {{"X", Tensor({}, std::vector<float>{0.0f})}}), {0.5f});
}

TEST(ExecutorRegression, PlaceholderTensorInputIsRejected) {
    // The data-less Tensor() is not an ONNX value; kernels must not read it.
    Model m = single_node("Add", {"A", "B"}, {"A", "B"});
    EXPECT_THROW(run_inference(m, {{"A", Tensor()}, {"B", Tensor({2}, 1.0f)}}),
                 std::runtime_error);
}

TEST(ExecutorRegression, ReshapeToScalarAndOverflowingTarget) {
    Model m = single_node("Reshape", {"X", "shape"}, {"X"});
    m.int_initializers["shape"] = {};
    Tensor Y = run_inference(m, {{"X", Tensor({1, 1}, {7.0f})}});
    EXPECT_TRUE(Y.shape().empty());
    expect_data(Y, {7.0f});

    // known *= dim used to overflow int64 (UB) before the size check.
    m.int_initializers["shape"] = {INT64_MAX / 2, 4, -1};
    EXPECT_THROW(run_inference(m, {{"X", Tensor({1, 1}, {7.0f})}}), std::runtime_error);
}

TEST(ExecutorRegression, HugeTimeoutDoesNotOverflowIntoAnInstantDeadline) {
    Model m = single_node("Relu", {"X"}, {"X"});
    RunOptions opts;
    opts.timeout_ms = INT64_MAX;
    expect_data(run_inference(m, {{"X", Tensor({2}, {-1.0f, 1.0f})}}, opts), {0.0f, 1.0f});
}

TEST(ExecutorRegression, UnsupportedFeaturesThrowUnsupportedError) {
    Model unknown = single_node("Cos", {"X"}, {"X"});
    EXPECT_THROW(run_inference(unknown, {{"X", Tensor({1}, 1.0f)}}), crucible::UnsupportedError);

    Model ceil = single_node("MaxPool", {"X"}, {"X"});
    ceil.graph.node[0].attributes["kernel_shape"] = ints_attr({2, 2});
    Attribute one;
    one.type = Attribute::Type::Int;
    one.i = 1;
    ceil.graph.node[0].attributes["ceil_mode"] = one;
    EXPECT_THROW(run_inference(ceil, {{"X", Tensor({1, 1, 3, 3}, 1.0f)}}),
                 crucible::UnsupportedError);
}

TEST(ExecutorRegression, WrongTypedAttributeIsRejectedNotDefaulted) {
    // A TENSOR-typed `alpha` used to parse as float 0.0 and silently turn
    // LeakyRelu into Relu; the parser now marks it Unsupported.
    Model m = single_node("LeakyRelu", {"X"}, {"X"});
    Attribute tensor_attr;
    tensor_attr.type = Attribute::Type::Unsupported;
    m.graph.node[0].attributes["alpha"] = tensor_attr;
    EXPECT_THROW(run_inference(m, {{"X", Tensor({1}, -1.0f)}}), std::runtime_error);
}

TEST(SupportedOps, ListsTheNewOperatorsSorted) {
    const auto& ops = crucible::supported_ops();
    EXPECT_EQ(ops.size(), 25u);
    EXPECT_TRUE(std::is_sorted(ops.begin(), ops.end()));
    for (const char* op : {"Clip", "Div", "Mul", "Sub", "Transpose"}) {
        EXPECT_NE(std::find(ops.begin(), ops.end(), op), ops.end()) << op;
    }
}
