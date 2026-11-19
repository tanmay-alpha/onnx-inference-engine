// GoogleTest cases for the C ABI (engine/include/crucible/c_api.h):
// status classification and descriptor validation. Models are written as
// hand-encoded ONNX protobuf bytes so each case controls the exact node
// names, op types and paths that end up in error messages.

#include "crucible/c_api.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

std::string varint(uint64_t v) {
    std::string s;
    while (v >= 0x80) {
        s += static_cast<char>((v & 0x7f) | 0x80);
        v >>= 7;
    }
    s += static_cast<char>(v);
    return s;
}

// Length-delimited field (wire type 2).
std::string field(uint32_t num, const std::string& payload) {
    return varint((uint64_t{num} << 3) | 2) + varint(payload.size()) + payload;
}

// ModelProto with one node X -> op -> Y, graph input X, output Y, opset 17.
std::string one_node_model(const std::string& op, const std::string& node_name,
                           const std::string& node_input = "X") {
    const std::string node = field(1, node_input) + field(2, "Y") +
                             field(3, node_name) + field(4, op);
    const std::string graph = field(1, node) + field(11, field(1, "X")) +
                              field(12, field(1, "Y"));
    const std::string opset = varint((2u << 3) | 0) + varint(17);
    return field(7, graph) + field(8, opset);
}

// Writes `bytes` under engine/tests/fixtures (ctest's cwd is the repo
// root) and removes it again on destruction.
struct TempModel {
    std::string path;
    TempModel(const std::string& name, const std::string& bytes)
        : path("engine/tests/fixtures/_" + name + ".onnx") {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f) {
            std::fwrite(bytes.data(), 1, bytes.size(), f);
            std::fclose(f);
        }
    }
    ~TempModel() { std::remove(path.c_str()); }
};

std::string last_error() {
    const char* e = crucible_last_error();
    return e ? e : "";
}

bool starts_with(const std::string& s, const char* prefix) {
    return s.rfind(prefix, 0) == 0;
}

CrucibleStatus run_one(CrucibleModel* m, CrucibleTensorDesc in,
                       float** out, CrucibleTensorDesc* out_desc) {
    return crucible_run(m, &in, 1, out, out_desc, 1);
}

}  // namespace

TEST(CApi, MissingFileIsIoEvenIfPathSaysUnsupported) {
    // The path is echoed in the message; it must not drive classification.
    EXPECT_EQ(crucible_load("engine/tests/fixtures/_unsupported_not_supported.onnx"), nullptr);
    EXPECT_TRUE(starts_with(last_error(), "CRUCIBLE_ERR_IO: ")) << last_error();
}

TEST(CApi, GarbageFileIsParseError) {
    TempModel f("capi_garbage", std::string("\x0a\xff\xff\xff\x0f", 5));
    EXPECT_EQ(crucible_load(f.path.c_str()), nullptr);
    EXPECT_TRUE(starts_with(last_error(), "CRUCIBLE_ERR_PARSE: ")) << last_error();
}

TEST(CApi, UnsupportedOpIsUnsupported) {
    TempModel f("capi_cos", one_node_model("Cos", "plain_node"));
    CrucibleModel* m = crucible_load(f.path.c_str());
    ASSERT_NE(m, nullptr) << last_error();
    int64_t shape[1] = {2};
    float x[2] = {0.0f, 1.0f};
    float* out = nullptr;
    CrucibleTensorDesc out_desc{};
    EXPECT_EQ(run_one(m, {shape, 1, 2, x}, &out, &out_desc), CRUCIBLE_ERR_UNSUPPORTED);
    EXPECT_NE(last_error().find("Cos"), std::string::npos) << last_error();
    crucible_free(m);
}

TEST(CApi, RuntimeErrorMentioningUnsupportedStaysRuntime) {
    // A dangling edge on a node whose (model-controlled) names contain
    // "not supported" is a runtime failure, not an unsupported feature.
    TempModel f("capi_dangling",
                one_node_model("Identity", "op not supported", "unsupported_ghost"));
    CrucibleModel* m = crucible_load(f.path.c_str());
    ASSERT_NE(m, nullptr) << last_error();
    int64_t shape[1] = {1};
    float x[1] = {1.0f};
    float* out = nullptr;
    CrucibleTensorDesc out_desc{};
    EXPECT_EQ(run_one(m, {shape, 1, 1, x}, &out, &out_desc), CRUCIBLE_ERR_RUNTIME)
        << last_error();
    crucible_free(m);
}

TEST(CApi, RunsAndRejectsMalformedDescriptors) {
    TempModel f("capi_identity", one_node_model("Identity", "id"));
    CrucibleModel* m = crucible_load(f.path.c_str());
    ASSERT_NE(m, nullptr) << last_error();

    CrucibleModelInfo info{};
    ASSERT_EQ(crucible_model_info(m, &info), CRUCIBLE_OK);
    EXPECT_EQ(info.num_inputs, 1);
    EXPECT_EQ(info.num_outputs, 1);
    EXPECT_EQ(std::string(info.input_names[0]), "X");

    int64_t shape[2] = {2, 3};
    float x[6] = {1, 2, 3, 4, 5, 6};
    float* out = nullptr;
    CrucibleTensorDesc out_desc{};
    ASSERT_EQ(run_one(m, {shape, 2, 6, x}, &out, &out_desc), CRUCIBLE_OK) << last_error();
    ASSERT_EQ(out_desc.rank, 2);
    EXPECT_EQ(out_desc.shape[0], 2);
    EXPECT_EQ(out_desc.shape[1], 3);
    ASSERT_EQ(out_desc.size, 6);
    EXPECT_FLOAT_EQ(out[5], 6.0f);
    crucible_free_array(out);
    crucible_free_array(out_desc.shape);

    // size != prod(shape) and null data with size > 0 are rejected.
    EXPECT_EQ(run_one(m, {shape, 2, 5, x}, &out, &out_desc), CRUCIBLE_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(run_one(m, {shape, 2, 6, nullptr}, &out, &out_desc),
              CRUCIBLE_ERR_INVALID_ARGUMENT);

    // A zero-size tensor needs no data pointer.
    int64_t empty_shape[2] = {0, 3};
    ASSERT_EQ(run_one(m, {empty_shape, 2, 0, nullptr}, &out, &out_desc), CRUCIBLE_OK)
        << last_error();
    EXPECT_EQ(out_desc.size, 0);
    EXPECT_EQ(out, nullptr);
    crucible_free_array(out_desc.shape);

    crucible_free(m);
}
