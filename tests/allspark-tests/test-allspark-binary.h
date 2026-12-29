#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <initializer_list>

/**
 * @brief Checks the supported input pairs for binary operations that preserve the left type.
 *
 * @param device The AllSpark device to query.
 * @param op The out-of-place ggml constructor.
 * @param inplace The corresponding in-place constructor.
 * @return True if both variants accept exactly the expected input pairs.
 */
static bool check_binary_types(ggml_backend_dev_t device, decltype(&ggml_add) op, decltype(&ggml_add) inplace) {
    bool ok = true;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32,
                                GGML_TYPE_I32, GGML_TYPE_I64, GGML_TYPE_I8, GGML_TYPE_I16 };
    for (auto left : types) {
        auto * a = ggml_new_tensor_2d(ctx.get(), left, 4, 2);
        for (auto right : types) {
            auto * b = ggml_new_tensor_2d(ctx.get(), right, 4, 2);
            const bool expected = (left == GGML_TYPE_F32  && right == GGML_TYPE_F32) ||
                                  (left == GGML_TYPE_F16  && (right == GGML_TYPE_F16  || right == GGML_TYPE_F32)) ||
                                  (left == GGML_TYPE_BF16 && (right == GGML_TYPE_BF16 || right == GGML_TYPE_F32));
            for (auto * node : { op(ctx.get(), a, b), inplace(ctx.get(), a, b) }) {
                if (ggml_backend_dev_supports_op(device, node) != expected) {
                    fprintf(stderr, "%s%s(%s, %s): expected support=%d\n", ggml_op_name(node->op),
                            node->view_src ? "_inplace" : "", ggml_type_name(left), ggml_type_name(right), expected);
                    ok = false;
                }
            }
        }
    }
    return ok;
}
