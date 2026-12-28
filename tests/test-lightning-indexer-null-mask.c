#include "ggml.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_mask_assertion(const char * message) {
    // A segmentation fault bypasses this callback and fails the test.
    if (strstr(message, "GGML_ASSERT(mask") != NULL) {
        exit(EXIT_SUCCESS);
    }
    fprintf(stderr, "Unexpected error: %s\n", message);
    exit(EXIT_FAILURE);
}

int main(void) {
    struct ggml_init_params params = {
        .mem_size   = 4 * ggml_tensor_overhead(),
        .mem_buffer = NULL,
        .no_alloc   = true,
    };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 4,  4, 1);
    struct ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 1, 16, 1);
    struct ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  4, 4,  1, 1);

    ggml_set_abort_callback(check_mask_assertion);
    ggml_lightning_indexer(ctx, q, k, w, NULL);
    ggml_free(ctx);
    fprintf(stderr, "Expected a missing mask assertion\n");
    return EXIT_FAILURE;
}
