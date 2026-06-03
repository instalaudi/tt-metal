// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "llk_math_eltwise_binary_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_common.h"
#include "experimental/ckernel_sfpu_binary_max_min.h"

namespace ckernel {

// Binary maximum
inline void llk_math_eltwise_binary_sfpu_binary_max_init() {
    _llk_math_eltwise_sfpu_init_();
    sfpu::_init_binary_max_min_();
}

template <bool APPROXIMATE>
inline void llk_math_eltwise_binary_sfpu_binary_max(
    uint dst_index0, uint32_t dst_index1, uint32_t odst, VectorMode vector_mode = VectorMode::RC) {
    _llk_math_eltwise_binary_sfpu_params_<APPROXIMATE>(
        ckernel::sfpu::calculate_binary_max_min<DataFormat::Float32, true>,
        0,
        vector_mode,
        dst_index0,
        dst_index1,
        odst);
}

inline void llk_math_eltwise_binary_sfpu_binary_max_int32_init() {
    _llk_math_eltwise_sfpu_init_();
    sfpu::_init_binary_max_min_();
}

template <bool APPROXIMATE>
inline void llk_math_eltwise_binary_sfpu_binary_max_int32(
    uint dst_index0, uint32_t dst_index1, uint32_t odst, VectorMode vector_mode = VectorMode::RC) {
    _llk_math_eltwise_binary_sfpu_params_<APPROXIMATE>(
        ckernel::sfpu::calculate_binary_max_min<DataFormat::Int32, true>, 0, vector_mode, dst_index0, dst_index1, odst);
}

inline void llk_math_eltwise_binary_sfpu_binary_max_uint32_init() {
    _llk_math_eltwise_sfpu_init_();
    sfpu::_init_binary_max_min_();
}

template <bool APPROXIMATE>
inline void llk_math_eltwise_binary_sfpu_binary_max_uint32(
    uint dst_index0, uint32_t dst_index1, uint32_t odst, VectorMode vector_mode = VectorMode::RC) {
    _llk_math_eltwise_binary_sfpu_params_<APPROXIMATE>(
        ckernel::sfpu::calculate_binary_max_min<DataFormat::Int32, true>, 0, vector_mode, dst_index0, dst_index1, odst);
}

// Binary minimum
inline void llk_math_eltwise_binary_sfpu_binary_min_init() {
    _llk_math_eltwise_sfpu_init_();
    sfpu::_init_binary_max_min_();
}

template <bool APPROXIMATE>
inline void llk_math_eltwise_binary_sfpu_binary_min(
    uint dst_index0, uint32_t dst_index1, uint32_t odst, VectorMode vector_mode = VectorMode::RC) {
    _llk_math_eltwise_binary_sfpu_params_<APPROXIMATE>(
        ckernel::sfpu::calculate_binary_max_min<DataFormat::Float32, false>,
        0,
        vector_mode,
        dst_index0,
        dst_index1,
        odst);
}

inline void llk_math_eltwise_binary_sfpu_binary_min_int32_init() {
    _llk_math_eltwise_sfpu_init_();
    sfpu::_init_binary_max_min_();
}

template <bool APPROXIMATE>
inline void llk_math_eltwise_binary_sfpu_binary_min_int32(
    uint dst_index0, uint32_t dst_index1, uint32_t odst, VectorMode vector_mode = VectorMode::RC) {
    _llk_math_eltwise_binary_sfpu_params_<APPROXIMATE>(
        ckernel::sfpu::calculate_binary_max_min<DataFormat::Int32, false>,
        0,
        vector_mode,
        dst_index0,
        dst_index1,
        odst);
}

inline void llk_math_eltwise_binary_sfpu_binary_min_uint32_init() {
    _llk_math_eltwise_sfpu_init_();
    sfpu::_init_binary_max_min_();
}

template <bool APPROXIMATE>
inline void llk_math_eltwise_binary_sfpu_binary_min_uint32(
    uint dst_index0, uint32_t dst_index1, uint32_t odst, VectorMode vector_mode = VectorMode::RC) {
    _llk_math_eltwise_binary_sfpu_params_<APPROXIMATE>(
        ckernel::sfpu::calculate_binary_max_min<DataFormat::Int32, false>,
        0,
        vector_mode,
        dst_index0,
        dst_index1,
        odst);
}

}  // namespace ckernel
