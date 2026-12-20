/*
 * Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0 OR ISC
 */

/*
 * Name:        mlkem_poly_cbd2_avx2_asm
 *
 * Description: Constant-time AVX2 CBD (eta=2) polynomial sampling.
 *              Maps 128 uniform random bytes to 256 int16_t coefficients in [-2, 2].
 *
 * Arguments:   - int16_t *r:         output array of 256 int16_t coefficients (512 bytes)
 *              - const uint8_t *buf: input array of 128 random bytes
 *
 * Each 4-bit nibble n = (b3 b2 b1 b0) maps directly via register-only vpshufb
 * to (int8_t)(popcnt(n & 3) - popcnt(n >> 2)) in [-2, 2]:
 *   LUT = {0, 1, 1, 2, -1, 0, 0, 1, -1, 0, 0, 1, -2, -1, -1, 0}
 */

#include "_internal_s2n_bignum_x86_att.h"

.text
.balign 32
        S2N_BN_SYM_VISIBILITY_DIRECTIVE(mlkem_poly_cbd2_avx2_asm)
        S2N_BN_SYM_PRIVACY_DIRECTIVE(mlkem_poly_cbd2_avx2_asm)
S2N_BN_SYMBOL(mlkem_poly_cbd2_avx2_asm):
        .cfi_startproc
        _CET_ENDBR

        vbroadcasti128 .Lcbd2_lut(%rip), %ymm7
        vbroadcasti128 .Lcbd2_mask0f(%rip), %ymm6
        movl $4, %ecx

.balign 16
.Lcbd2_loop:
        vmovdqu (%rsi), %ymm0
        vpand %ymm6, %ymm0, %ymm1          # low nibbles  (even coeffs)
        vpsrlw $4, %ymm0, %ymm2
        vpand %ymm6, %ymm2, %ymm2          # high nibbles (odd coeffs)

        vpshufb %ymm1, %ymm7, %ymm1        # even int8 coeffs: [c0,c2..c30 | c32,c34..c62]
        vpshufb %ymm2, %ymm7, %ymm2        # odd  int8 coeffs: [c1,c3..c31 | c33,c35..c63]

        vpunpcklbw %ymm2, %ymm1, %ymm3     # [c0..c15  | c32..c47]
        vpunpckhbw %ymm2, %ymm1, %ymm4     # [c16..c31 | c48..c63]

        vpmovsxbw %xmm3, %ymm0
        vmovdqu %ymm0, 0(%rdi)
        vpmovsxbw %xmm4, %ymm1
        vmovdqu %ymm1, 32(%rdi)

        vextracti128 $1, %ymm3, %xmm3
        vpmovsxbw %xmm3, %ymm0
        vmovdqu %ymm0, 64(%rdi)
        vextracti128 $1, %ymm4, %xmm4
        vpmovsxbw %xmm4, %ymm1
        vmovdqu %ymm1, 96(%rdi)

        addq $32, %rsi
        addq $128, %rdi
        decl %ecx
        jnz .Lcbd2_loop

        vzeroupper
        ret
        .cfi_endproc

S2N_BN_SIZE_DIRECTIVE(mlkem_poly_cbd2_avx2_asm)

.section .rodata
.balign 16
.Lcbd2_lut:
        .byte 0, 1, 1, 2, -1, 0, 0, 1, -1, 0, 0, 1, -2, -1, -1, 0
.Lcbd2_mask0f:
        .byte 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f
        .byte 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f

#if defined(__ELF__)
.section .note.GNU-stack,"",%progbits
#endif
