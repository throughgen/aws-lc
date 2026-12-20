// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0 OR ISC

// AVX-512F + AVX-512VL 4-way batched Keccak-f[1600] permutation.
//
// Signature:
//   void sha3_keccak4_f1600_avx512(uint64_t a[100], const uint64_t rc[24]);
//
// Input/output |a| holds four contiguous 25-lane Keccak states:
//   state0: a[0..24]   (bytes 0..199)
//   state1: a[25..49]  (bytes 200..399)
//   state2: a[50..74]  (bytes 400..599)
//   state3: a[75..99]  (bytes 600..799)
//
// Uses 256-bit EVEX registers (ymm0..ymm31):
//   - ymm0..ymm24 hold all 25 interleaved lanes (zero stack spills in the
//     24-round loop).
//   - ymm25..ymm31 are scratch registers.
//   - vpternlogq ($0x96 for 3-way XOR, $0xD2 for Chi), vprolq (single-insn
//     64-bit rotate), and embedded broadcast for Iota.
//
// Standard SysV x86-64 ABI: RDI = a, RSI = rc.

#if defined(__x86_64__) && !defined(OPENSSL_NO_ASM) && \
    !defined(MY_ASSEMBLER_IS_TOO_OLD_FOR_512AVX) && \
    (defined(__linux__) || defined(__APPLE__))

#include <openssl/asm_base.h>

.text
.balign 32

.globl sha3_keccak4_f1600_avx512
#if !defined(__APPLE__)
.type sha3_keccak4_f1600_avx512, @function
#endif
sha3_keccak4_f1600_avx512:
.cfi_startproc
    _CET_ENDBR

    // Macro to load and transpose 4 lanes (k..k+3) from 4 states into
    // ymm(k)..ymm(k+3).
.macro LOAD_TRANSPOSE_4 off, r0, r1, r2, r3
    vmovdqu64   (\off)(%rdi),       %ymm25
    vmovdqu64   (\off+200)(%rdi),   %ymm26
    vmovdqu64   (\off+400)(%rdi),   %ymm27
    vmovdqu64   (\off+600)(%rdi),   %ymm28
    vpunpcklqdq %ymm26, %ymm25, %ymm29
    vpunpckhqdq %ymm26, %ymm25, %ymm30
    vpunpcklqdq %ymm28, %ymm27, %ymm31
    vpunpckhqdq %ymm28, %ymm27, %ymm25
    vshufi64x2  $0x00, %ymm31, %ymm29, \r0
    vshufi64x2  $0x00, %ymm25, %ymm30, \r1
    vshufi64x2  $0x03, %ymm31, %ymm29, \r2
    vshufi64x2  $0x03, %ymm25, %ymm30, \r3
.endm

    // Macro to un-transpose and store 4 lanes (k..k+3) from ymm(k)..ymm(k+3)
    // back to 4 states.
.macro STORE_TRANSPOSE_4 off, r0, r1, r2, r3
    vpunpcklqdq \r1, \r0, %ymm25
    vpunpckhqdq \r1, \r0, %ymm26
    vpunpcklqdq \r3, \r2, %ymm27
    vpunpckhqdq \r3, \r2, %ymm28
    vshufi64x2  $0x00, %ymm27, %ymm25, %ymm29
    vshufi64x2  $0x00, %ymm28, %ymm26, %ymm30
    vshufi64x2  $0x03, %ymm27, %ymm25, %ymm31
    vshufi64x2  $0x03, %ymm28, %ymm26, %ymm25
    vmovdqu64   %ymm29, (\off)(%rdi)
    vmovdqu64   %ymm30, (\off+200)(%rdi)
    vmovdqu64   %ymm31, (\off+400)(%rdi)
    vmovdqu64   %ymm25, (\off+600)(%rdi)
.endm

    LOAD_TRANSPOSE_4   0, %ymm0,  %ymm1,  %ymm2,  %ymm3
    LOAD_TRANSPOSE_4  32, %ymm4,  %ymm5,  %ymm6,  %ymm7
    LOAD_TRANSPOSE_4  64, %ymm8,  %ymm9,  %ymm10, %ymm11
    LOAD_TRANSPOSE_4  96, %ymm12, %ymm13, %ymm14, %ymm15
    LOAD_TRANSPOSE_4 128, %ymm16, %ymm17, %ymm18, %ymm19
    LOAD_TRANSPOSE_4 160, %ymm20, %ymm21, %ymm22, %ymm23

    // Lane 24 (offset 192 in each state)
    vmovq         192(%rdi), %xmm25
    vpinsrq       $1, 392(%rdi), %xmm25, %xmm25
    vmovq         592(%rdi), %xmm26
    vpinsrq       $1, 792(%rdi), %xmm26, %xmm26
    vinserti64x2  $1, %xmm26, %ymm25, %ymm24

    movl $24, %ecx

.balign 32
.Lkeccak4_avx512_round:
    // ---- Theta ----
    // C[x] = A[x] ^ A[x+5] ^ A[x+10] ^ A[x+15] ^ A[x+20]
    vmovdqa64   %ymm0, %ymm25
    vpternlogq  $0x96, %ymm5,  %ymm10, %ymm25
    vpternlogq  $0x96, %ymm15, %ymm20, %ymm25

    vmovdqa64   %ymm1, %ymm26
    vpternlogq  $0x96, %ymm6,  %ymm11, %ymm26
    vpternlogq  $0x96, %ymm16, %ymm21, %ymm26

    vmovdqa64   %ymm2, %ymm27
    vpternlogq  $0x96, %ymm7,  %ymm12, %ymm27
    vpternlogq  $0x96, %ymm17, %ymm22, %ymm27

    vmovdqa64   %ymm3, %ymm28
    vpternlogq  $0x96, %ymm8,  %ymm13, %ymm28
    vpternlogq  $0x96, %ymm18, %ymm23, %ymm28

    vmovdqa64   %ymm4, %ymm29
    vpternlogq  $0x96, %ymm9,  %ymm14, %ymm29
    vpternlogq  $0x96, %ymm19, %ymm24, %ymm29

    // D[x] = C[(x+4)%5] ^ ROL64(C[(x+1)%5], 1)
    // Apply D[0] (C[4] ^ ROL(C[1], 1)) to col 0
    vprolq      $1, %ymm26, %ymm30
    vpxorq      %ymm29, %ymm30, %ymm30
    vpxorq      %ymm30, %ymm0,  %ymm0
    vpxorq      %ymm30, %ymm5,  %ymm5
    vpxorq      %ymm30, %ymm10, %ymm10
    vpxorq      %ymm30, %ymm15, %ymm15
    vpxorq      %ymm30, %ymm20, %ymm20

    // Apply D[1] (C[0] ^ ROL(C[2], 1)) to col 1
    vprolq      $1, %ymm27, %ymm31
    vpxorq      %ymm25, %ymm31, %ymm31
    vpxorq      %ymm31, %ymm1,  %ymm1
    vpxorq      %ymm31, %ymm6,  %ymm6
    vpxorq      %ymm31, %ymm11, %ymm11
    vpxorq      %ymm31, %ymm16, %ymm16
    vpxorq      %ymm31, %ymm21, %ymm21

    // Apply D[2] (C[1] ^ ROL(C[3], 1)) to col 2
    vprolq      $1, %ymm28, %ymm30
    vpxorq      %ymm26, %ymm30, %ymm30
    vpxorq      %ymm30, %ymm2,  %ymm2
    vpxorq      %ymm30, %ymm7,  %ymm7
    vpxorq      %ymm30, %ymm12, %ymm12
    vpxorq      %ymm30, %ymm17, %ymm17
    vpxorq      %ymm30, %ymm22, %ymm22

    // Apply D[3] (C[2] ^ ROL(C[4], 1)) to col 3
    vprolq      $1, %ymm29, %ymm31
    vpxorq      %ymm27, %ymm31, %ymm31
    vpxorq      %ymm31, %ymm3,  %ymm3
    vpxorq      %ymm31, %ymm8,  %ymm8
    vpxorq      %ymm31, %ymm13, %ymm13
    vpxorq      %ymm31, %ymm18, %ymm18
    vpxorq      %ymm31, %ymm23, %ymm23

    // Apply D[4] (C[3] ^ ROL(C[0], 1)) to col 4
    vprolq      $1, %ymm25, %ymm30
    vpxorq      %ymm28, %ymm30, %ymm30
    vpxorq      %ymm30, %ymm4,  %ymm4
    vpxorq      %ymm30, %ymm9,  %ymm9
    vpxorq      %ymm30, %ymm14, %ymm14
    vpxorq      %ymm30, %ymm19, %ymm19
    vpxorq      %ymm30, %ymm24, %ymm24

    // ---- Rho + Pi (in-place 24-cycle, lane 0 unchanged) ----
    vprolq      $44, %ymm6,  %ymm25
    vprolq      $20, %ymm9,  %ymm6
    vprolq      $61, %ymm22, %ymm9
    vprolq      $39, %ymm14, %ymm22
    vprolq      $18, %ymm20, %ymm14
    vprolq      $62, %ymm2,  %ymm20
    vprolq      $43, %ymm12, %ymm2
    vprolq      $25, %ymm13, %ymm12
    vprolq      $8,  %ymm19, %ymm13
    vprolq      $56, %ymm23, %ymm19
    vprolq      $41, %ymm15, %ymm23
    vprolq      $27, %ymm4,  %ymm15
    vprolq      $14, %ymm24, %ymm4
    vprolq      $2,  %ymm21, %ymm24
    vprolq      $55, %ymm8,  %ymm21
    vprolq      $45, %ymm16, %ymm8
    vprolq      $36, %ymm5,  %ymm16
    vprolq      $28, %ymm3,  %ymm5
    vprolq      $21, %ymm18, %ymm3
    vprolq      $15, %ymm17, %ymm18
    vprolq      $10, %ymm11, %ymm17
    vprolq      $6,  %ymm7,  %ymm11
    vprolq      $3,  %ymm10, %ymm7
    vprolq      $1,  %ymm1,  %ymm10
    vmovdqa64   %ymm25, %ymm1

    // ---- Chi (vpternlogq $0xD2: dst ^= (~src1 & src2)) ----
    // Row 0 (0..4)
    vmovdqa64   %ymm0, %ymm25
    vmovdqa64   %ymm1, %ymm26
    vpternlogq  $0xD2, %ymm2,  %ymm1,  %ymm0
    vpternlogq  $0xD2, %ymm3,  %ymm2,  %ymm1
    vpternlogq  $0xD2, %ymm4,  %ymm3,  %ymm2
    vpternlogq  $0xD2, %ymm25, %ymm4,  %ymm3
    vpternlogq  $0xD2, %ymm26, %ymm25, %ymm4

    // Row 1 (5..9)
    vmovdqa64   %ymm5, %ymm27
    vmovdqa64   %ymm6, %ymm28
    vpternlogq  $0xD2, %ymm7,  %ymm6,  %ymm5
    vpternlogq  $0xD2, %ymm8,  %ymm7,  %ymm6
    vpternlogq  $0xD2, %ymm9,  %ymm8,  %ymm7
    vpternlogq  $0xD2, %ymm27, %ymm9,  %ymm8
    vpternlogq  $0xD2, %ymm28, %ymm27, %ymm9

    // Row 2 (10..14)
    vmovdqa64   %ymm10, %ymm29
    vmovdqa64   %ymm11, %ymm30
    vpternlogq  $0xD2, %ymm12, %ymm11, %ymm10
    vpternlogq  $0xD2, %ymm13, %ymm12, %ymm11
    vpternlogq  $0xD2, %ymm14, %ymm13, %ymm12
    vpternlogq  $0xD2, %ymm29, %ymm14, %ymm13
    vpternlogq  $0xD2, %ymm30, %ymm29, %ymm14

    // Row 3 (15..19)
    vmovdqa64   %ymm15, %ymm25
    vmovdqa64   %ymm16, %ymm26
    vpternlogq  $0xD2, %ymm17, %ymm16, %ymm15
    vpternlogq  $0xD2, %ymm18, %ymm17, %ymm16
    vpternlogq  $0xD2, %ymm19, %ymm18, %ymm17
    vpternlogq  $0xD2, %ymm25, %ymm19, %ymm18
    vpternlogq  $0xD2, %ymm26, %ymm25, %ymm19

    // Row 4 (20..24)
    vmovdqa64   %ymm20, %ymm27
    vmovdqa64   %ymm21, %ymm28
    vpternlogq  $0xD2, %ymm22, %ymm21, %ymm20
    vpternlogq  $0xD2, %ymm23, %ymm22, %ymm21
    vpternlogq  $0xD2, %ymm24, %ymm23, %ymm22
    vpternlogq  $0xD2, %ymm27, %ymm24, %ymm23
    vpternlogq  $0xD2, %ymm28, %ymm27, %ymm24

    // ---- Iota ----
    vpxorq      (%rsi){1to4}, %ymm0, %ymm0
    addq        $8, %rsi
    decl        %ecx
    jnz         .Lkeccak4_avx512_round

    // Un-transpose and store all 25 lanes
    STORE_TRANSPOSE_4   0, %ymm0,  %ymm1,  %ymm2,  %ymm3
    STORE_TRANSPOSE_4  32, %ymm4,  %ymm5,  %ymm6,  %ymm7
    STORE_TRANSPOSE_4  64, %ymm8,  %ymm9,  %ymm10, %ymm11
    STORE_TRANSPOSE_4  96, %ymm12, %ymm13, %ymm14, %ymm15
    STORE_TRANSPOSE_4 128, %ymm16, %ymm17, %ymm18, %ymm19
    STORE_TRANSPOSE_4 160, %ymm20, %ymm21, %ymm22, %ymm23

    // Store lane 24
    vmovq         %xmm24, 192(%rdi)
    vpextrq       $1, %xmm24, 392(%rdi)
    vextracti64x2 $1, %ymm24, %xmm26
    vmovq         %xmm26, 592(%rdi)
    vpextrq       $1, %xmm26, 792(%rdi)

    vzeroupper
    ret
.cfi_endproc
#if !defined(__APPLE__)
.size sha3_keccak4_f1600_avx512, .-sha3_keccak4_f1600_avx512
#endif

// ----------------------------------------------------------------------------
// Shared 8-way AVX-512F Keccak-f[1600] 24-round macro (zmm0..zmm24 = state,
// zmm25..zmm31 = scratch, rc_reg = pointer to rc[24], cnt_reg = 32-bit loop ctr)
// ----------------------------------------------------------------------------
.macro KECCAK8_AVX512_24ROUNDS rc_reg, cnt_reg, label
    movl $24, \cnt_reg
.balign 32
\label:
    // Theta
    vmovdqa64   %zmm0, %zmm25
    vpternlogq  $0x96, %zmm5,  %zmm10, %zmm25
    vpternlogq  $0x96, %zmm15, %zmm20, %zmm25

    vmovdqa64   %zmm1, %zmm26
    vpternlogq  $0x96, %zmm6,  %zmm11, %zmm26
    vpternlogq  $0x96, %zmm16, %zmm21, %zmm26

    vmovdqa64   %zmm2, %zmm27
    vpternlogq  $0x96, %zmm7,  %zmm12, %zmm27
    vpternlogq  $0x96, %zmm17, %zmm22, %zmm27

    vmovdqa64   %zmm3, %zmm28
    vpternlogq  $0x96, %zmm8,  %zmm13, %zmm28
    vpternlogq  $0x96, %zmm18, %zmm23, %zmm28

    vmovdqa64   %zmm4, %zmm29
    vpternlogq  $0x96, %zmm9,  %zmm14, %zmm29
    vpternlogq  $0x96, %zmm19, %zmm24, %zmm29

    vprolq      $1, %zmm26, %zmm30
    vpxorq      %zmm29, %zmm30, %zmm30
    vpxorq      %zmm30, %zmm0,  %zmm0
    vpxorq      %zmm30, %zmm5,  %zmm5
    vpxorq      %zmm30, %zmm10, %zmm10
    vpxorq      %zmm30, %zmm15, %zmm15
    vpxorq      %zmm30, %zmm20, %zmm20

    vprolq      $1, %zmm27, %zmm31
    vpxorq      %zmm25, %zmm31, %zmm31
    vpxorq      %zmm31, %zmm1,  %zmm1
    vpxorq      %zmm31, %zmm6,  %zmm6
    vpxorq      %zmm31, %zmm11, %zmm11
    vpxorq      %zmm31, %zmm16, %zmm16
    vpxorq      %zmm31, %zmm21, %zmm21

    vprolq      $1, %zmm28, %zmm30
    vpxorq      %zmm26, %zmm30, %zmm30
    vpxorq      %zmm30, %zmm2,  %zmm2
    vpxorq      %zmm30, %zmm7,  %zmm7
    vpxorq      %zmm30, %zmm12, %zmm12
    vpxorq      %zmm30, %zmm17, %zmm17
    vpxorq      %zmm30, %zmm22, %zmm22

    vprolq      $1, %zmm29, %zmm31
    vpxorq      %zmm27, %zmm31, %zmm31
    vpxorq      %zmm31, %zmm3,  %zmm3
    vpxorq      %zmm31, %zmm8,  %zmm8
    vpxorq      %zmm31, %zmm13, %zmm13
    vpxorq      %zmm31, %zmm18, %zmm18
    vpxorq      %zmm31, %zmm23, %zmm23

    vprolq      $1, %zmm25, %zmm30
    vpxorq      %zmm28, %zmm30, %zmm30
    vpxorq      %zmm30, %zmm4,  %zmm4
    vpxorq      %zmm30, %zmm9,  %zmm9
    vpxorq      %zmm30, %zmm14, %zmm14
    vpxorq      %zmm30, %zmm19, %zmm19
    vpxorq      %zmm30, %zmm24, %zmm24

    // Rho + Pi
    vprolq      $44, %zmm6,  %zmm25
    vprolq      $20, %zmm9,  %zmm6
    vprolq      $61, %zmm22, %zmm9
    vprolq      $39, %zmm14, %zmm22
    vprolq      $18, %zmm20, %zmm14
    vprolq      $62, %zmm2,  %zmm20
    vprolq      $43, %zmm12, %zmm2
    vprolq      $25, %zmm13, %zmm12
    vprolq      $8,  %zmm19, %zmm13
    vprolq      $56, %zmm23, %zmm19
    vprolq      $41, %zmm15, %zmm23
    vprolq      $27, %zmm4,  %zmm15
    vprolq      $14, %zmm24, %zmm4
    vprolq      $2,  %zmm21, %zmm24
    vprolq      $55, %zmm8,  %zmm21
    vprolq      $45, %zmm16, %zmm8
    vprolq      $36, %zmm5,  %zmm16
    vprolq      $28, %zmm3,  %zmm5
    vprolq      $21, %zmm18, %zmm3
    vprolq      $15, %zmm17, %zmm18
    vprolq      $10, %zmm11, %zmm17
    vprolq      $6,  %zmm7,  %zmm11
    vprolq      $3,  %zmm10, %zmm7
    vprolq      $1,  %zmm1,  %zmm10
    vmovdqa64   %zmm25, %zmm1

    // Chi
    vmovdqa64   %zmm0, %zmm25
    vmovdqa64   %zmm1, %zmm26
    vpternlogq  $0xD2, %zmm2,  %zmm1,  %zmm0
    vpternlogq  $0xD2, %zmm3,  %zmm2,  %zmm1
    vpternlogq  $0xD2, %zmm4,  %zmm3,  %zmm2
    vpternlogq  $0xD2, %zmm25, %zmm4,  %zmm3
    vpternlogq  $0xD2, %zmm26, %zmm25, %zmm4

    vmovdqa64   %zmm5, %zmm27
    vmovdqa64   %zmm6, %zmm28
    vpternlogq  $0xD2, %zmm7,  %zmm6,  %zmm5
    vpternlogq  $0xD2, %zmm8,  %zmm7,  %zmm6
    vpternlogq  $0xD2, %zmm9,  %zmm8,  %zmm7
    vpternlogq  $0xD2, %zmm27, %zmm9,  %zmm8
    vpternlogq  $0xD2, %zmm28, %zmm27, %zmm9

    vmovdqa64   %zmm10, %zmm29
    vmovdqa64   %zmm11, %zmm30
    vpternlogq  $0xD2, %zmm12, %zmm11, %zmm10
    vpternlogq  $0xD2, %zmm13, %zmm12, %zmm11
    vpternlogq  $0xD2, %zmm14, %zmm13, %zmm12
    vpternlogq  $0xD2, %zmm29, %zmm14, %zmm13
    vpternlogq  $0xD2, %zmm30, %zmm29, %zmm14

    vmovdqa64   %zmm15, %zmm25
    vmovdqa64   %zmm16, %zmm26
    vpternlogq  $0xD2, %zmm17, %zmm16, %zmm15
    vpternlogq  $0xD2, %zmm18, %zmm17, %zmm16
    vpternlogq  $0xD2, %zmm19, %zmm18, %zmm17
    vpternlogq  $0xD2, %zmm25, %zmm19, %zmm18
    vpternlogq  $0xD2, %zmm26, %zmm25, %zmm19

    vmovdqa64   %zmm20, %zmm27
    vmovdqa64   %zmm21, %zmm28
    vpternlogq  $0xD2, %zmm22, %zmm21, %zmm20
    vpternlogq  $0xD2, %zmm23, %zmm22, %zmm21
    vpternlogq  $0xD2, %zmm24, %zmm23, %zmm22
    vpternlogq  $0xD2, %zmm27, %zmm24, %zmm23
    vpternlogq  $0xD2, %zmm28, %zmm27, %zmm24

    // Iota
    vpxorq      (\rc_reg){1to8}, %zmm0, %zmm0
    addq        $8, \rc_reg
    decl        \cnt_reg
    jnz         \label
.endm

// Extract 4 lanes (32 bytes) per state for all 8 states into out[0..7] + r8 + off.
// out_ptrs in %rsi, current block byte offset in %r8, scratch %r9.
.macro EXTRACT8_4LANES off, r0, r1, r2, r3
    vpunpcklqdq \r1, \r0, %zmm25    # [s0[0..1] | s2[0..1] | s4[0..1] | s6[0..1]]
    vpunpckhqdq \r1, \r0, %zmm26    # [s1[0..1] | s3[0..1] | s5[0..1] | s7[0..1]]
    vpunpcklqdq \r3, \r2, %zmm27    # [s0[2..3] | s2[2..3] | s4[2..3] | s6[2..3]]
    vpunpckhqdq \r3, \r2, %zmm28    # [s1[2..3] | s3[2..3] | s5[2..3] | s7[2..3]]

    movq 0(%rsi), %r9
    vmovdqu64     %xmm25, (\off)(%r9,%r8)
    vmovdqu64     %xmm27, (\off+16)(%r9,%r8)
    movq 8(%rsi), %r9
    vmovdqu64     %xmm26, (\off)(%r9,%r8)
    vmovdqu64     %xmm28, (\off+16)(%r9,%r8)
    movq 16(%rsi), %r9
    vextracti64x2 $1, %zmm25, (\off)(%r9,%r8)
    vextracti64x2 $1, %zmm27, (\off+16)(%r9,%r8)
    movq 24(%rsi), %r9
    vextracti64x2 $1, %zmm26, (\off)(%r9,%r8)
    vextracti64x2 $1, %zmm28, (\off+16)(%r9,%r8)
    movq 32(%rsi), %r9
    vextracti64x2 $2, %zmm25, (\off)(%r9,%r8)
    vextracti64x2 $2, %zmm27, (\off+16)(%r9,%r8)
    movq 40(%rsi), %r9
    vextracti64x2 $2, %zmm26, (\off)(%r9,%r8)
    vextracti64x2 $2, %zmm28, (\off+16)(%r9,%r8)
    movq 48(%rsi), %r9
    vextracti64x2 $3, %zmm25, (\off)(%r9,%r8)
    vextracti64x2 $3, %zmm27, (\off+16)(%r9,%r8)
    movq 56(%rsi), %r9
    vextracti64x2 $3, %zmm26, (\off)(%r9,%r8)
    vextracti64x2 $3, %zmm28, (\off+16)(%r9,%r8)
.endm

// ----------------------------------------------------------------------------
// void sha3_keccak8_f1600_squeezeblocks_avx512(
//     uint64_t state[25][8], uint8_t *out[8], size_t nblocks, const uint64_t rc[24]);
//
// RDI = state (64-byte aligned, native 25x8 interleaved)
// RSI = out[8]
// RDX = nblocks (each block is 168 bytes = 21 lanes, SHAKE128_RATE)
// RCX = rc[24]
// ----------------------------------------------------------------------------
.balign 32
.globl sha3_keccak8_f1600_squeezeblocks_avx512
#if !defined(__APPLE__)
.type sha3_keccak8_f1600_squeezeblocks_avx512, @function
#endif
sha3_keccak8_f1600_squeezeblocks_avx512:
.cfi_startproc
    _CET_ENDBR

    testq %rdx, %rdx
    jz .Lkeccak8_sq_ret

    // Load 25 interleaved lanes directly (zero transpose)
    vmovdqu64 0*64(%rdi),  %zmm0
    vmovdqu64 1*64(%rdi),  %zmm1
    vmovdqu64 2*64(%rdi),  %zmm2
    vmovdqu64 3*64(%rdi),  %zmm3
    vmovdqu64 4*64(%rdi),  %zmm4
    vmovdqu64 5*64(%rdi),  %zmm5
    vmovdqu64 6*64(%rdi),  %zmm6
    vmovdqu64 7*64(%rdi),  %zmm7
    vmovdqu64 8*64(%rdi),  %zmm8
    vmovdqu64 9*64(%rdi),  %zmm9
    vmovdqu64 10*64(%rdi), %zmm10
    vmovdqu64 11*64(%rdi), %zmm11
    vmovdqu64 12*64(%rdi), %zmm12
    vmovdqu64 13*64(%rdi), %zmm13
    vmovdqu64 14*64(%rdi), %zmm14
    vmovdqu64 15*64(%rdi), %zmm15
    vmovdqu64 16*64(%rdi), %zmm16
    vmovdqu64 17*64(%rdi), %zmm17
    vmovdqu64 18*64(%rdi), %zmm18
    vmovdqu64 19*64(%rdi), %zmm19
    vmovdqu64 20*64(%rdi), %zmm20
    vmovdqu64 21*64(%rdi), %zmm21
    vmovdqu64 22*64(%rdi), %zmm22
    vmovdqu64 23*64(%rdi), %zmm23
    vmovdqu64 24*64(%rdi), %zmm24

    movq %rcx, %r11            # save rc base
    xorl %r8d, %r8d            # output byte offset

.Lkeccak8_sq_block:
    movq %r11, %r10
    KECCAK8_AVX512_24ROUNDS %r10, %eax, .Lkeccak8_sq_round

    // Extract 160 bytes (lanes 0..19)
    EXTRACT8_4LANES   0, %zmm0,  %zmm1,  %zmm2,  %zmm3
    EXTRACT8_4LANES  32, %zmm4,  %zmm5,  %zmm6,  %zmm7
    EXTRACT8_4LANES  64, %zmm8,  %zmm9,  %zmm10, %zmm11
    EXTRACT8_4LANES  96, %zmm12, %zmm13, %zmm14, %zmm15
    EXTRACT8_4LANES 128, %zmm16, %zmm17, %zmm18, %zmm19

    // Extract lane 20 (bytes 160..167)
    movq 0(%rsi), %r9
    vmovq         %xmm20, 160(%r9,%r8)
    movq 8(%rsi), %r9
    vpextrq       $1, %xmm20, 160(%r9,%r8)
    vextracti64x2 $1, %zmm20, %xmm25
    movq 16(%rsi), %r9
    vmovq         %xmm25, 160(%r9,%r8)
    movq 24(%rsi), %r9
    vpextrq       $1, %xmm25, 160(%r9,%r8)
    vextracti64x2 $2, %zmm20, %xmm25
    movq 32(%rsi), %r9
    vmovq         %xmm25, 160(%r9,%r8)
    movq 40(%rsi), %r9
    vpextrq       $1, %xmm25, 160(%r9,%r8)
    vextracti64x2 $3, %zmm20, %xmm25
    movq 48(%rsi), %r9
    vmovq         %xmm25, 160(%r9,%r8)
    movq 56(%rsi), %r9
    vpextrq       $1, %xmm25, 160(%r9,%r8)

    addq $168, %r8
    decq %rdx
    jnz .Lkeccak8_sq_block

    // Store 25 interleaved lanes back
    vmovdqu64 %zmm0,  0*64(%rdi)
    vmovdqu64 %zmm1,  1*64(%rdi)
    vmovdqu64 %zmm2,  2*64(%rdi)
    vmovdqu64 %zmm3,  3*64(%rdi)
    vmovdqu64 %zmm4,  4*64(%rdi)
    vmovdqu64 %zmm5,  5*64(%rdi)
    vmovdqu64 %zmm6,  6*64(%rdi)
    vmovdqu64 %zmm7,  7*64(%rdi)
    vmovdqu64 %zmm8,  8*64(%rdi)
    vmovdqu64 %zmm9,  9*64(%rdi)
    vmovdqu64 %zmm10, 10*64(%rdi)
    vmovdqu64 %zmm11, 11*64(%rdi)
    vmovdqu64 %zmm12, 12*64(%rdi)
    vmovdqu64 %zmm13, 13*64(%rdi)
    vmovdqu64 %zmm14, 14*64(%rdi)
    vmovdqu64 %zmm15, 15*64(%rdi)
    vmovdqu64 %zmm16, 16*64(%rdi)
    vmovdqu64 %zmm17, 17*64(%rdi)
    vmovdqu64 %zmm18, 18*64(%rdi)
    vmovdqu64 %zmm19, 19*64(%rdi)
    vmovdqu64 %zmm20, 20*64(%rdi)
    vmovdqu64 %zmm21, 21*64(%rdi)
    vmovdqu64 %zmm22, 22*64(%rdi)
    vmovdqu64 %zmm23, 23*64(%rdi)
    vmovdqu64 %zmm24, 24*64(%rdi)

    vzeroupper
.Lkeccak8_sq_ret:
    ret
.cfi_endproc
#if !defined(__APPLE__)
.size sha3_keccak8_f1600_squeezeblocks_avx512, .-sha3_keccak8_f1600_squeezeblocks_avx512
#endif

// ----------------------------------------------------------------------------
// void sha3_keccak8_f1600_squeeze128_avx512(
//     uint64_t state[25][8], uint8_t *out[8], const uint64_t rc[24]);
//
// One-shot SHAKE256 x8 for 128-byte outputs (eta=2 CBD noise sampling):
// Loads state[0..24], runs 24 rounds, extracts lanes 0..15 (128 bytes) to
// out[0..7], does NOT write state back.
//
// RDI = state, RSI = out[8], RDX = rc[24]
// ----------------------------------------------------------------------------
.balign 32
.globl sha3_keccak8_f1600_squeeze128_avx512
#if !defined(__APPLE__)
.type sha3_keccak8_f1600_squeeze128_avx512, @function
#endif
sha3_keccak8_f1600_squeeze128_avx512:
.cfi_startproc
    _CET_ENDBR

    vmovdqu64 0*64(%rdi),  %zmm0
    vmovdqu64 1*64(%rdi),  %zmm1
    vmovdqu64 2*64(%rdi),  %zmm2
    vmovdqu64 3*64(%rdi),  %zmm3
    vmovdqu64 4*64(%rdi),  %zmm4
    vmovdqu64 5*64(%rdi),  %zmm5
    vmovdqu64 6*64(%rdi),  %zmm6
    vmovdqu64 7*64(%rdi),  %zmm7
    vmovdqu64 8*64(%rdi),  %zmm8
    vmovdqu64 9*64(%rdi),  %zmm9
    vmovdqu64 10*64(%rdi), %zmm10
    vmovdqu64 11*64(%rdi), %zmm11
    vmovdqu64 12*64(%rdi), %zmm12
    vmovdqu64 13*64(%rdi), %zmm13
    vmovdqu64 14*64(%rdi), %zmm14
    vmovdqu64 15*64(%rdi), %zmm15
    vmovdqu64 16*64(%rdi), %zmm16
    vmovdqu64 17*64(%rdi), %zmm17
    vmovdqu64 18*64(%rdi), %zmm18
    vmovdqu64 19*64(%rdi), %zmm19
    vmovdqu64 20*64(%rdi), %zmm20
    vmovdqu64 21*64(%rdi), %zmm21
    vmovdqu64 22*64(%rdi), %zmm22
    vmovdqu64 23*64(%rdi), %zmm23
    vmovdqu64 24*64(%rdi), %zmm24

    movq %rdx, %r10
    KECCAK8_AVX512_24ROUNDS %r10, %eax, .Lkeccak8_128_round

    xorl %r8d, %r8d
    EXTRACT8_4LANES  0, %zmm0,  %zmm1,  %zmm2,  %zmm3
    EXTRACT8_4LANES 32, %zmm4,  %zmm5,  %zmm6,  %zmm7
    EXTRACT8_4LANES 64, %zmm8,  %zmm9,  %zmm10, %zmm11
    EXTRACT8_4LANES 96, %zmm12, %zmm13, %zmm14, %zmm15

    vzeroupper
    ret
.cfi_endproc
#if !defined(__APPLE__)
.size sha3_keccak8_f1600_squeeze128_avx512, .-sha3_keccak8_f1600_squeeze128_avx512
#endif

#if defined(__ELF__)
.section .note.GNU-stack,"",%progbits
#endif

#endif // __x86_64__ && !OPENSSL_NO_ASM && !MY_ASSEMBLER_IS_TOO_OLD_FOR_512AVX
