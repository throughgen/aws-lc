/*
 * Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0 OR ISC
 */

/*
 * Name:        mlkem_rej_uniform_avx512_asm
 *
 * Description: AVX-512VL + AVX-512BW + AVX-512VBMI2 rejection sampling.
 *              Processes 24 input bytes (16 candidate 12-bit coefficients) per
 *              iteration using vpcompressw, writing directly to |r| with zero
 *              lookup table and zero pextq.
 *
 * Arguments:   - int16_t *r:          output buffer (256 x int16_t = 512 bytes)
 *              - const uint8_t *buf:  input buffer of uniform random bytes
 *              - unsigned buflen:     length of input buffer (must be multiple of 24)
 *
 * Returns number of sampled 16-bit integers (at most 256).
 */

#include "_internal_s2n_bignum_x86_att.h"

#if !defined(MY_ASSEMBLER_IS_TOO_OLD_FOR_512AVX)

.text
.balign 32
        S2N_BN_SYM_VISIBILITY_DIRECTIVE(mlkem_rej_uniform_avx512_asm)
        S2N_BN_SYM_PRIVACY_DIRECTIVE(mlkem_rej_uniform_avx512_asm)
S2N_BN_SYMBOL(mlkem_rej_uniform_avx512_asm):
        .cfi_startproc
        _CET_ENDBR

        xorl %eax, %eax                # ctr = 0
        testq %rdx, %rdx
        je .Lrej512_end

        vbroadcasti128 .Lrej512_q(%rip), %ymm0
        vbroadcasti128 .Lrej512_shuf(%rip), %ymm4
        vbroadcasti128 .Lrej512_mask(%rip), %ymm5
        movl $0xaaaa, %ecx
        kmovw %ecx, %k2                # odd-word blend mask
        xorl %r8d, %r8d                # pos = 0

.balign 16
.Lrej512_loop:
        // Load 24 bytes [pos..pos+23] strictly in-bounds:
        //   low  128-bit lane: bytes [pos..pos+11] (16B load ok since pos+24 <= buflen)
        //   high 128-bit lane: bytes [pos+12..pos+23] (8B + 4B load)
        vmovdqu (%rsi,%r8), %xmm2
        vmovq 12(%rsi,%r8), %xmm3
        vpinsrd $2, 20(%rsi,%r8), %xmm3, %xmm3
        vinserti128 $1, %xmm3, %ymm2, %ymm2

        vpshufb %ymm4, %ymm2, %ymm2
        vpsrlw $4, %ymm2, %ymm3
        vpblendmw %ymm3, %ymm2, %ymm2{%k2}
        vpandd %ymm5, %ymm2, %ymm2

        // k1[i] = (3329 > val[i])
        vpcmpgtw %ymm2, %ymm0, %k1
        kmovw %k1, %r10d
        popcntl %r10d, %r10d
        leaq (%rax,%r10), %r11
        cmpq $256, %r11
        ja .Lrej512_tail

        vpcompressw %ymm2, (%rdi,%rax,2){%k1}
        movq %r11, %rax
        cmpq $256, %rax
        je .Lrej512_done

        addq $24, %r8
        cmpq %rdx, %r8
        jb .Lrej512_loop
        jmp .Lrej512_done

.Lrej512_tail:
        // ctr < 256 < ctr + popcnt(k1): compress to 32-byte stack temp and
        // copy the remaining (256 - ctr) int16_t elements.
        subq $32, %rsp
        .cfi_adjust_cfa_offset 32
        vpcompressw %ymm2, (%rsp){%k1}
        movl $256, %ecx
        subl %eax, %ecx                # remaining int16_t count (1..15)
        leaq (%rdi,%rax,2), %rdi
        movq %rsp, %rsi
        rep movsw
        movl $256, %eax
        addq $32, %rsp
        .cfi_adjust_cfa_offset -32

.Lrej512_done:
        vzeroupper
.Lrej512_end:
        ret
        .cfi_endproc

S2N_BN_SIZE_DIRECTIVE(mlkem_rej_uniform_avx512_asm)

.section .rodata
.balign 16
.Lrej512_q:
        .word 3329, 3329, 3329, 3329, 3329, 3329, 3329, 3329
.Lrej512_mask:
        .word 0x0fff, 0x0fff, 0x0fff, 0x0fff, 0x0fff, 0x0fff, 0x0fff, 0x0fff
.Lrej512_shuf:
        .byte 0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11

#if defined(__ELF__)
.section .note.GNU-stack,"",%progbits
#endif

#endif /* !MY_ASSEMBLER_IS_TOO_OLD_FOR_512AVX */
