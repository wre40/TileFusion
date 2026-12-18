/* ttn: Triton 3.9.0 TTIR text -> NVPTX assembly, as a plain C library.
 *
 * Reproduces the NVIDIA backend pipeline of triton/backends/nvidia/compiler.py
 * (make_ttir, make_ttgir, make_llir, make_ptx). Producing a cubin from the PTX
 * (ptxas or the driver JIT) is the caller's job.
 *
 * Compilations are serialized internally: LLVM command line options are
 * process-wide state.
 */
#ifndef TTN_H
#define TTN_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(TTN_BUILDING)
#define TTN_API __declspec(dllexport)
#elif defined(_WIN32) && !defined(TTN_STATIC)
#define TTN_API __declspec(dllimport)
#elif defined(__GNUC__) && defined(TTN_BUILDING)
#define TTN_API __attribute__((visibility("default")))
#else
#define TTN_API
#endif

typedef struct ttn_options {
  int capability;       /* e.g. 89 for sm_89 */
  int ptx_version;      /* e.g. 88 for ".version 8.8"; required, no ptxas probing */
  int num_warps;        /* power of two; Triton's default is 4 */
  int num_ctas;         /* 1 unless capability >= 90 */
  int num_stages;       /* Triton's default is 3 */
  int enable_fp_fusion; /* 0 keeps separate multiply/add; 1 lets LLVM form FMA */
  int maxnreg;          /* 0 = unset */
  int line_info;        /* 1 matches Triton's default (DI scopes); 0 strips them */
  int run_ttir_passes;  /* 1 = run make_ttir like the Python frontend does;
                           0 = start at make_ttgir like triton.compile("x.ttir") */
  const char *libdevice_path; /* libdevice.10.bc; NULL fails modules that need it */
  const char *source_name;    /* file name for TTIR locations without one; NULL = "-" */
} ttn_options;

/* Fills Triton's defaults; the caller still sets capability and ptx_version. */
TTN_API void ttn_default_options(ttn_options *options);

typedef struct ttn_result {
  char *ptx;          /* NUL-terminated PTX text */
  size_t ptx_size;    /* excluding the NUL */
  char *kernel_name;  /* the single .visible .entry */
  int num_warps;      /* after warp specialization; launch block = 32 * num_warps */
  int shared;         /* dynamic shared memory bytes */
  int tmem_size;
  int global_scratch_size, global_scratch_align;
  int profile_scratch_size, profile_scratch_align;
  char *error;        /* set on failure, with MLIR/LLVM diagnostics */
} ttn_result;

/* Returns 0 on success. Always call ttn_result_free afterwards. */
TTN_API int ttn_compile(const char *ttir, size_t ttir_size, const ttn_options *options,
                        ttn_result *result);
TTN_API void ttn_result_free(ttn_result *result);

/* "3.9.0" */
TTN_API const char *ttn_triton_version(void);

#ifdef __cplusplus
}
#endif

#endif /* TTN_H */
