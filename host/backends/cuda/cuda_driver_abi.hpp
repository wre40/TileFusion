#pragma once

import std;

namespace tilefusion::host::detail::cuda_abi {

// Self-contained stable CUDA Driver C ABI types and constants (zero CUDA SDK header dependency).
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = std::uint64_t;
struct CUuuid { unsigned char bytes[16]; };

struct CUctx_st;
struct CUmod_st;
struct CUfunc_st;
struct CUstream_st;
struct CUevent_st;
struct CUgraph_st;
struct CUgraphExec_st;

using CUcontext = CUctx_st*;
using CUmodule = CUmod_st*;
using CUfunction = CUfunc_st*;
using CUstream = CUstream_st*;
using CUevent = CUevent_st*;
using CUgraph = CUgraph_st*;
using CUgraphExec = CUgraphExec_st*;

inline constexpr CUresult CUDA_SUCCESS = 0;
inline constexpr CUresult CUDA_ERROR_NO_DEVICE = 100;
inline constexpr CUresult CUDA_ERROR_NOT_READY = 600;

inline constexpr unsigned int CU_STREAM_NON_BLOCKING = 0x1;
inline constexpr unsigned int CU_EVENT_DISABLE_TIMING = 0x2;
inline constexpr int CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1;

inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = 2;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X = 5;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y = 6;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z = 7;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8;
inline constexpr int CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 12;
inline constexpr int CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13;
inline constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;
inline constexpr int CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36;
inline constexpr int CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37;
inline constexpr int CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39;
inline constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
inline constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR = 82;
inline constexpr int CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO = 87;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97;
inline constexpr int CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR = 106;

inline constexpr int CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0;
inline constexpr int CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1;
inline constexpr int CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;


#if defined(_WIN32)
#define TF_CUDA_CALL __stdcall
#else
#define TF_CUDA_CALL
#endif

struct DriverDispatch {
  CUresult(TF_CUDA_CALL* cuInit)(unsigned int Flags) = nullptr;
  CUresult(TF_CUDA_CALL* cuDriverGetVersion)(int* version) = nullptr;
  CUresult(TF_CUDA_CALL* cuDeviceGetCount)(int* count) = nullptr;
  CUresult(TF_CUDA_CALL* cuDeviceGet)(CUdevice* device, int ordinal) = nullptr;
  CUresult(TF_CUDA_CALL* cuDeviceGetName)(char* name, int len, CUdevice dev) = nullptr;
  CUresult(TF_CUDA_CALL* cuDeviceGetUuid_v2)(CUuuid* uuid, CUdevice dev) = nullptr;
  CUresult(TF_CUDA_CALL* cuDeviceGetAttribute)(int* pi, int attrib, CUdevice dev) = nullptr;
  CUresult(TF_CUDA_CALL* cuDevicePrimaryCtxRetain)(CUcontext* pctx, CUdevice dev) = nullptr;
  CUresult(TF_CUDA_CALL* cuDevicePrimaryCtxRelease_v2)(CUdevice dev) = nullptr;
  CUresult(TF_CUDA_CALL* cuCtxSetCurrent)(CUcontext ctx) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemGetInfo_v2)(std::size_t* available, std::size_t* total) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemAlloc_v2)(CUdeviceptr* dptr, std::size_t bytesize) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemFree_v2)(CUdeviceptr dptr) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemcpyHtoDAsync_v2)(CUdeviceptr dstDevice,
                                               const void* srcHost,
                                               std::size_t ByteCount,
                                               CUstream hStream) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemcpyDtoHAsync_v2)(void* dstHost,
                                               CUdeviceptr srcDevice,
                                               std::size_t ByteCount,
                                               CUstream hStream) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemcpyDtoDAsync_v2)(CUdeviceptr dstDevice,
                                               CUdeviceptr srcDevice,
                                               std::size_t ByteCount,
                                               CUstream hStream) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemsetD8_v2)(CUdeviceptr dstDevice,
                                        unsigned char uc,
                                        std::size_t N) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemsetD8Async)(CUdeviceptr dstDevice,
                                          unsigned char uc,
                                          std::size_t N,
                                          CUstream hStream) = nullptr;
  CUresult(TF_CUDA_CALL* cuStreamCreate)(CUstream* phStream, unsigned int Flags) = nullptr;
  CUresult(TF_CUDA_CALL* cuStreamDestroy_v2)(CUstream hStream) = nullptr;
  CUresult(TF_CUDA_CALL* cuStreamSynchronize)(CUstream hStream) = nullptr;
  CUresult(TF_CUDA_CALL* cuEventCreate)(CUevent* phEvent, unsigned int Flags) = nullptr;
  CUresult(TF_CUDA_CALL* cuEventDestroy_v2)(CUevent hEvent) = nullptr;
  CUresult(TF_CUDA_CALL* cuEventRecord)(CUevent hEvent, CUstream hStream) = nullptr;
  CUresult(TF_CUDA_CALL* cuEventQuery)(CUevent hEvent) = nullptr;
  CUresult(TF_CUDA_CALL* cuEventElapsedTime)(float* pMilliseconds,
                                             CUevent hStart,
                                             CUevent hEnd) = nullptr;
  CUresult(TF_CUDA_CALL* cuModuleLoadDataEx)(CUmodule* module,
                                             const void* image,
                                             unsigned int numOptions,
                                             int* options,
                                             void** optionValues) = nullptr;
  CUresult(TF_CUDA_CALL* cuModuleUnload)(CUmodule hmod) = nullptr;
  CUresult(TF_CUDA_CALL* cuModuleGetFunction)(CUfunction* hfunc,
                                              CUmodule hmod,
                                              const char* name) = nullptr;
  CUresult(TF_CUDA_CALL* cuFuncGetAttribute)(int* value, int attrib, CUfunction hfunc) = nullptr;
  CUresult(TF_CUDA_CALL* cuFuncSetAttribute)(CUfunction hfunc, int attrib, int value) = nullptr;
  CUresult(TF_CUDA_CALL* cuLaunchKernel)(CUfunction f,
                                         unsigned int gridDimX,
                                         unsigned int gridDimY,
                                         unsigned int gridDimZ,
                                         unsigned int blockDimX,
                                         unsigned int blockDimY,
                                         unsigned int blockDimZ,
                                         unsigned int sharedMemBytes,
                                         CUstream hStream,
                                         void** kernelParams,
                                         void** extra) = nullptr;
  CUresult(TF_CUDA_CALL* cuGetErrorString)(CUresult error, const char** pStr) = nullptr;
  CUresult(TF_CUDA_CALL* cuStreamBeginCapture_v2)(CUstream hStream, int mode) = nullptr;
  CUresult(TF_CUDA_CALL* cuStreamEndCapture)(CUstream hStream, CUgraph* phGraph) = nullptr;
  CUresult(TF_CUDA_CALL* cuGraphInstantiateWithFlags)(CUgraphExec* phGraphExec,
                                                      CUgraph hGraph,
                                                      unsigned long long flags) = nullptr;
  CUresult(TF_CUDA_CALL* cuGraphLaunch)(CUgraphExec hGraphExec, CUstream hStream) = nullptr;
  CUresult(TF_CUDA_CALL* cuGraphExecDestroy)(CUgraphExec hGraphExec) = nullptr;
  CUresult(TF_CUDA_CALL* cuGraphDestroy)(CUgraph hGraph) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemHostAlloc)(void** pp,
                                         std::size_t bytesize,
                                         unsigned int Flags) = nullptr;
  CUresult(TF_CUDA_CALL* cuMemFreeHost)(void* p) = nullptr;
  CUresult(TF_CUDA_CALL* cuStreamWaitEvent)(CUstream hStream,
                                            CUevent hEvent,
                                            unsigned int Flags) = nullptr;
};

#undef TF_CUDA_CALL

}  // namespace tilefusion::host::detail::cuda_abi
