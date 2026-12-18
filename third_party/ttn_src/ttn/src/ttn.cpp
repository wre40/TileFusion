// TTIR -> PTX, following triton/backends/nvidia/compiler.py of Triton 3.9.0.
// Pass construction mirrors python/src/passes.cc, third_party/nvidia/triton_nvidia.cc
// and python/src/llvm.cc so that the same TTIR yields the same PTX, while avoiding
// PassBuilder/PassRegistry.def bloat, legacy pass bulk registration, LLVM IR text
// round-trips, and global compilation locks.
#include "ttn.h"

#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"

#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Gluon/IR/Dialect.h"
#include "triton/Dialect/Gluon/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"
#include "triton/Target/LLVMIR/Passes.h"

#include "Dialect/NVGPU/IR/Dialect.h"
#include "Dialect/NVWS/IR/Dialect.h"
#include "NVGPUToLLVM/Passes.h"
#include "TritonNVIDIAGPUToLLVM/Passes.h"
#include "lib/TritonNVIDIAGPUToLLVM/TargetInfo.h"
#include "nvidia/hopper/include/Transforms/Passes.h"

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/BlockFrequencyInfo.h"
#include "llvm/Analysis/BranchProbabilityInfo.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/CallGraph.h"
#include "llvm/Analysis/CycleAnalysis.h"
#include "llvm/Analysis/DDG.h"
#include "llvm/Analysis/DemandedBits.h"
#include "llvm/Analysis/DependenceAnalysis.h"
#include "llvm/Analysis/DominanceFrontier.h"
#include "llvm/Analysis/EphemeralValuesCache.h"
#include "llvm/Analysis/FunctionPropertiesAnalysis.h"
#include "llvm/Analysis/GlobalsModRef.h"
#include "llvm/Analysis/IVUsers.h"
#include "llvm/Analysis/InlineAdvisor.h"
#include "llvm/Analysis/InlineCost.h"
#include "llvm/Analysis/LastRunTrackingAnalysis.h"
#include "llvm/Analysis/LazyCallGraph.h"
#include "llvm/Analysis/LazyValueInfo.h"
#include "llvm/CodeGen/LibcallLoweringInfo.h"
#include "llvm/Analysis/LoopAccessAnalysis.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryDependenceAnalysis.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/Analysis/PhiValues.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/ProfileSummaryInfo.h"
#include "llvm/Analysis/RegionInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionAliasAnalysis.h"
#include "llvm/Analysis/ScopedNoAliasAA.h"
#include "llvm/Analysis/StackSafetyAnalysis.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/TypeBasedAliasAnalysis.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassInstrumentation.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/RuntimeLibcalls.h"
#include "llvm/InitializePasses.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/PassRegistry.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/AggressiveInstCombine/AggressiveInstCombine.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/IPO/ArgumentPromotion.h"
#include "llvm/Transforms/IPO/CalledValuePropagation.h"
#include "llvm/Transforms/IPO/ConstantMerge.h"
#include "llvm/Transforms/IPO/DeadArgumentElimination.h"
#include "llvm/Transforms/IPO/ElimAvailExtern.h"
#include "llvm/Transforms/IPO/FunctionAttrs.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/IPO/GlobalOpt.h"
#include "llvm/Transforms/IPO/InferFunctionAttrs.h"
#include "llvm/Transforms/IPO/Inliner.h"
#include "llvm/Transforms/IPO/SCCP.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/ADCE.h"
#include "llvm/Transforms/Scalar/AlignmentFromAssumptions.h"
#include "llvm/Transforms/Scalar/BDCE.h"
#include "llvm/Transforms/Scalar/CallSiteSplitting.h"
#include "llvm/Transforms/Scalar/ConstraintElimination.h"
#include "llvm/Transforms/Scalar/CorrelatedValuePropagation.h"
#include "llvm/Transforms/Scalar/DFAJumpThreading.h"
#include "llvm/Transforms/Scalar/DeadStoreElimination.h"
#include "llvm/Transforms/Scalar/DivRemPairs.h"
#include "llvm/Transforms/Scalar/DropUnnecessaryAssumes.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/Float2Int.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/IndVarSimplify.h"
#include "llvm/Transforms/Scalar/InferAlignment.h"
#include "llvm/Transforms/Scalar/InstSimplifyPass.h"
#include "llvm/Transforms/Scalar/JumpTableToSwitch.h"
#include "llvm/Transforms/Scalar/JumpThreading.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopDeletion.h"
#include "llvm/Transforms/Scalar/LoopDistribute.h"
#include "llvm/Transforms/Scalar/LoopIdiomRecognize.h"
#include "llvm/Transforms/Scalar/LoopInstSimplify.h"
#include "llvm/Transforms/Scalar/LoopLoadElimination.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Scalar/LoopSimplifyCFG.h"
#include "llvm/Transforms/Scalar/LoopSink.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Scalar/LowerConstantIntrinsics.h"
#include "llvm/Transforms/Scalar/LowerExpectIntrinsic.h"
#include "llvm/Transforms/Scalar/MemCpyOptimizer.h"
#include "llvm/Transforms/Scalar/MergedLoadStoreMotion.h"
#include "llvm/Transforms/Scalar/Reassociate.h"
#include "llvm/Transforms/Scalar/SCCP.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/SimpleLoopUnswitch.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Scalar/SpeculativeExecution.h"
#include "llvm/Transforms/Scalar/TailRecursionElimination.h"
#include "llvm/Transforms/Scalar/WarnMissedTransforms.h"
#include "llvm/Transforms/Utils/Mem2Reg.h"
#include "llvm/Transforms/Utils/MoveAutoInit.h"
#include "llvm/Transforms/Utils/RelLookupTableConverter.h"
#include "llvm/Transforms/Utils/SimplifyCFGOptions.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"
#include "llvm/Transforms/Vectorize/SLPVectorizer.h"
#include "llvm/Transforms/Vectorize/VectorCombine.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llvm {
// Defined in triton/lib/Target/LLVMIR/LLVMIRBreakPhiStruct.cpp.
struct BreakStructPhiNodesPass : OptionalPassInfoMixin<BreakStructPhiNodesPass> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
  static StringRef name() { return "BreakStructPhiNodesPass"; }
};
}  // namespace llvm

namespace {

constexpr const char *kTriple = "nvptx64-nvidia-cuda";

std::string smArch(int capability) {
  return "sm_" + std::to_string(capability) + (capability >= 90 ? "a" : "");
}

std::string features(int ptxVersion) {
  return "+ptx" + std::to_string(std::min(90, ptxVersion));
}

std::optional<int> intAttr(mlir::ModuleOp mod, llvm::StringRef name) {
  if (auto attr = mod->getAttrOfType<mlir::IntegerAttr>(name)) return attr.getInt();
  return std::nullopt;
}

char *dup(const std::string &s) {
  auto *out = static_cast<char *>(std::malloc(s.size() + 1));
  if (out) std::memcpy(out, s.c_str(), s.size() + 1);
  return out;
}

void loadDialects(mlir::MLIRContext &context) {
  using namespace mlir;
  DialectRegistry registry;
  registry.insert<triton::TritonDialect, triton::gpu::TritonGPUDialect,
                  triton::instrument::TritonInstrumentDialect,
                  triton::nvidia_gpu::TritonNvidiaGPUDialect, math::MathDialect,
                  arith::ArithDialect, scf::SCFDialect, gpu::GPUDialect,
                  cf::ControlFlowDialect, LLVM::LLVMDialect, ub::UBDialect,
                  triton::gluon::GluonDialect>();
  LLVM::registerInlinerInterface(registry);
  registerBuiltinDialectTranslation(registry);
  registerLLVMDialectTranslation(registry);
  registry.insert<triton::nvgpu::NVGPUDialect, triton::nvws::NVWSDialect>();
  registerNVVMDialectTranslation(registry);
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
}

// Reuse an MLIRContext per thread to avoid re-registering 14 dialects on every call,
// recycling periodically to bound uniqued attribute/type storage.
mlir::MLIRContext &threadMlirContext() {
  struct Slot {
    std::unique_ptr<mlir::MLIRContext> ctx;
    unsigned uses = 0;
  };
  thread_local Slot slot;
  if (!slot.ctx || slot.uses >= 64) {
    slot.ctx = std::make_unique<mlir::MLIRContext>(mlir::MLIRContext::Threading::DISABLED);
    loadDialects(*slot.ctx);
    slot.uses = 0;
  }
  ++slot.uses;
  return *slot.ctx;
}

mlir::LogicalResult makeTtir(mlir::ModuleOp mod, const ttn_options &opt) {
  using namespace mlir;
  using namespace mlir::triton;
  PassManager pm(mod.getContext());
  pm.enableVerifier(false);
  pm.addPass(createInlinerPass());
  if (opt.capability / 10 < 9) pm.addPass(createTritonRewriteTensorDescriptorToPointer());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createTritonCombineOps());
  pm.addPass(createTritonReorderBroadcast());
  pm.addPass(createCSEPass());
  pm.addPass(createSymbolDCEPass());
  pm.addPass(createTritonLoopUnroll());
  return pm.run(mod);
}

mlir::LogicalResult makeTtgir(mlir::ModuleOp mod, const ttn_options &opt) {
  using namespace mlir;
  using namespace mlir::triton;
  using namespace mlir::triton::gpu;
  namespace ttng = mlir::triton::nvidia_gpu;
  const int cap = opt.capability;
  if (opt.maxnreg > 0)
    mod->setAttr("ttg.maxnreg", Builder(mod.getContext()).getI32IntegerAttr(opt.maxnreg));

  PassManager pm(mod.getContext());
  pm.enableVerifier(false);
  const bool emuTF32 = cap / 10 >= 8;
  pm.addPass(createConvertTritonToTritonGPU(
      {"cuda:" + std::to_string(cap), opt.num_warps, 32, opt.num_ctas}));
  pm.addPass(createTritonGPUCoalesce());
  pm.addPass(createTritonGPUF32DotTC({emuTF32}));
  pm.addPass(ttng::createTritonNvidiaGPUAssignCGALayoutsPass());
  pm.addPass(createTritonGPURemoveLayoutConversions());
  pm.addPass(ttng::createTritonNvidiaGPUOptimizeCTALocalityPass());
  pm.addPass(createTritonGPURemoveLayoutConversions());
  pm.addPass(createTritonGPUOptimizeThreadLocality());
  pm.addPass(createTritonGPUAccelerateMatmul());
  pm.addPass(ttng::createTritonNvidiaGPUCheckMatmulTwoCTAPass());
  pm.addPass(createTritonGPURemoveLayoutConversions());
  pm.addPass(createTritonGPUOptimizeDotOperands({cap >= 80}));
  pm.addPass(ttng::createTritonNvidiaGPUOptimizeDescriptorEncodingPass());
  pm.addPass(createTritonLoopAwareCSE());
  if (cap / 10 == 8 || cap / 10 == 9) {
    pm.addPass(createTritonGPUFuseNestedLoops());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createTritonLoopInvariantCodeMotion());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createTritonGPUCombineTensorSelectAndIf());
    pm.addPass(mlir::createNVGPUWarpSpecialization({opt.num_stages, false}));
    pm.addPass(createTritonGPUAssignLatencies({opt.num_stages}));
    pm.addPass(createTritonGPUScheduleLoops());
    pm.addPass(createTritonGPUPipeline({opt.num_stages, false}));
  } else if (cap / 10 >= 10) {
    pm.addPass(createTritonGPUFuseNestedLoops());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createTritonLoopInvariantCodeMotion());
    pm.addPass(createTritonGPUOptimizeAccumulatorInit());
    pm.addPass(createTritonGPUHoistTMEMAlloc({false}));
    pm.addPass(ttng::createTritonNvidiaGPUPromoteLHSToTMemPass());
    pm.addPass(createTritonGPUAssignLatencies({opt.num_stages}));
    pm.addPass(createTritonGPUScheduleLoops());
    pm.addPass(createTritonGPUAutomaticWarpSpecialization({opt.num_stages}));
    pm.addPass(createTritonGPUPipeline({opt.num_stages, false}));
    pm.addPass(createTritonGPUOptimizePartitionWarps());
    pm.addPass(createTritonGPUCombineTensorSelectAndIf());
    pm.addPass(createTritonGPUHoistTMEMAlloc({true}));
    pm.addPass(ttng::createTritonNvidiaGPURemoveTMEMTokensPass());
  } else {
    pm.addPass(createTritonLoopInvariantCodeMotion());
  }
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createTritonLoopAwareCSE());
  if (cap / 10 == 8) pm.addPass(createTritonGPUPrefetch());
  pm.addPass(createTritonGPUOptimizeDotOperands({cap >= 80}));
  pm.addPass(createTritonGPUCoalesceAsyncCopy());
  pm.addPass(ttng::createTritonNvidiaGPUOptimizeTMemLayoutsPass());
  pm.addPass(ttng::createTritonNvidiaGPUFuseTMEMLoadReducePass());
  if (cap / 10 >= 9) pm.addPass(ttng::createTritonNvidiaGPUTMALoweringPass());
  if (cap / 10 >= 10) pm.addPass(ttng::createTritonNvidiaGPULowerCLCPass());
  pm.addPass(createTritonGPURemoveLayoutConversions());
  pm.addPass(ttng::createTritonNvidiaGPUInterleaveTMemPass());
  pm.addPass(createTritonGPUReduceDataDuplication());
  pm.addPass(createTritonGPUReorderInstructions());
  pm.addPass(createTritonLoopAwareCSE());
  pm.addPass(createSymbolDCEPass());
  {
    ttng::TritonGPUFenceInsertionOptions o;
    o.computeCapability = cap;
    pm.addPass(ttng::createTritonGPUFenceInsertion(o));
  }
  pm.addPass(ttng::createTritonNvidiaGPUMMALoweringPass());
  {
    ttng::TritonNvidiaGPUHoistMBarrierLifecyclePassOptions o;
    o.computeCapability = cap;
    pm.addPass(ttng::createTritonNvidiaGPUHoistMBarrierLifecyclePass(o));
  }
  pm.addPass(createSCCPPass());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  return pm.run(mod);
}

mlir::LogicalResult makeLlirMlir(mlir::ModuleOp mod, const ttn_options &opt) {
  using namespace mlir;
  using namespace mlir::triton;
  using namespace mlir::triton::gpu;
  namespace ttng = mlir::triton::nvidia_gpu;
  namespace gluon = mlir::triton::gluon;
  const int cap = opt.capability, ptx = opt.ptx_version;
  PassManager pm(mod.getContext());
  pm.enableVerifier(false);
  pm.addPass(createTritonGPUCombineTensorSelectAndIf());
  pm.addPass(createTritonGPUAllocateWarpGroups({false}));
  pm.addPass(createSCFToControlFlowPass());
  pm.addPass(gluon::createGluonInline());
  pm.addPass(createAllocateSharedMemoryNvPass(cap, ptx));
  pm.addPass(ttng::createTritonTensorMemoryAllocationPass());
  {
    ttng::TritonGPUProxyFenceInsertionOptions o;
    o.computeCapability = cap;
    pm.addPass(ttng::createTritonGPUProxyFenceInsertion(o));
  }
  pm.addPass(ttng::createTritonNvidiaGPUTMemBarrierInsertionPass());
  pm.addPass(createTritonNvidiaGPUMembar({cap, ptx}));
  pm.addPass(ttng::createTritonNvidiaGPUTMemWaitInsertionPass());
  pm.addPass(ttng::createTritonNvidiaGPUClusterBarrierMbarAllocatorPass());
  pm.addPass(createTritonGPUGlobalScratchAllocationPass());
  pm.addPass(createConvertTritonGPUToLLVMPass(cap, ptx));
  {
    InitializeWSClusterBarriersOptions o;
    o.computeCapability = cap;
    o.ptxVersion = ptx;
    pm.addPass(createInitializeWSClusterBarriers(o));
  }
  pm.addNestedPass<LLVM::LLVMFuncOp>(createCanonicalizeLLVMIR());
  pm.addPass(createCSEPass());
  pm.addPass(createConvertWarpSpecializeToLLVM());
  pm.addPass(createConvertNVGPUToLLVM());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  pm.addPass(createSymbolDCEPass());
  pm.addPass(createConvertNVVMToLLVMPass());
  if (opt.line_info) pm.addPass(mlir::createLLVMDIScope());
  return pm.run(mod);
}

bool hasExternDeps(llvm::Module &mod) {
  for (const auto &g : mod.globals())
    if (g.hasExternalLinkage() && g.getName() != "global_smem") return true;
  for (const auto &f : mod)
    if (f.hasExternalLinkage() && !f.hasExactDefinition() && !f.isIntrinsic()) return true;
  return false;
}

std::shared_ptr<llvm::MemoryBuffer> loadCachedBitcodeBuffer(const std::string &path,
                                                            std::string &error) {
  static std::mutex mu;
  static std::unordered_map<std::string, std::shared_ptr<llvm::MemoryBuffer>> cache;
  {
    std::lock_guard lock(mu);
    auto it = cache.find(path);
    if (it != cache.end()) return it->second;
  }
  auto bufOrErr = llvm::MemoryBuffer::getFile(path);
  if (!bufOrErr) {
    error = "failed to read " + path + ": " + bufOrErr.getError().message();
    return nullptr;
  }
  std::shared_ptr<llvm::MemoryBuffer> shared(std::move(*bufOrErr));
  std::lock_guard lock(mu);
  return cache.emplace(path, shared).first->second;
}

std::unique_ptr<llvm::TargetMachine> createTargetMachine(const llvm::Triple &triple,
                                                         const std::string &proc,
                                                         const std::string &feats, bool fpFusion,
                                                         llvm::CodeGenOptLevel level,
                                                         std::string &error) {
  const auto *target = llvm::TargetRegistry::lookupTarget(triple, error);
  if (!target) return nullptr;
  llvm::TargetOptions opt;
  if (fpFusion) opt.AllowFPOpFusion = llvm::FPOpFusion::Fast;
  opt.TrapUnreachable = true;
  opt.MCOptions.AsmVerbose = true;
  opt.MCOptions.PreserveAsmComments = true;
  return std::unique_ptr<llvm::TargetMachine>(
      target->createTargetMachine(triple, proc, feats, opt, llvm::Reloc::PIC_, std::nullopt, level));
}

// llvm.cc ExpandMaskedDivRemPass.
struct ExpandMaskedDivRemPass : llvm::RequiredPassInfoMixin<ExpandMaskedDivRemPass> {
  llvm::PreservedAnalyses run(llvm::Module &module, llvm::ModuleAnalysisManager &) {
    using namespace llvm;
    SmallVector<std::pair<IntrinsicInst *, Instruction::BinaryOps>> intrinsics;
    for (Function &function : module)
      for (BasicBlock &block : function)
        for (Instruction &instruction : block) {
          auto *intrinsic = dyn_cast<IntrinsicInst>(&instruction);
          if (!intrinsic) continue;
          switch (intrinsic->getIntrinsicID()) {
            case Intrinsic::masked_sdiv: intrinsics.emplace_back(intrinsic, Instruction::SDiv); break;
            case Intrinsic::masked_udiv: intrinsics.emplace_back(intrinsic, Instruction::UDiv); break;
            case Intrinsic::masked_srem: intrinsics.emplace_back(intrinsic, Instruction::SRem); break;
            case Intrinsic::masked_urem: intrinsics.emplace_back(intrinsic, Instruction::URem); break;
            default: break;
          }
        }
    for (auto [intrinsic, opcode] : intrinsics) {
      IRBuilder<> builder(intrinsic);
      Value *divisor = intrinsic->getArgOperand(1);
      Value *safe = builder.CreateSelect(intrinsic->getArgOperand(2), divisor,
                                         ConstantInt::get(divisor->getType(), 1));
      intrinsic->replaceAllUsesWith(builder.CreateBinOp(opcode, intrinsic->getArgOperand(0), safe));
      intrinsic->eraseFromParent();
    }
    return intrinsics.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
  }
};

// Explicit NewPM O3 pipeline equivalent to PassBuilder::buildPerModuleDefaultPipeline(O3)
// without PGO, ThinLTO, OpenMP, Coroutines, Sanitizers, Attributor, or PassRegistry.def.
void registerMinimalAnalyses(llvm::LoopAnalysisManager &lam, llvm::FunctionAnalysisManager &fam,
                             llvm::CGSCCAnalysisManager &cgam, llvm::ModuleAnalysisManager &mam,
                             const llvm::Triple &triple) {
  using namespace llvm;
  TargetLibraryInfoImpl tlii(triple);
  tlii.disableAllFunctions();
  fam.registerPass([tlii = std::move(tlii)] { return TargetLibraryAnalysis(tlii); });

  // Default AA pipeline (ScopedNoAliasAA, TypeBasedAA, GlobalsAA, BasicAA).
  fam.registerPass([] {
    AAManager aa;
    aa.registerFunctionAnalysis<ScopedNoAliasAA>();
    aa.registerFunctionAnalysis<TypeBasedAA>();
    aa.registerModuleAnalysis<GlobalsAA>();
    aa.registerFunctionAnalysis<BasicAA>();
    return aa;
  });

  // Module analyses.
  mam.registerPass([] { return CallGraphAnalysis(); });
  mam.registerPass([] { return GlobalsAA(); });
  mam.registerPass([] { return InlineAdvisorAnalysis(); });
  mam.registerPass([] { return LastRunTrackingAnalysis(); });
  mam.registerPass([] { return LazyCallGraphAnalysis(); });
  mam.registerPass([] { return LibcallLoweringModuleAnalysis(); });
  mam.registerPass([] { return PassInstrumentationAnalysis(); });
  mam.registerPass([] { return ProfileSummaryAnalysis(); });
  mam.registerPass([] { return RuntimeLibraryAnalysis(); });
  mam.registerPass([] { return StackSafetyGlobalAnalysis(); });

  // CGSCC analyses.
  cgam.registerPass([] { return FunctionAnalysisManagerCGSCCProxy(); });
  cgam.registerPass([] { return PassInstrumentationAnalysis(); });

  // Function analyses.
  fam.registerPass([] { return AssumptionAnalysis(); });
  fam.registerPass([] { return BasicAA(); });
  fam.registerPass([] { return BlockFrequencyAnalysis(); });
  fam.registerPass([] { return BranchProbabilityAnalysis(); });
  fam.registerPass([] { return CycleAnalysis(); });
  fam.registerPass([] { return DemandedBitsAnalysis(); });
  fam.registerPass([] { return DependenceAnalysis(); });
  fam.registerPass([] { return DominanceFrontierAnalysis(); });
  fam.registerPass([] { return DominatorTreeAnalysis(); });
  fam.registerPass([] { return EphemeralValuesAnalysis(); });
  fam.registerPass([] { return FunctionPropertiesAnalysis(); });
  fam.registerPass([] { return LastRunTrackingAnalysis(); });
  fam.registerPass([] { return LazyValueAnalysis(); });
  fam.registerPass([] { return LoopAccessAnalysis(); });
  fam.registerPass([] { return LoopAnalysis(); });
  fam.registerPass([] { return MemoryDependenceAnalysis(); });
  fam.registerPass([] { return MemorySSAAnalysis(); });
  fam.registerPass([] { return OptimizationRemarkEmitterAnalysis(); });
  fam.registerPass([] { return PassInstrumentationAnalysis(); });
  fam.registerPass([] { return PhiValuesAnalysis(); });
  fam.registerPass([] { return PostDominatorTreeAnalysis(); });
  fam.registerPass([] { return RegionInfoAnalysis(); });
  fam.registerPass([] { return SCEVAA(); });
  fam.registerPass([] { return ScalarEvolutionAnalysis(); });
  fam.registerPass([] { return ScopedNoAliasAA(); });
  fam.registerPass([] { return ShouldNotRunFunctionPassesAnalysis(); });
  fam.registerPass([] { return StackSafetyAnalysis(); });
  fam.registerPass([] { return TargetIRAnalysis(); });
  fam.registerPass([] { return TypeBasedAA(); });
  fam.registerPass([] { return UniformityInfoAnalysis(); });

  // Loop analyses.
  lam.registerPass([] { return DDGAnalysis(); });
  lam.registerPass([] { return IVUsersAnalysis(); });
  lam.registerPass([] { return PassInstrumentationAnalysis(); });
  lam.registerPass([] { return ShouldRunExtraSimpleLoopUnswitch(); });

  // Cross-register proxies.
  mam.registerPass([&] { return FunctionAnalysisManagerModuleProxy(fam); });
  mam.registerPass([&] { return CGSCCAnalysisManagerModuleProxy(cgam); });
  cgam.registerPass([&] { return ModuleAnalysisManagerCGSCCProxy(mam); });
  fam.registerPass([&] { return CGSCCAnalysisManagerFunctionProxy(cgam); });
  fam.registerPass([&] { return ModuleAnalysisManagerFunctionProxy(mam); });
  fam.registerPass([&] { return LoopAnalysisManagerFunctionProxy(lam); });
  lam.registerPass([&] { return FunctionAnalysisManagerLoopProxy(fam); });
}

llvm::FunctionPassManager buildO3FunctionSimplificationPipeline() {
  using namespace llvm;
  FunctionPassManager fpm;
  fpm.addPass(SROAPass(SROAOptions::ModifyCFG));
  fpm.addPass(EarlyCSEPass(/*UseMemorySSA=*/true));
  fpm.addPass(SpeculativeExecutionPass(/*OnlyIfDivergentTarget=*/true));
  fpm.addPass(JumpThreadingPass());
  fpm.addPass(CorrelatedValuePropagationPass());
  fpm.addPass(JumpTableToSwitchPass(/*InLTO=*/false));
  fpm.addPass(SimplifyCFGPass(SimplifyCFGOptions().convertSwitchRangeToICmp(true)));
  fpm.addPass(InstCombinePass());
  fpm.addPass(AggressiveInstCombinePass());
  fpm.addPass(TailCallElimPass(/*UpdateFunctionEntryCount=*/false));
  fpm.addPass(SimplifyCFGPass(SimplifyCFGOptions().convertSwitchRangeToICmp(true)));
  fpm.addPass(ReassociatePass());
  fpm.addPass(ConstraintEliminationPass());

  LoopPassManager lpm1, lpm2;
  lpm1.addPass(LoopInstSimplifyPass());
  lpm1.addPass(LoopSimplifyCFGPass());
  lpm1.addPass(LICMPass(SetLicmMssaOptCap, SetLicmMssaNoAccForPromotionCap,
                        /*AllowSpeculation=*/false));
  lpm1.addPass(LoopRotatePass(/*EnableHeaderDuplication=*/true, /*PrepareForLTO=*/false));
  lpm1.addPass(LICMPass(SetLicmMssaOptCap, SetLicmMssaNoAccForPromotionCap,
                        /*AllowSpeculation=*/true));
  lpm1.addPass(SimpleLoopUnswitchPass(/*NonTrivial=*/true));

  lpm2.addPass(LoopIdiomRecognizePass());
  lpm2.addPass(IndVarSimplifyPass());
  {
    ExtraLoopPassManager<ShouldRunExtraSimpleLoopUnswitch> extraPasses;
    extraPasses.addPass(SimpleLoopUnswitchPass(/*NonTrivial=*/true));
    lpm2.addPass(std::move(extraPasses));
  }
  lpm2.addPass(LoopDeletionPass());
  lpm2.addPass(LoopFullUnrollPass(/*OptLevel=*/3, /*OnlyWhenForced=*/false,
                                  /*ForgetSCEV=*/false));

  fpm.addPass(createFunctionToLoopPassAdaptor(std::move(lpm1), /*UseMemorySSA=*/true));
  fpm.addPass(SimplifyCFGPass(SimplifyCFGOptions().convertSwitchRangeToICmp(true)));
  fpm.addPass(InstCombinePass());
  fpm.addPass(createFunctionToLoopPassAdaptor(std::move(lpm2), /*UseMemorySSA=*/false));

  fpm.addPass(SROAPass(SROAOptions::ModifyCFG));
  fpm.addPass(VectorCombinePass(/*TryEarlyFoldsOnly=*/true));
  fpm.addPass(MergedLoadStoreMotionPass());
  fpm.addPass(GVNPass());
  fpm.addPass(SCCPPass());
  fpm.addPass(BDCEPass());
  fpm.addPass(InstCombinePass());
  fpm.addPass(DFAJumpThreadingPass());
  fpm.addPass(JumpThreadingPass());
  fpm.addPass(CorrelatedValuePropagationPass());
  fpm.addPass(ADCEPass());
  fpm.addPass(MemCpyOptPass());
  fpm.addPass(DSEPass());
  fpm.addPass(MoveAutoInitPass());
  fpm.addPass(createFunctionToLoopPassAdaptor(
      LICMPass(SetLicmMssaOptCap, SetLicmMssaNoAccForPromotionCap, /*AllowSpeculation=*/true),
      /*UseMemorySSA=*/true));
  fpm.addPass(SimplifyCFGPass(SimplifyCFGOptions()
                                  .convertSwitchRangeToICmp(true)
                                  .convertSwitchToArithmetic(true)
                                  .hoistCommonInsts(true)
                                  .sinkCommonInsts(true)));
  fpm.addPass(InstCombinePass());
  return fpm;
}

void optimizeModule(llvm::Module &mod, int capability) {
  using namespace llvm;
  LoopAnalysisManager lam;
  FunctionAnalysisManager fam;
  CGSCCAnalysisManager cgam;
  ModuleAnalysisManager mam;
  registerMinimalAnalyses(lam, fam, cgam, mam, mod.getTargetTriple());

  ModulePassManager mpm;

  // --- Module Simplification Pipeline (O3) ---
  mpm.addPass(InferFunctionAttrsPass());
  {
    FunctionPassManager earlyFpm;
    earlyFpm.addPass(LowerExpectIntrinsicPass());
    earlyFpm.addPass(SimplifyCFGPass());
    earlyFpm.addPass(SROAPass(SROAOptions::ModifyCFG));
    earlyFpm.addPass(EarlyCSEPass());
    earlyFpm.addPass(CallSiteSplittingPass());
    mpm.addPass(createModuleToFunctionPassAdaptor(std::move(earlyFpm)));
  }
  mpm.addPass(IPSCCPPass(IPSCCPOptions(/*AllowFuncSpec=*/true)));
  mpm.addPass(CalledValuePropagationPass());
  mpm.addPass(GlobalOptPass());
  {
    FunctionPassManager globalCleanupPm;
    globalCleanupPm.addPass(PromotePass());
    globalCleanupPm.addPass(InstCombinePass());
    globalCleanupPm.addPass(SimplifyCFGPass(SimplifyCFGOptions().convertSwitchRangeToICmp(true)));
    mpm.addPass(createModuleToFunctionPassAdaptor(std::move(globalCleanupPm)));
  }
  mpm.addPass(AlwaysInlinerPass(/*InsertLifetimeIntrinsics=*/true));

  // Inliner + CGSCC simplification pipeline.
  {
    InlineParams ip = getInlineParamsFromOptLevel(3);
    ModuleInlinerWrapperPass miwp(
        ip, /*MandatoryFirst=*/false,
        InlineContext{ThinOrFullLTOPhase::None, InlinePass::CGSCCInliner},
        InliningAdvisorMode::Default, /*MaxDevirtIterations=*/4);
    miwp.addModulePass(RequireAnalysisPass<GlobalsAA, Module>());
    miwp.addModulePass(createModuleToFunctionPassAdaptor(InvalidateAnalysisPass<AAManager>()));
    miwp.addModulePass(RequireAnalysisPass<ProfileSummaryAnalysis, Module>());

    CGSCCPassManager &cgpm = miwp.getPM();
    cgpm.addPass(PostOrderFunctionAttrsPass(/*SkipNonRecursive=*/true));
    cgpm.addPass(ArgumentPromotionPass());
    cgpm.addPass(createCGSCCToFunctionPassAdaptor(buildO3FunctionSimplificationPipeline(),
                                                  /*EagerlyInvalidate=*/false, /*NoRerun=*/true));
    cgpm.addPass(PostOrderFunctionAttrsPass());
    cgpm.addPass(createCGSCCToFunctionPassAdaptor(
        RequireAnalysisPass<ShouldNotRunFunctionPassesAnalysis, Function>()));
    miwp.addLateModulePass(createModuleToFunctionPassAdaptor(
        InvalidateAnalysisPass<ShouldNotRunFunctionPassesAnalysis>()));
    mpm.addPass(std::move(miwp));
  }
  mpm.addPass(DeadArgumentEliminationPass());
  mpm.addPass(GlobalOptPass());
  mpm.addPass(GlobalDCEPass());

  // --- Module Optimization Pipeline (O3) ---
  mpm.addPass(EliminateAvailableExternallyPass());
  mpm.addPass(ReversePostOrderFunctionAttrsPass());
  mpm.addPass(RecomputeGlobalsAAPass());

  {
    FunctionPassManager optPm;
    optPm.addPass(DropUnnecessaryAssumesPass());
    optPm.addPass(Float2IntPass());
    optPm.addPass(LowerConstantIntrinsicsPass());

    // VectorizerStartEPCallback from Triton's llvm.cc.
    optPm.addPass(BreakStructPhiNodesPass());
    optPm.addPass(InstCombinePass());

    {
      LoopPassManager lpm;
      lpm.addPass(LoopRotatePass(/*EnableHeaderDuplication=*/true, /*PrepareForLTO=*/false,
                                 /*CheckExitCount=*/true));
      lpm.addPass(LoopDeletionPass());
      optPm.addPass(createFunctionToLoopPassAdaptor(std::move(lpm), /*UseMemorySSA=*/false));
    }
    optPm.addPass(LoopDistributePass());

    // addVectorPasses(O3)
    optPm.addPass(LoopVectorizePass(LoopVectorizeOptions(/*InterleaveOnlyWhenForced=*/false,
                                                         /*VectorizeOnlyWhenForced=*/false)));
    optPm.addPass(DropUnnecessaryAssumesPass(/*DropDereferenceable=*/true));
    optPm.addPass(InferAlignmentPass());
    optPm.addPass(LoopLoadEliminationPass());
    optPm.addPass(InstCombinePass());
    optPm.addPass(SimplifyCFGPass(SimplifyCFGOptions()
                                      .forwardSwitchCondToPhi(true)
                                      .convertSwitchRangeToICmp(true)
                                      .convertSwitchToArithmetic(true)
                                      .convertSwitchToLookupTable(true)
                                      .needCanonicalLoops(false)
                                      .hoistCommonInsts(true)
                                      .sinkCommonInsts(true)));
    if (capability != 80) optPm.addPass(SLPVectorizerPass());
    optPm.addPass(VectorCombinePass());
    optPm.addPass(InstCombinePass());
    optPm.addPass(LoopUnrollPass(LoopUnrollOptions(/*OptLevel=*/3, /*OnlyWhenForced=*/false,
                                                   /*ForgetSCEV=*/false)));
    optPm.addPass(WarnMissedTransformationsPass());
    optPm.addPass(SROAPass(SROAOptions(SROAOptions::PreserveCFG, /*AggregateToVector=*/true)));
    optPm.addPass(InferAlignmentPass());
    optPm.addPass(InstCombinePass());
    optPm.addPass(createFunctionToLoopPassAdaptor(
        LICMPass(SetLicmMssaOptCap, SetLicmMssaNoAccForPromotionCap, /*AllowSpeculation=*/true),
        /*UseMemorySSA=*/true));
    optPm.addPass(AlignmentFromAssumptionsPass());

    optPm.addPass(LoopSinkPass());
    optPm.addPass(InstSimplifyPass());
    optPm.addPass(DivRemPairsPass());
    optPm.addPass(TailCallElimPass(/*UpdateFunctionEntryCount=*/false));
    optPm.addPass(SimplifyCFGPass(SimplifyCFGOptions()
                                      .convertSwitchRangeToICmp(true)
                                      .convertSwitchToArithmetic(true)
                                      .speculateUnpredictables(true)
                                      .hoistLoadsStoresWithCondFaulting(true)));
    mpm.addPass(createModuleToFunctionPassAdaptor(std::move(optPm)));
  }

  mpm.addPass(GlobalDCEPass());
  mpm.addPass(ConstantMergePass());
  mpm.addPass(RelLookupTableConverterPass());
  mpm.addPass(ExpandMaskedDivRemPass());
  mpm.run(mod, mam);

  // Force-inline remaining non-noinline helpers before NVPTX codegen (matches translateToAsm).
  bool hasNonEntry = false;
  for (Function &f : mod.functions()) {
    if (!f.hasFnAttribute(Attribute::NoInline)) f.addFnAttr(Attribute::AlwaysInline);
    if (!f.isDeclaration()) hasNonEntry = true;
  }
  if (hasNonEntry && mod.size() > 1) {
    ModulePassManager inlinePm;
    inlinePm.addPass(AlwaysInlinerPass(/*InsertLifetimeIntrinsics=*/true));
    inlinePm.run(mod, mam);
  }
}

void setClOptionOnce(llvm::StringRef name, llvm::StringRef value) {
  auto &options = llvm::cl::getRegisteredOptions();
  auto it = options.find(name);
  if (it == options.end()) return;
  it->second->reset();
  it->second->addOccurrence(0, name, value);
}

void initMinimalCodeGenPasses(llvm::PassRegistry &registry) {
  using namespace llvm;
  // Core / Analysis / TransformUtils analyses queried by NVPTX legacy IR passes.
  initializeAssumptionCacheTrackerPass(registry);
  initializeDominatorTreeWrapperPassPass(registry);
  initializePostDominatorTreeWrapperPassPass(registry);
  initializeLoopInfoWrapperPassPass(registry);
  initializeScalarEvolutionWrapperPassPass(registry);
  initializeBranchProbabilityInfoWrapperPassPass(registry);
  initializeBlockFrequencyInfoWrapperPassPass(registry);
  initializeLazyBranchProbabilityInfoPassPass(registry);
  initializeLazyBlockFrequencyInfoPassPass(registry);
  initializeMemorySSAWrapperPassPass(registry);
  initializeMemoryDependenceWrapperPassPass(registry);
  initializeOptimizationRemarkEmitterWrapperPassPass(registry);
  initializeProfileSummaryInfoWrapperPassPass(registry);
  initializeTargetLibraryInfoWrapperPassPass(registry);
  initializeTargetTransformInfoWrapperPassPass(registry);
  initializeAAResultsWrapperPassPass(registry);
  initializeBasicAAWrapperPassPass(registry);
  initializeScopedNoAliasAAWrapperPassPass(registry);
  initializeTypeBasedAAWrapperPassPass(registry);
  initializeExternalAAWrapperPassPass(registry);
  initializeCallGraphWrapperPassPass(registry);
  initializeUniformityInfoWrapperPassPass(registry);
  initializeCycleInfoWrapperPassPass(registry);
  initializePhiValuesWrapperPassPass(registry);
  initializeIVUsersWrapperPassPass(registry);
  initializeLCSSAWrapperPassPass(registry);
  initializeLoopSimplifyPass(registry);
  initializeBreakCriticalEdgesPass(registry);
  initializeRuntimeLibraryInfoWrapperPass(registry);
  initializeLibcallLoweringInfoWrapperPass(registry);

  // CodeGen passes actually scheduled by TargetPassConfig + NVPTXPassConfig.
  initializeTargetPassConfigPass(registry);
  initializeMachineModuleInfoWrapperPassPass(registry);
  initializeMachineDominatorTreeWrapperPassPass(registry);
  initializeMachinePostDominatorTreeWrapperPassPass(registry);
  initializeMachineLoopInfoWrapperPassPass(registry);
  initializeMachineBranchProbabilityInfoWrapperPassPass(registry);
  initializeMachineBlockFrequencyInfoWrapperPassPass(registry);
  initializeLazyMachineBlockFrequencyInfoPassPass(registry);
  initializeMachineCycleInfoWrapperPassPass(registry);
  initializeMachineUniformityAnalysisPassPass(registry);
  initializeMachineOptimizationRemarkEmitterPassPass(registry);
  initializeMachineRegionInfoPassPass(registry);
  initializeEdgeBundlesWrapperLegacyPass(registry);
  initializeSlotIndexesWrapperPassPass(registry);
  initializeLiveIntervalsWrapperPassPass(registry);
  initializeLiveVariablesWrapperPassPass(registry);
  initializeLiveStacksWrapperLegacyPass(registry);
  initializeVirtRegMapWrapperLegacyPass(registry);
  initializeLiveDebugVariablesWrapperLegacyPass(registry);
  initializeAssignmentTrackingAnalysisPass(registry);
  initializeGCModuleInfoPass(registry);
  initializeGCMachineCodeAnalysisPass(registry);
  initializeLowerIntrinsicsPass(registry);
  initializeShadowStackGCLoweringPass(registry);
  initializeFinalizeISelPass(registry);
  initializeEarlyTailDuplicateLegacyPass(registry);
  initializeOptimizePHIsLegacyPass(registry);
  initializeStackColoringLegacyPass(registry);
  initializeLocalStackSlotPassPass(registry);
  initializeDeadMachineInstructionElimPass(registry);
  initializeEarlyMachineLICMPass(registry);
  initializeMachineCSELegacyPass(registry);
  initializeMachineSinkingLegacyPass(registry);
  initializePeepholeOptimizerLegacyPass(registry);
  initializeDetectDeadLanesLegacyPass(registry);
  initializeInitUndefLegacyPass(registry);
  initializeProcessImplicitDefsLegacyPass(registry);
  initializeUnreachableMachineBlockElimLegacyPass(registry);
  initializePHIEliminationPass(registry);
  initializeTwoAddressInstructionLegacyPassPass(registry);
  initializeRegisterCoalescerLegacyPass(registry);
  initializeRenameIndependentSubregsLegacyPass(registry);
  initializeMachineSchedulerLegacyPass(registry);
  initializeRemoveRedundantDebugValuesLegacyPass(registry);
  initializeFixupStatepointCallerSavedLegacyPass(registry);
  initializeBranchFolderLegacyPass(registry);
  initializeExpandPostRALegacyPass(registry);
  initializeMachineBlockPlacementLegacyPass(registry);
  initializeFEntryInserterLegacyPass(registry);
  initializeXRayInstrumentationLegacyPass(registry);
  initializeLiveDebugValuesLegacyPass(registry);
  initializeMachineSanitizerBinaryMetadataLegacyPass(registry);
}

void initOnce() {
  static std::once_flag flag;
  std::call_once(flag, [] {
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
    initMinimalCodeGenPasses(*llvm::PassRegistry::getPassRegistry());
    setClOptionOnce("nvptx-mad-wide-opt", "true");
    setClOptionOnce("nvptx-short-ptr", "true");
    mlir::triton::NVIDIA::registerTargetInfo();
    llvm::parallel::strategy = llvm::hardware_concurrency(1);
  });
}

bool isIdentStart(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
bool isIdentChar(char c) { return isIdentStart(c) || (c >= '0' && c <= '9'); }

// Fast linear replacement for the 4 regex passes in compiler.py make_ptx.
bool postProcessPtx(std::string &ptx, int capability, int ptxVersion, std::string &kernelName) {
  constexpr std::string_view kEntryPrefix = ".visible .entry ";
  size_t pos = 0;
  std::string found;
  int entryCount = 0;
  while ((pos = ptx.find(kEntryPrefix, pos)) != std::string::npos) {
    size_t start = pos + kEntryPrefix.size();
    if (start < ptx.size() && isIdentStart(ptx[start])) {
      size_t end = start + 1;
      while (end < ptx.size() && isIdentChar(ptx[end])) ++end;
      found.assign(ptx, start, end - start);
      ++entryCount;
      pos = end;
    } else {
      pos = start;
    }
  }
  if (entryCount != 1) return false;
  kernelName = std::move(found);

  // Patch .version X.Y
  const std::string verStr =
      ".version " + std::to_string(ptxVersion / 10) + "." + std::to_string(ptxVersion % 10);
  if (size_t vpos = ptx.find(".version "); vpos != std::string::npos) {
    size_t i = vpos + 9;
    while (i < ptx.size() && std::isdigit(static_cast<unsigned char>(ptx[i]))) ++i;
    if (i < ptx.size() && ptx[i] == '.') {
      ++i;
      while (i < ptx.size() && std::isdigit(static_cast<unsigned char>(ptx[i]))) ++i;
      ptx.replace(vpos, i - vpos, verStr);
    }
  }

  // Patch .target sm_XX
  const std::string tgtStr = ".target sm_" + std::to_string(capability);
  if (size_t tpos = ptx.find(".target sm_"); tpos != std::string::npos) {
    size_t i = tpos + 11;
    while (i < ptx.size() && std::isdigit(static_cast<unsigned char>(ptx[i]))) ++i;
    ptx.replace(tpos, i - tpos, tgtStr);
  }

  // Strip ", debug" or "debug, " (matches regex R"(,\s*debug|debug,\s*)").
  // Typically appears once on the .target line; scan the whole string linearly just in case.
  size_t searchPos = 0;
  while (searchPos < ptx.size()) {
    size_t dpos = ptx.find("debug", searchPos);
    if (dpos == std::string::npos) break;
    // Check ",\s*debug"
    size_t back = dpos;
    while (back > 0 && std::isspace(static_cast<unsigned char>(ptx[back - 1]))) --back;
    if (back > 0 && ptx[back - 1] == ',') {
      ptx.erase(back - 1, (dpos + 5) - (back - 1));
      searchPos = back - 1;
      continue;
    }
    // Check "debug,\s*"
    if (dpos + 5 < ptx.size() && ptx[dpos + 5] == ',') {
      size_t fwd = dpos + 6;
      while (fwd < ptx.size() && std::isspace(static_cast<unsigned char>(ptx[fwd]))) ++fwd;
      ptx.erase(dpos, fwd - dpos);
      searchPos = dpos;
      continue;
    }
    searchPos = dpos + 5;
  }
  return true;
}

// Returns an empty string on success, otherwise the failure message.
std::string compile(const char *ttir, size_t size, const ttn_options &opt, ttn_result &out,
                    std::string &diagnostics) {
  if (opt.num_warps <= 0 || (opt.num_warps & (opt.num_warps - 1)))
    return std::string{"num_warps must be a power of 2"};
  if (opt.num_ctas > 1 && opt.capability < 90) return std::string{"num_ctas > 1 requires sm_90+"};
  if (opt.ptx_version <= 0) return std::string{"ptx_version is required"};
  initOnce();

  mlir::MLIRContext &context = threadMlirContext();
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &diag) {
    llvm::raw_string_ostream os(diagnostics);
    os << diag.getLocation() << ": " << diag << "\n";
    return mlir::success();
  });
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(
      llvm::StringRef(ttir, size), mlir::ParserConfig(&context),
      opt.source_name ? llvm::StringRef(opt.source_name) : llvm::StringRef());
  if (!mod) return std::string{"failed to parse TTIR"};
  if (opt.run_ttir_passes && mlir::failed(makeTtir(*mod, opt))) return std::string{"make_ttir failed"};
  if (mlir::failed(makeTtgir(*mod, opt))) return std::string{"make_ttgir failed"};
  if (mlir::failed(makeLlirMlir(*mod, opt))) return std::string{"make_llir failed"};

  out.num_warps = intAttr(*mod, "ttg.total-num-warps").value_or(opt.num_warps);
  out.shared = intAttr(*mod, "ttg.shared").value_or(0);
  out.tmem_size = intAttr(*mod, "ttg.tensor_memory_size").value_or(0);
  out.global_scratch_size = intAttr(*mod, "ttg.global_scratch_memory_size").value_or(0);
  out.global_scratch_align = intAttr(*mod, "ttg.global_scratch_memory_alignment").value_or(1);
  out.profile_scratch_size = intAttr(*mod, "ttg.profile_scratch_memory_size").value_or(0);
  out.profile_scratch_align = intAttr(*mod, "ttg.profile_scratch_memory_alignment").value_or(1);

  // LLVM-IR (MLIR) -> LLVM-IR (LLVM) -> Optimize -> Emit PTX directly in memory.
  std::string ptx;
  {
    llvm::LLVMContext llctx;
    auto llmod = mlir::translateModuleToLLVMIR(*mod, llctx);
    if (!llmod) return std::string{"failed to translate module to LLVM IR"};

    const int cap = opt.capability == 107 ? 100 : opt.capability;
    const auto proc = smArch(cap);
    const auto feats = features(opt.ptx_version);
    const llvm::Triple triple(kTriple);
    std::string error;
    auto machine = createTargetMachine(triple, proc, feats, opt.enable_fp_fusion,
                                       llvm::CodeGenOptLevel::Aggressive, error);
    if (!machine) return std::string{"target lookup error: " + error};
    llmod->setDataLayout(machine->createDataLayout());

    {  // set_nvvm_reflect_ftz (enable_reflect_ftz defaults to true)
      auto *i32 = llvm::Type::getInt32Ty(llctx);
      llmod->addModuleFlag(llvm::MDNode::get(
          llctx, {llvm::ConstantAsMetadata::get(llvm::ConstantInt::getSigned(i32, 4)),
                  llvm::MDString::get(llctx, "nvvm-reflect-ftz"),
                  llvm::ConstantAsMetadata::get(llvm::ConstantInt::getSigned(i32, 1))}));
    }

    if (hasExternDeps(*llmod)) {
      if (!opt.libdevice_path) return std::string{"module needs libdevice but libdevice_path is NULL"};
      auto buf = loadCachedBitcodeBuffer(opt.libdevice_path, error);
      if (!buf) return error;
      auto libOrErr = llvm::getLazyBitcodeModule(buf->getMemBufferRef(), llctx);
      if (!libOrErr) return std::string{"failed to parse bitcode: "} + llvm::toString(libOrErr.takeError());
      auto lib = std::move(*libOrErr);
      lib->setTargetTriple(llmod->getTargetTriple());
      lib->setDataLayout(llmod->getDataLayout());
      std::unordered_set<std::string> defined;
      for (auto &fn : lib->functions())
        if (!fn.isDeclaration()) defined.insert(fn.getName().str());
      llvm::Linker linker(*llmod);
      if (linker.linkInModule(std::move(lib), llvm::Linker::Flags::LinkOnlyNeeded))
        return std::string{"failed to link libdevice"};
      for (auto &fn : llmod->functions())
        if (defined.contains(fn.getName().str()))
          fn.setLinkage(llvm::GlobalValue::InternalLinkage);
    }

    optimizeModule(*llmod, opt.capability);

    llmod->setTargetTriple(triple);
    llvm::raw_string_ostream stream(ptx);
    llvm::buffer_ostream pstream(stream);
    llvm::legacy::PassManager pass;
    machine->addPassesToEmitFile(pass, pstream, nullptr, llvm::CodeGenFileType::AssemblyFile,
                                 /*DisableVerify=*/true);
    pass.run(*llmod);
  }

  std::string kernelName;
  if (!postProcessPtx(ptx, opt.capability, opt.ptx_version, kernelName))
    return std::string{"expected exactly one kernel entry"};
  out.ptx = dup(ptx);
  out.ptx_size = ptx.size();
  out.kernel_name = dup(kernelName);
  return {};
}

}  // namespace

extern "C" {

void ttn_default_options(ttn_options *o) {
  *o = {};
  o->num_warps = 4;
  o->num_ctas = 1;
  o->num_stages = 3;
  o->line_info = 1;
  o->run_ttir_passes = 1;
}

int ttn_compile(const char *ttir, size_t size, const ttn_options *options, ttn_result *result) {
  *result = {};
  std::string diagnostics;
  const auto failure = compile(ttir, size, *options, *result, diagnostics);
  if (failure.empty()) return 0;
  ttn_result_free(result);
  result->error = dup(diagnostics.empty() ? failure : failure + "\n" + diagnostics);
  return 1;
}

void ttn_result_free(ttn_result *r) {
  std::free(r->ptx);
  std::free(r->kernel_name);
  std::free(r->error);
  *r = {};
}

const char *ttn_triton_version(void) { return "3.9.0"; }

}  // extern "C"
