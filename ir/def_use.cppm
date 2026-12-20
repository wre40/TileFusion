export module tileir.ir.def_use;

import std;
export import tileir.ir.kernel;

export namespace tileir {

// Def-Use graph over a KernelIR (recomputed on demand or cached by AnalysisManager).
struct DefUseInfo {
  std::vector<std::vector<OpId>> uses;

  static DefUseInfo build(const KernelIR& ir);

  bool has_uses(ValId v) const noexcept {
    return v < uses.size() && !uses[v].empty();
  }
  size_t use_count(ValId v) const noexcept {
    return v < uses.size() ? uses[v].size() : 0;
  }
};

// Mutation & rewriting utility for IR optimization passes.
class IRRewriter {
 public:
  explicit IRRewriter(KernelIR& ir) : ir_(ir) {}

  void replace_all_uses_with(ValId old_v, ValId new_v);
  void erase_op(OpId oid);
  OpId insert_before(OpId anchor, OpPayload payload);
  OpId insert_after(OpId anchor, OpPayload payload);

  // Removes erased ops from regions (retains compact, valid IR).
  size_t sweep_erased();

 private:
  KernelIR& ir_;
};

}  // namespace tileir
