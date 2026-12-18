export module tilefusion.pce;
export import tilefusion.pce.ir;
import std;

export namespace tilefusion::pce {

struct Ident {
  std::string text;
  Span span{};
};

struct SizeAtom {
  std::string param;  // Empty when literal.
  std::size_t literal = 1;
  Span span{};
};

struct TileTypeNode {
  std::array<SizeAtom, 2> shape;
  DType dtype = DType::f32;
  Span span{};
};

struct TensorParamNode {
  Ident name;
  std::array<Ident, 2> shape;
  DType dtype = DType::f32;
  Span span{};
};

struct ConstParamNode {
  Ident name;
  bool is_scalar = false;  // true for constexpr[f32], false for tile constexpr.
  Span span{};
};

// L2 expression AST (pure tile expressions inside @tile_payload).
struct L2Expr {
  enum class Kind { literal, dim_scalar, ident, call, binary, cast, error };
  Kind kind = Kind::error;
  Span span{};
  float literal = 0;
  std::string text;  // Operator symbol, ident, dim name, or callee name.
  DType cast_dtype = DType::f32;
  std::vector<std::unique_ptr<L2Expr>> args;
};

struct L2Stmt {
  Ident target;
  std::unique_ptr<L2Expr> value;
  Span span{};
};

struct PayloadDecl {
  Ident name;
  std::vector<std::pair<Ident, TileTypeNode>> params;
  std::vector<TileTypeNode> result_types;
  std::vector<L2Stmt> stmts;
  std::vector<std::unique_ptr<L2Expr>> returns;
  Span span{};
};

// L1 kernel expressions and statements.
struct OffsetAtom {
  std::optional<Ident> coord;  // nullopt => literal 0.
  Span span{};
};

struct L1Expr {
  enum class Kind { ident, coord, slice, call, error };
  Kind kind = Kind::error;
  Span span{};
  Ident name;  // Variable name, tensor name, or callee payload name.
  // coord
  std::optional<Ident> coord_ref;
  // slice
  enum class SliceKind { plain, viewed, grouped };
  SliceKind slice_kind = SliceKind::plain;
  std::array<OffsetAtom, 2> offsets{};
  std::array<SizeAtom, 2> sizes{};
  float pad = 0;
  // call
  std::vector<std::unique_ptr<L1Expr>> args;
};

struct InitTileNode {
  std::array<SizeAtom, 2> shape;
  float fill = 0;
  DType dtype = DType::f32;
  Span span{};
};

struct BoundNode {
  Ident coord;
  std::optional<SizeAtom> offset;  // Present for upper=min(K, m + BM).
  Span span{};
};

struct ReduceNode {
  Ident axis;
  SizeAtom step;
  std::optional<BoundNode> lower;
  std::optional<BoundNode> upper;
  std::vector<InitTileNode> inits;
  std::vector<Ident> state_params;
  Ident coord_param;
  std::unique_ptr<L1Expr> step_expr;
  bool associative = false;
  bool commutative = false;
  std::optional<Ident> combine_fn;
  Span span{};
};

struct AssignStmt {
  std::vector<Ident> targets;
  std::unique_ptr<L1Expr> expr;
  std::optional<ReduceNode> reduce;
  Span span{};
};

struct StoreStmt {
  Ident tensor;
  bool batched = false;
  std::array<OffsetAtom, 2> offsets{};
  std::unique_ptr<L1Expr> value;
  Span span{};
};

struct TileMapStmt {
  std::vector<Ident> grid;
  std::vector<SizeAtom> tile_shape;
  Ident fn;
  Span span{};
};

struct KernelDecl {
  Ident name;
  std::vector<TensorParamNode> tensors;
  std::vector<ConstParamNode> const_params;
  Ident block_name;
  std::vector<Ident> block_coords;
  std::vector<AssignStmt> assigns;
  std::vector<StoreStmt> stores;
  std::optional<TileMapStmt> tile_map;
  Span span{};
};

struct SyntaxModule {
  std::vector<PayloadDecl> payloads;
  std::optional<KernelDecl> kernel;
  std::vector<Issue> diagnostics;
};

// Editor / LSP semantic table populated alongside SymbolicProgram.
enum class SymbolKind { tensor, payload, tile_param, scalar_param, coord, local, dim };

struct SymbolDef {
  std::string name;
  SymbolKind kind;
  Span span{};
  std::optional<SymTile> tile;
  std::optional<Role> role;
};

struct SymbolRef {
  Span span{};
  std::size_t def = 0;
};

struct SymbolIndex {
  std::vector<SymbolDef> defs;
  std::vector<SymbolRef> refs;
};

struct ElaborateResult {
  std::optional<SymbolicProgram> program;
  SymbolIndex symbols;
  std::vector<Issue> diagnostics;
};

// Pure syntax parse (never throws; collects all syntax issues with exact spans).
[[nodiscard]] SyntaxModule parse_syntax(std::string_view source);
// Lower SyntaxModule -> SymbolicProgram + SymbolIndex + symbolic diagnostics.
[[nodiscard]] ElaborateResult elaborate(const SyntaxModule& syntax);
// Convenience entrypoints for compiler / cost model / legacy callers.
[[nodiscard]] SymbolicProgram parse_template(std::string_view source);
[[nodiscard]] Kernel parse(std::string_view source, const Options& options);

}  // namespace tilefusion::pce

namespace tilefusion::pce::detail {

struct Token {
  std::string text;
  Span span{};
};

std::vector<Token> lex(std::string_view source);

// Module-private cursor shared between parser.cpp (L2) and parser_kernel.cpp (L1).
struct ParseAbort : std::exception {};

struct ParseCursor {
  std::vector<Token> tokens;
  std::size_t pos = 0;
  SyntaxModule mod{};

  const Token& cur() const { return tokens[pos]; }
  const std::string& peek() const { return cur().text; }
  Span span() const { return cur().span; }
  bool at_end() const { return peek().empty(); }
  bool has_code(std::string_view code) const;
  bool is_control() const;
  void error(const char* code, const std::string& reason, Span loc);
  [[noreturn]] void fail(const char* code, const std::string& reason);
  bool take(std::string_view tok);
  void expect(std::string_view tok);
  void keyword(std::string_view tok);
  void sync_top_level();
  void sync_line(std::size_t start_line);
  Ident parse_ident();
  DType parse_dtype();
  std::size_t parse_positive(const char* code);
  SizeAtom parse_size();
  float parse_float();
  bool parse_bool();

  void parse_list(auto item) {
    expect("(");
    while (!at_end() && peek() != ")") {
      item();
      if (!take(",")) break;
    }
    expect(")");
  }

  template <class T>
  std::array<T, 2> parse_pair(auto item) {
    std::array<T, 2> result{};
    std::size_t n = 0;
    parse_list([&] {
      if (n == 2) fail("E207", "expected a pair");
      result[n++] = item();
    });
    if (n != 2) fail("E207", "expected a pair");
    return result;
  }
};

KernelDecl parse_kernel(ParseCursor& c, Span start);

// Module-private state shared between elaborate.cpp (L2) and elaborate_kernel.cpp (L1).
struct ElabContext {
  SymbolicProgram prog{};
  ElaborateResult res{};
  std::map<std::string, std::size_t> tensors, payloads, coords;
  std::set<std::string> tile_params, scalar_params, used_scalars;
  std::map<std::string, TileParam> bound_tile_params;
  std::vector<std::size_t> tensor_defs, payload_defs, coord_defs;
  std::map<std::string, std::size_t> const_defs;
  std::vector<std::pair<std::size_t, std::pair<std::size_t, std::size_t>>> payload_val_defs;

  void add_error(const char* code, const std::string& msg, Span sp);
  std::size_t add_def(std::string name, SymbolKind kind, Span sp,
                      std::optional<SymTile> tile = std::nullopt);
  void add_ref(Span sp, std::size_t def);
  SymExtent eval_size(const SizeAtom& sz);
  void bind_tile_param(const SizeAtom& sz, const std::string& axis, Role role);
};

void elaborate_kernel(ElabContext& ctx, const KernelDecl& kd);

}  // namespace tilefusion::pce::detail
