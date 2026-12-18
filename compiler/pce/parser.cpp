module tilefusion.pce;
import std;

namespace tilefusion::pce {
namespace detail {

namespace {
bool is_letter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
bool is_digit(char c) { return c >= '0' && c <= '9'; }
}  // namespace

bool ParseCursor::has_code(std::string_view code) const {
  return std::ranges::any_of(mod.diagnostics, [&](const Issue& i) { return i.code == code; });
}

bool ParseCursor::is_control() const {
  return peek() == "if" || peek() == "for" || peek() == "while" || peek() == "break" ||
         peek() == "continue" || peek() == "else";
}

void ParseCursor::error(const char* code, const std::string& reason, Span loc) {
  mod.diagnostics.push_back(
      {code, "line " + std::to_string(loc.line) + ": " + reason + " near `" + peek() + "`", loc});
}

void ParseCursor::fail(const char* code, const std::string& reason) {
  error(code, reason, span());
  throw ParseAbort{};
}

bool ParseCursor::take(std::string_view tok) {
  if (peek() != tok) return false;
  ++pos;
  return true;
}

void ParseCursor::expect(std::string_view tok) {
  if (!take(tok)) fail("E000", "expected " + std::string(tok));
}

void ParseCursor::keyword(std::string_view tok) {
  expect(tok);
  expect("=");
}

void ParseCursor::sync_top_level() {
  while (!at_end() && peek() != "@") ++pos;
}

void ParseCursor::sync_line(std::size_t start_line) {
  while (!at_end() && cur().span.line == start_line && peek() != "@" && peek() != "tile_map")
    ++pos;
}

Ident ParseCursor::parse_ident() {
  if (at_end() || !is_letter(peek().front())) fail("E000", "expected identifier");
  const auto tok = tokens[pos++];
  return {tok.text, tok.span};
}

DType ParseCursor::parse_dtype() {
  if (take("f32")) return DType::f32;
  if (take("f16")) return DType::f16;
  if (take("bf16")) return DType::bf16;
  if (peek() == "i4") fail("E203", "packed i4 must be unpacked before arithmetic");
  fail("E502", "unsupported dtype");
}

std::size_t ParseCursor::parse_positive(const char* code) {
  std::size_t val = 0;
  const auto end = peek().data() + peek().size();
  const auto [ptr, ec] = std::from_chars(peek().data(), end, val);
  if (ec != std::errc{} || ptr != end || !val) fail(code, "expected positive integer");
  ++pos;
  return val;
}

SizeAtom ParseCursor::parse_size() {
  const auto loc = span();
  if (!at_end() && is_digit(peek().front())) {
    if (parse_positive("E201") != 1) fail("E601", "literal tile size > 1");
    return {"", 1, loc};
  }
  if (at_end() || !is_letter(peek().front())) fail("E201", "expected static tile size");
  auto id = parse_ident();
  return {std::move(id.text), 1, id.span};
}

float ParseCursor::parse_float() {
  const bool neg = take("-");
  if (take("inf")) {
    return neg ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
  }
  float val = 0;
  const auto end = peek().data() + peek().size();
  const auto [ptr, ec] = std::from_chars(peek().data(), end, val);
  if (ec != std::errc{} || ptr != end || !std::isfinite(val)) fail("E000", "expected finite float");
  ++pos;
  return neg ? -val : val;
}

bool ParseCursor::parse_bool() {
  if (take("True")) return true;
  expect("False");
  return false;
}

}  // namespace detail

namespace {

using detail::ParseAbort;
using detail::ParseCursor;

bool is_digit(char c) { return c >= '0' && c <= '9'; }

TileTypeNode parse_tile_type(ParseCursor& c) {
  const auto loc = c.span();
  if (c.peek() == "Tensor") c.fail("E104", "Tensor handle in payload");
  c.expect("Tile");
  c.expect("[");
  auto rows = c.parse_size();
  c.expect(",");
  auto cols = c.parse_size();
  c.expect(",");
  auto dt = c.parse_dtype();
  c.expect("]");
  return {{std::move(rows), std::move(cols)}, dt, loc};
}

std::unique_ptr<L2Expr> parse_l2_expr(ParseCursor& c, int prec = 0, int depth = 0) {
  if (depth > 64) c.fail("E000", "expression nesting limit");
  auto node = std::make_unique<L2Expr>();
  node->span = c.span();
  if (!c.at_end() && (is_digit(c.peek().front()) || c.peek() == "-")) {
    node->kind = L2Expr::Kind::literal;
    node->literal = c.parse_float();
  } else if (c.take("dim_scalar")) {
    node->kind = L2Expr::Kind::dim_scalar;
    c.expect("(");
    node->text = c.parse_ident().text;
    c.expect(")");
  } else if (c.take("cast")) {
    node->kind = L2Expr::Kind::cast;
    c.expect("(");
    node->args.push_back(parse_l2_expr(c, 0, depth + 1));
    c.expect(",");
    node->cast_dtype = c.parse_dtype();
    c.expect(")");
  } else if (c.take("(")) {
    node = parse_l2_expr(c, 0, depth + 1);
    c.expect(")");
  } else {
    auto id = c.parse_ident();
    if (c.peek() == "(") {
      node->kind = L2Expr::Kind::call;
      node->text = std::move(id.text);
      node->span = id.span;
      c.parse_list([&] { node->args.push_back(parse_l2_expr(c, 0, depth + 1)); });
    } else {
      node->kind = L2Expr::Kind::ident;
      node->text = std::move(id.text);
      node->span = id.span;
    }
  }
  for (;;) {
    if (c.peek() == "." || c.peek() == "[" || c.is_control())
      c.fail("E104", "illegal payload operation");
    const auto op = c.peek();
    const int level = (op == "+" || op == "-") ? 1 : (op == "*" || op == "/") ? 2 : 0;
    if (level <= prec) return node;
    const auto op_span = c.span();
    ++c.pos;
    auto rhs = parse_l2_expr(c, level, depth + 1);
    auto bin = std::make_unique<L2Expr>();
    bin->kind = L2Expr::Kind::binary;
    bin->span = op_span;
    bin->text = op;
    bin->args.push_back(std::move(node));
    bin->args.push_back(std::move(rhs));
    node = std::move(bin);
  }
}

std::optional<PayloadDecl> parse_payload(ParseCursor& c, Span start) {
  try {
    PayloadDecl fn{};
    fn.span = start;
    c.expect("def");
    fn.name = c.parse_ident();
    c.parse_list([&] {
      auto pname = c.parse_ident();
      c.expect(":");
      fn.params.emplace_back(std::move(pname), parse_tile_type(c));
    });
    c.expect("-");
    c.expect(">");
    if (c.peek() == "(") {
      c.parse_list([&] { fn.result_types.push_back(parse_tile_type(c)); });
      if (fn.result_types.empty()) c.fail("E204", "empty payload return tuple");
    } else {
      fn.result_types.push_back(parse_tile_type(c));
    }
    c.expect(":");
    while (!c.at_end() && !c.take("return")) {
      if (c.peek() == "@") c.fail("E000", "missing return in payload");
      const auto line = c.cur().span.line;
      try {
        if (c.is_control()) c.fail("E104", "control flow in payload");
        auto target = c.parse_ident();
        if (!c.take("=")) c.fail("E104", "expected pure SSA assignment");
        auto val = parse_l2_expr(c);
        fn.stmts.push_back({std::move(target), std::move(val), target.span});
      } catch (const ParseAbort&) {
        c.sync_line(line);
      }
    }
    if (fn.result_types.size() > 1) {
      c.parse_list([&] { fn.returns.push_back(parse_l2_expr(c)); });
    } else {
      fn.returns.push_back(parse_l2_expr(c));
    }
    return fn;
  } catch (const ParseAbort&) {
    return std::nullopt;
  }
}

}  // namespace

SyntaxModule parse_syntax(std::string_view source) {
  ParseCursor c{detail::lex(source)};
  while (!c.at_end()) {
    if (c.peek() == "@") {
      const auto start = c.span();
      ++c.pos;
      if (c.take("tile_payload")) {
        if (auto p = parse_payload(c, start)) c.mod.payloads.push_back(std::move(*p));
        else c.sync_top_level();
      } else if (c.take("tile_kernel")) {
        if (c.mod.kernel) {
          c.error("E000", "duplicate @tile_kernel", start);
          c.sync_top_level();
        } else {
          c.mod.kernel = detail::parse_kernel(c, start);
          if (!c.at_end()) {
            c.error("E000", "trailing tokens after tile_map", c.span());
            break;
          }
        }
      } else {
        c.error("E000", "expected tile_payload or tile_kernel", c.span());
        c.sync_top_level();
      }
    } else {
      c.error("E000", "expected @tile_payload or @tile_kernel", c.span());
      c.sync_top_level();
    }
  }
  if (!c.mod.kernel && !c.has_code("E000")) c.error("E000", "expected @tile_kernel", c.span());
  return std::move(c.mod);
}

}  // namespace tilefusion::pce
