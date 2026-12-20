module tileir.ir.parser;

import std;
import tileir.ir.builder;

namespace tileir {

namespace {

class Parser {
 public:
  explicit Parser(std::string_view src) : src_(src) {}

  Result<KernelIR> parse_kernel() {
    skip_ws();
    if (!consume_kw("kernel")) return err("expected 'kernel'");
    if (!consume_char('@')) return err("expected '@' before kernel name");
    auto name = parse_ident();
    if (!name) return std::unexpected(name.error());

    KernelIR ir;
    ir.name = *name;
    IRBuilder b(ir);

    if (!consume_char('(')) return err("expected '('");
    skip_ws();
    if (!peek_char(')')) {
      while (true) {
        bool is_write = consume_kw("mut");
        if (!consume_char('%')) return err("expected '%' for param name");
        auto pname = parse_ident();
        if (!pname) return std::unexpected(pname.error());
        if (!consume_char(':')) return err("expected ':'");
        auto ty = parse_type();
        if (!ty) return std::unexpected(ty.error());
        DType storage_dt = ty->dtype;
        bool explicit_st = false;
        if (consume_kw("as")) {
          auto sdt = parse_dtype();
          if (!sdt) return std::unexpected(sdt.error());
          storage_dt = *sdt;
          explicit_st = true;
        }
        uint32_t pid = b.add_param(*pname, ty->shape, ty->dtype, is_write, storage_dt, explicit_st);
        params_[*pname] = pid;
        skip_ws();
        if (!consume_char(',')) break;
      }
    }
    if (!consume_char(')')) return err("expected ')'");

    skip_ws();
    if (consume_kw("scalars")) {
      if (!consume_char('=')) return err("expected '=' after scalars");
      if (!consume_char('[')) return err("expected '['");
      skip_ws();
      if (!peek_char(']')) {
        while (true) {
          auto sname = parse_ident();
          if (!sname) return std::unexpected(sname.error());
          scalars_[*sname] = b.add_scalar(*sname);
          skip_ws();
          if (!consume_char(',')) break;
        }
      }
      if (!consume_char(']')) return err("expected ']'");
    }

    if (!consume_char('{')) return err("expected '{'");
    if (auto r = parse_region(b); !r) return std::unexpected(r.error());
    if (!consume_char('}')) return err("expected '}'");
    return ir;
  }

 private:
  std::unexpected<Diagnostic> err(std::string msg) const {
    return make_error(ErrorCode::ParseError, std::move(msg), -1, line_);
  }

  void skip_ws() {
    while (pos_ < src_.size()) {
      char c = src_[pos_];
      if (c == '\n') { ++line_; ++pos_; }
      else if (c == ' ' || c == '\t' || c == '\r') { ++pos_; }
      else if (c == '/' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '/') {
        while (pos_ < src_.size() && src_[pos_] != '\n') ++pos_;
      } else {
        break;
      }
    }
  }

  bool peek_char(char c) {
    skip_ws();
    return pos_ < src_.size() && src_[pos_] == c;
  }

  bool consume_char(char c) {
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == c) { ++pos_; return true; }
    return false;
  }

  bool is_ident_char(char c) const {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-';
  }

  bool consume_kw(std::string_view kw) {
    skip_ws();
    if (src_.substr(pos_).starts_with(kw)) {
      size_t end = pos_ + kw.size();
      if (end == src_.size() || !is_ident_char(src_[end])) {
        pos_ = end;
        return true;
      }
    }
    return false;
  }

  Result<std::string> parse_ident() {
    skip_ws();
    size_t start = pos_;
    while (pos_ < src_.size() && is_ident_char(src_[pos_])) ++pos_;
    if (pos_ == start) return err("expected identifier");
    return std::string(src_.substr(start, pos_ - start));
  }

  Result<int32_t> parse_i32() {
    skip_ws();
    size_t start = pos_;
    if (pos_ < src_.size() && (src_[pos_] == '-' || src_[pos_] == '+')) ++pos_;
    while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    if (pos_ == start) return err("expected integer");
    int32_t val = 0;
    auto [ptr, ec] = std::from_chars(src_.data() + start, src_.data() + pos_, val);
    if (ec != std::errc{}) return err("invalid integer literal");
    return val;
  }

  Result<float> parse_f32() {
    skip_ws();
    size_t start = pos_;
    while (pos_ < src_.size()) {
      char c = src_[pos_];
      if (std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '+' ||
          c == '.' || c == 'e' || c == 'E') {
        ++pos_;
      } else {
        break;
      }
    }
    if (pos_ == start) return err("expected float literal");
    std::string tok(src_.substr(start, pos_ - start));
    try {
      return std::stof(tok);
    } catch (...) {
      return err("invalid float literal: " + tok);
    }
  }

  Result<DType> parse_dtype() {
    auto id = parse_ident();
    if (!id) return std::unexpected(id.error());
    if (*id == "f32") return DType::F32;
    if (*id == "i32") return DType::I32;
    if (*id == "bf16") return DType::BF16;
    if (*id == "f16") return DType::F16;
    if (*id == "i64") return DType::I64;
    if (*id == "u16") return DType::U16;
    if (*id == "u8") return DType::U8;
    if (*id == "index") return DType::Index;
    return err("unknown dtype: " + *id);
  }

  Result<Shape> parse_shape() {
    if (!consume_char('[')) return err("expected '[' for shape");
    Shape sh;
    while (true) {
      auto d = parse_i32();
      if (!d) return std::unexpected(d.error());
      sh.push_back(*d);
      skip_ws();
      if (pos_ < src_.size() && (src_[pos_] == 'x' || src_[pos_] == ',')) { ++pos_; continue; }
      break;
    }
    if (!consume_char(']')) return err("expected ']'");
    return sh;
  }

  Result<TileType> parse_type() {
    auto dt = parse_dtype();
    if (!dt) return std::unexpected(dt.error());
    Shape sh{1};
    if (pos_ < src_.size() && src_[pos_] == '[') {
      auto s = parse_shape();
      if (!s) return std::unexpected(s.error());
      sh = *s;
    }
    return TileType{sh, *dt, *dt};
  }

  Result<std::string> parse_ssa_name() {
    if (!consume_char('%')) return err("expected '%'");
    return parse_ident();
  }

  Result<ValId> parse_ssa_use() {
    auto name = parse_ssa_name();
    if (!name) return std::unexpected(name.error());
    auto it = vals_.find(*name);
    if (it == vals_.end()) return err("undefined SSA value %" + *name);
    return it->second;
  }

  Result<uint32_t> parse_param_ref() {
    auto name = parse_ssa_name();
    if (!name) return std::unexpected(name.error());
    auto it = params_.find(*name);
    if (it == params_.end()) return err("undefined buffer param %" + *name);
    return it->second;
  }

  Result<int32_t> parse_scalar_ref() {
    if (!consume_char('@')) return err("expected '@'");
    auto name = parse_ident();
    if (!name) return std::unexpected(name.error());
    auto it = scalars_.find(*name);
    if (it == scalars_.end()) return err("undefined scalar @" + *name);
    return it->second;
  }

  Result<void> parse_region(IRBuilder& b) {
    while (true) {
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] == '}') return {};
      if (auto r = parse_stmt(b); !r) return r;
    }
  }

  Result<void> parse_stmt(IRBuilder& b) {
    if (consume_kw("map")) {
      Scope sc = Scope::Logical;
      if (consume_char('<')) {
        auto s = parse_ident();
        if (!s) return std::unexpected(s.error());
        if (*s == "block") sc = Scope::Block;
        else if (*s == "device") sc = Scope::Device;
        else if (*s == "warp") sc = Scope::Warp;
        else if (*s == "lane") sc = Scope::Lane;
        if (!consume_char('>')) return err("expected '>'");
      }
      if (!consume_char('[')) return err("expected '[' for map grid");
      ShapeSpec grid;
      while (true) {
        if (peek_char('@')) {
          auto sid = parse_scalar_ref();
          if (!sid) return std::unexpected(sid.error());
          if (!consume_char('<') || !consume_char('=')) return err("expected '<='");
          auto mv = parse_i32();
          if (!mv) return std::unexpected(mv.error());
          grid.push_back(sym_dim(*mv, *sid));
        } else {
          auto mv = parse_i32();
          if (!mv) return std::unexpected(mv.error());
          grid.push_back(static_dim(*mv));
        }
        if (!consume_char(',')) break;
      }
      if (!consume_char(']')) return err("expected ']'");
      if (!consume_char('{')) return err("expected '{'");
      b.begin_map(grid, sc);
      if (auto r = parse_region(b); !r) return r;
      b.end_map();
      if (!consume_char('}')) return err("expected '}'");
      return {};
    }

    if (peek_char('(') || consume_kw("for")) {
      std::vector<std::string> out_names;
      if (consume_char('(')) {
        while (true) {
          auto nm = parse_ssa_name();
          if (!nm) return std::unexpected(nm.error());
          if (!consume_char(':')) return err("expected ':'");
          auto ty = parse_type();
          if (!ty) return std::unexpected(ty.error());
          out_names.push_back(*nm);
          if (!consume_char(',')) break;
        }
        if (!consume_char(')') || !consume_char('=')) return err("expected ') ='");
        if (!consume_kw("for")) return err("expected 'for'");
      }
      if (!consume_char('[')) return err("expected '['");
      auto lb = parse_i32();
      if (!lb) return std::unexpected(lb.error());
      if (!consume_char('.') || !consume_char('.')) return err("expected '..'");
      ValId ub_val = kInvalidVal;
      int32_t ub = *lb + 1;
      if (peek_char('%')) {
        auto uv = parse_ssa_use();
        if (!uv) return std::unexpected(uv.error());
        ub_val = *uv;
      } else {
        auto u = parse_i32();
        if (!u) return std::unexpected(u.error());
        ub = *u;
      }
      if (!consume_kw("step")) return err("expected 'step'");
      auto step = parse_i32();
      if (!step) return std::unexpected(step.error());
      if (!consume_char(']')) return err("expected ']'");

      std::vector<std::string> iter_names;
      SmallVec<ValId, 4> init_args;
      if (consume_kw("iter")) {
        if (!consume_char('(')) return err("expected '('");
        while (true) {
          auto nm = parse_ssa_name();
          if (!nm) return std::unexpected(nm.error());
          if (!consume_char(':')) return err("expected ':'");
          auto ty = parse_type();
          if (!ty) return std::unexpected(ty.error());
          if (!consume_char('=')) return err("expected '='");
          auto iv = parse_ssa_use();
          if (!iv) return std::unexpected(iv.error());
          iter_names.push_back(*nm);
          init_args.push_back(*iv);
          if (!consume_char(',')) break;
        }
        if (!consume_char(')')) return err("expected ')'");
      }
      if (!consume_char('{')) return err("expected '{'");
      ForHandle fh = (ub_val != kInvalidVal)
                         ? b.begin_for(*lb, ub_val, *step, init_args)
                         : b.begin_for(*lb, ub, *step, init_args);
      for (size_t i = 0; i < iter_names.size(); ++i) vals_[iter_names[i]] = fh.iter_args[i];
      if (auto r = parse_region(b); !r) return r;
      b.end_for();
      if (!consume_char('}')) return err("expected '}'");
      for (size_t i = 0; i < out_names.size(); ++i) vals_[out_names[i]] = fh.outputs[i];
      return {};
    }

    if (consume_kw("yield")) {
      SmallVec<ValId, 4> ys;
      if (peek_char('%')) {
        while (true) {
          auto v = parse_ssa_use();
          if (!v) return std::unexpected(v.error());
          ys.push_back(*v);
          if (!consume_char(',')) break;
        }
      }
      b.emit_yield(ys);
      return {};
    }

    if (consume_kw("alloc")) {
      auto nm = parse_ssa_name();
      if (!nm) return std::unexpected(nm.error());
      if (!consume_char(':')) return err("expected ':'");
      auto ty = parse_type();
      if (!ty) return std::unexpected(ty.error());
      params_[*nm] = b.emit_alloc(*nm, ty->shape, ty->dtype);
      return {};
    }

    if (consume_kw("barrier.block")) { b.emit_barrier(Scope::Block); return {}; }
    if (consume_kw("barrier.warp")) { b.emit_barrier(Scope::Warp); return {}; }

    if (consume_kw("store")) {
      auto pid = parse_param_ref();
      if (!pid) return std::unexpected(pid.error());
      ValId off = kInvalidVal, cr = kInvalidVal, cc = kInvalidVal;
      bool coord_addr = false;
      if (consume_char('[')) {
        auto v1 = parse_ssa_use();
        if (!v1) return std::unexpected(v1.error());
        if (consume_char('+')) {
          off = *v1;
          auto vr = parse_ssa_use(); if (!vr) return std::unexpected(vr.error());
          if (!consume_char(',')) return err("expected ','");
          auto vc = parse_ssa_use(); if (!vc) return std::unexpected(vc.error());
          cr = *vr; cc = *vc; coord_addr = true;
        } else if (consume_char(',')) {
          auto vc = parse_ssa_use(); if (!vc) return std::unexpected(vc.error());
          cr = *v1; cc = *vc; coord_addr = true;
        } else {
          off = *v1;
        }
        if (!consume_char(']')) return err("expected ']'");
      }
      Shape tile_sh;
      Strides strides;
      if (consume_kw("tile")) {
        if (!consume_char('=')) return err("expected '='");
        auto s = parse_shape();
        if (!s) return std::unexpected(s.error());
        tile_sh = *s;
      }
      if (consume_kw("strides")) {
        if (!consume_char('=')) return err("expected '='");
        auto s = parse_shape();
        if (!s) return std::unexpected(s.error());
        strides = *s;
      }
      if (!consume_char('<') || !consume_char('-')) return err("expected '<-'");
      auto val = parse_ssa_use();
      if (!val) return std::unexpected(val.error());
      ValId br = kInvalidVal, bc = kInvalidVal, mask = kInvalidVal;
      int32_t sbr = -1, sbc = -1;
      if (consume_kw("bounds")) {
        if (!consume_char('=') || !consume_char('(')) return err("expected '=('");
        if (consume_char('<')) {
          auto b1 = parse_i32(); if (!b1) return std::unexpected(b1.error());
          if (!consume_char(',') || !consume_char('<')) return err("expected ', <'");
          auto b2 = parse_i32(); if (!b2) return std::unexpected(b2.error());
          if (!consume_char(')')) return err("expected ')'");
          sbr = *b1; sbc = *b2;
        } else {
          auto v1 = parse_ssa_use(); if (!v1) return std::unexpected(v1.error());
          if (!consume_char('<')) return err("expected '<'");
          if (peek_char('%')) {
            auto v2 = parse_ssa_use(); if (!v2) return std::unexpected(v2.error());
            if (!consume_char(',')) return err("expected ','");
            auto v3 = parse_ssa_use(); if (!v3) return std::unexpected(v3.error());
            if (!consume_char('<')) return err("expected '<'");
            auto v4 = parse_ssa_use(); if (!v4) return std::unexpected(v4.error());
            cr = *v1; br = *v2; cc = *v3; bc = *v4;
          } else {
            auto b1 = parse_i32(); if (!b1) return std::unexpected(b1.error());
            if (!consume_char(',')) return err("expected ','");
            auto v3 = parse_ssa_use(); if (!v3) return std::unexpected(v3.error());
            if (!consume_char('<')) return err("expected '<'");
            auto b2 = parse_i32(); if (!b2) return std::unexpected(b2.error());
            cr = *v1; sbr = *b1; cc = *v3; sbc = *b2;
          }
          if (!consume_char(')')) return err("expected ')'");
        }
      }
      if (consume_kw("mask")) {
        if (!consume_char('=')) return err("expected '='");
        auto m = parse_ssa_use(); if (!m) return std::unexpected(m.error());
        mask = *m;
      }
      if (!tile_sh.empty()) {
        if (coord_addr) {
          b.emit_store_tile_coords(*pid, cr, cc, *val, tile_sh, strides, sbr, sbc, off, mask);
          if (br != kInvalidVal) {
            auto& sop = b.ir().ops.back().as<StoreOp>();
            sop.bound_r = br; sop.bound_c = bc;
          }
        } else if (cr != kInvalidVal) {
          b.emit_store_tile_2d(*pid, off, *val, tile_sh, strides, cr, cc, br, bc, mask);
          if (sbr > 0) {
            auto& sop = b.ir().ops.back().as<StoreOp>();
            sop.static_bound_r = sbr; sop.static_bound_c = sbc;
          }
        } else {
          b.emit_store_tile(*pid, off, *val, tile_sh, strides, mask);
        }
      } else if (off != kInvalidVal) {
        b.emit_store_at(*pid, off, *val, mask);
      } else {
        b.emit_store(*pid, *val, strides.empty() ? Strides{1} : strides);
      }
      return {};
    }

    std::optional<AtomicOp> aop;
    if (consume_kw("atomic_add")) aop = AtomicOp::Add;
    else if (consume_kw("atomic_max")) aop = AtomicOp::Max;
    else if (consume_kw("atomic_min")) aop = AtomicOp::Min;
    else if (consume_kw("atomic_exch")) aop = AtomicOp::Exch;
    if (aop) {
      auto pid = parse_param_ref(); if (!pid) return std::unexpected(pid.error());
      if (!consume_char('[')) return err("expected '['");
      auto off = parse_ssa_use(); if (!off) return std::unexpected(off.error());
      if (!consume_char(']') || !consume_char('+') || !consume_char('=')) return err("expected ']+='");
      auto val = parse_ssa_use(); if (!val) return std::unexpected(val.error());
      ValId mask = kInvalidVal;
      if (consume_kw("mask")) {
        if (!consume_char('=')) return err("expected '='");
        auto m = parse_ssa_use(); if (!m) return std::unexpected(m.error());
        mask = *m;
      }
      b.emit_atomic_rmw(*aop, *pid, *off, *val, mask);
      return {};
    }

    // Value-producing statement: %name: type = opcode ...
    auto lhs = parse_ssa_name();
    if (!lhs) return std::unexpected(lhs.error());
    if (!consume_char(':')) return err("expected ':'");
    auto ty = parse_type();
    if (!ty) return std::unexpected(ty.error());
    if (!consume_char('=')) return err("expected '='");

    auto opcode = parse_ident();
    if (!opcode) return std::unexpected(opcode.error());

    ValId res = kInvalidVal;
    if (*opcode == "index") {
      if (!consume_kw("dim") || !consume_char('=')) return err("expected 'dim='");
      auto d = parse_i32(); if (!d) return std::unexpected(d.error());
      int32_t sc = 1;
      if (consume_char('*')) {
        auto sv = parse_i32(); if (!sv) return std::unexpected(sv.error());
        sc = *sv;
      }
      res = b.emit_index(*d, sc);
    } else if (*opcode == "const" || *opcode == "const.f32" || *opcode == "const.i32" || *opcode == "const.index") {
      const bool is_int = (*opcode == "const.i32" || *opcode == "const.index") ||
                          (*opcode == "const" && dtype_is_int(ty->dtype));
      if (!is_int) {
        auto v = parse_f32(); if (!v) return std::unexpected(v.error());
        res = (ty->shape.size() == 2) ? b.emit_const_f32_tile(*v, ty->shape) : b.emit_const_f32(*v);
      } else {
        auto v = parse_i32(); if (!v) return std::unexpected(v.error());
        int32_t sr = 0, sc = 0;
        if (consume_kw("step")) {
          if (!consume_char('=')) return err("expected '='");
          auto st = parse_shape(); if (!st) return std::unexpected(st.error());
          if (st->size() == 2) { sr = (*st)[0]; sc = (*st)[1]; }
        }
        if (ty->shape.size() == 2 && (sr != 0 || sc != 0)) {
          res = b.emit_iota_tile_2d(ty->shape, sr, sc, *v);
        } else if (ty->shape.size() == 2) {
          res = b.emit_const_i32_tile(*v, ty->shape);
        } else {
          res = (ty->dtype == DType::Index || *opcode == "const.index")
                    ? b.emit_const_index(*v) : b.emit_const_i32(*v);
        }
        if (ty->dtype == DType::Index) {
          b.ir().values[res].type.dtype = DType::Index;
          b.ir().values[res].type.storage_dtype = DType::Index;
        }
      }
    } else if (*opcode == "scalar" || *opcode == "scalar.f32" || *opcode == "scalar.i32" || *opcode == "scalar.index") {
      auto sid = parse_scalar_ref(); if (!sid) return std::unexpected(sid.error());
      const bool is_int = (*opcode == "scalar.i32" || *opcode == "scalar.index") ||
                          (*opcode == "scalar" && dtype_is_int(ty->dtype));
      if (!is_int) {
        res = b.emit_scalar_f32(*sid);
      } else {
        res = b.emit_scalar_i32(*sid);
        if (ty->dtype == DType::Index || *opcode == "scalar.index") {
          b.ir().values[res].type.dtype = DType::Index;
          b.ir().values[res].type.storage_dtype = DType::Index;
        }
      }
    } else if (*opcode == "load") {
      auto pid = parse_param_ref(); if (!pid) return std::unexpected(pid.error());
      ValId off = kInvalidVal, cr = kInvalidVal, cc = kInvalidVal;
      bool coord_addr = false;
      if (consume_char('[')) {
        auto v1 = parse_ssa_use(); if (!v1) return std::unexpected(v1.error());
        if (consume_char('+')) {
          off = *v1;
          auto vr = parse_ssa_use(); if (!vr) return std::unexpected(vr.error());
          if (!consume_char(',')) return err("expected ','");
          auto vc = parse_ssa_use(); if (!vc) return std::unexpected(vc.error());
          cr = *vr; cc = *vc; coord_addr = true;
        } else if (consume_char(',')) {
          auto vc = parse_ssa_use(); if (!vc) return std::unexpected(vc.error());
          cr = *v1; cc = *vc; coord_addr = true;
        } else {
          off = *v1;
        }
        if (!consume_char(']')) return err("expected ']'");
      }
      Shape tile_sh;
      Strides strides;
      if (consume_kw("tile")) {
        if (!consume_char('=')) return err("expected '='");
        auto s = parse_shape(); if (!s) return std::unexpected(s.error());
        tile_sh = *s;
      }
      if (consume_kw("strides")) {
        if (!consume_char('=')) return err("expected '='");
        auto s = parse_shape(); if (!s) return std::unexpected(s.error());
        strides = *s;
      }
      ValId br = kInvalidVal, bc = kInvalidVal;
      int32_t sbr = -1, sbc = -1;
      ValId mask = kInvalidVal, pad = kInvalidVal;
      if (consume_kw("bounds")) {
        if (!consume_char('=') || !consume_char('(')) return err("expected '=('");
        if (consume_char('<')) {
          auto b1 = parse_i32(); if (!b1) return std::unexpected(b1.error());
          if (!consume_char(',') || !consume_char('<')) return err("expected ', <'");
          auto b2 = parse_i32(); if (!b2) return std::unexpected(b2.error());
          if (!consume_char(')')) return err("expected ')'");
          sbr = *b1; sbc = *b2;
        } else {
          auto v1 = parse_ssa_use(); if (!v1) return std::unexpected(v1.error());
          if (!consume_char('<')) return err("expected '<'");
          if (peek_char('%')) {
            auto v2 = parse_ssa_use(); if (!v2) return std::unexpected(v2.error());
            if (!consume_char(',')) return err("expected ','");
            auto v3 = parse_ssa_use(); if (!v3) return std::unexpected(v3.error());
            if (!consume_char('<')) return err("expected '<'");
            auto v4 = parse_ssa_use(); if (!v4) return std::unexpected(v4.error());
            cr = *v1; br = *v2; cc = *v3; bc = *v4;
          } else {
            auto b1 = parse_i32(); if (!b1) return std::unexpected(b1.error());
            if (!consume_char(',')) return err("expected ','");
            auto v3 = parse_ssa_use(); if (!v3) return std::unexpected(v3.error());
            if (!consume_char('<')) return err("expected '<'");
            auto b2 = parse_i32(); if (!b2) return std::unexpected(b2.error());
            cr = *v1; sbr = *b1; cc = *v3; sbc = *b2;
          }
          if (!consume_char(')')) return err("expected ')'");
        }
      }
      if (consume_kw("mask")) {
        if (!consume_char('=')) return err("expected '='");
        auto m = parse_ssa_use(); if (!m) return std::unexpected(m.error());
        mask = *m;
      }
      if (consume_kw("pad")) {
        if (!consume_char('=')) return err("expected '='");
        auto p = parse_ssa_use(); if (!p) return std::unexpected(p.error());
        pad = *p;
      }
      if (!tile_sh.empty()) {
        if (coord_addr) {
          res = b.emit_load_tile_coords(*pid, cr, cc, tile_sh, strides, sbr, sbc, off, pad, mask);
          if (br != kInvalidVal) {
            auto& lop = b.ir().ops.back().as<LoadOp>();
            lop.bound_r = br; lop.bound_c = bc;
          }
        } else if (cr != kInvalidVal) {
          res = b.emit_load_tile_2d(*pid, off, tile_sh, strides, cr, cc, br, bc, pad, mask);
          if (sbr > 0) {
            auto& lop = b.ir().ops.back().as<LoadOp>();
            lop.static_bound_r = sbr; lop.static_bound_c = sbc;
          }
        } else {
          res = b.emit_load_tile(*pid, off, tile_sh, strides, mask, pad);
        }
      } else if (off != kInvalidVal) {
        res = b.emit_load_at(*pid, off, mask, pad);
      } else {
        res = b.emit_load(*pid, strides.empty() ? Strides{1} : strides);
      }
    } else if (opcode->starts_with("elem.")) {
      auto sub = opcode->substr(5);
      ElemOp eop = ElemOp::Add;
      if (sub == "add") eop = ElemOp::Add;
      else if (sub == "sub") eop = ElemOp::Sub;
      else if (sub == "mul") eop = ElemOp::Mul;
      else if (sub == "div") eop = ElemOp::Div;
      else if (sub == "max") eop = ElemOp::Max;
      else if (sub == "min") eop = ElemOp::Min;
      else if (sub == "neg") eop = ElemOp::Neg;
      else if (sub == "abs") eop = ElemOp::Abs;
      else if (sub == "sqrt") eop = ElemOp::Sqrt;
      else if (sub == "floor") eop = ElemOp::Floor;
      else if (sub == "cmp_gt") eop = ElemOp::CmpGt;
      else if (sub == "cmp_lt") eop = ElemOp::CmpLt;
      else if (sub == "cmp_eq") eop = ElemOp::CmpEq;
      else if (sub == "select") eop = ElemOp::Select;
      else if (sub == "fma") eop = ElemOp::Fma;
      else if (sub == "fms") eop = ElemOp::Fms;
      else if (sub == "fnma") eop = ElemOp::Fnma;
      else if (sub == "rsqrt") eop = ElemOp::Rsqrt;
      else if (sub == "exp") eop = ElemOp::Exp;
      else if (sub == "exp2") eop = ElemOp::Exp2;
      else if (sub == "log") eop = ElemOp::Log;
      else if (sub == "log2") eop = ElemOp::Log2;
      else if (sub == "sin") eop = ElemOp::Sin;
      else if (sub == "cos") eop = ElemOp::Cos;
      else if (sub == "tanh") eop = ElemOp::Tanh;
      else if (sub == "erf") eop = ElemOp::Erf;
      else return err("unknown elem op: " + *opcode);
      auto a = parse_ssa_use(); if (!a) return std::unexpected(a.error());
      ValId bv = kInvalidVal, cv = kInvalidVal;
      if (!is_unary_elem_op(eop)) {
        auto bb = parse_ssa_use(); if (!bb) return std::unexpected(bb.error());
        bv = *bb;
      }
      if (is_ternary_elem_op(eop)) {
        auto cc = parse_ssa_use(); if (!cc) return std::unexpected(cc.error());
        cv = *cc;
      }
      res = b.emit_elem(eop, *a, bv, cv);
    } else if (opcode->starts_with("int.") || opcode->starts_with("index.")) {
      auto sub = opcode->starts_with("index.") ? opcode->substr(6) : opcode->substr(4);
      IntOp iop = IntOp::Add;
      if (sub == "add") iop = IntOp::Add; else if (sub == "sub") iop = IntOp::Sub;
      else if (sub == "mul") iop = IntOp::Mul; else if (sub == "div") iop = IntOp::Div;
      else if (sub == "mod") iop = IntOp::Mod; else if (sub == "shl") iop = IntOp::Shl;
      else if (sub == "shr") iop = IntOp::Shr; else if (sub == "and") iop = IntOp::And;
      else if (sub == "or") iop = IntOp::Or; else if (sub == "xor") iop = IntOp::Xor;
      else if (sub == "min") iop = IntOp::Min; else if (sub == "max") iop = IntOp::Max;
      else if (sub == "cmp_lt") iop = IntOp::CmpLt; else if (sub == "cmp_le") iop = IntOp::CmpLe;
      else if (sub == "cmp_gt") iop = IntOp::CmpGt; else if (sub == "cmp_ge") iop = IntOp::CmpGe;
      else if (sub == "cmp_eq") iop = IntOp::CmpEq; else if (sub == "select") iop = IntOp::Select;
      else return err("unknown int op: " + *opcode);
      auto a = parse_ssa_use(); if (!a) return std::unexpected(a.error());
      auto bb = parse_ssa_use(); if (!bb) return std::unexpected(bb.error());
      ValId cv = kInvalidVal;
      if (iop == IntOp::Select) {
        auto cc = parse_ssa_use(); if (!cc) return std::unexpected(cc.error());
        cv = *cc;
      }
      res = b.emit_int_elem(iop, *a, *bb, cv);
      if (ty->dtype == DType::I32 || ty->dtype == DType::Index) { b.ir().values[res].type.dtype = ty->dtype; b.ir().values[res].type.storage_dtype = ty->dtype; }
    } else if (opcode->starts_with("cast.")) {
      auto sub = opcode->substr(5);
      CastOp cop = CastOp::FpToSi;
      if (sub == "fptosi" || sub == "f32_to_i32") cop = CastOp::FpToSi;
      else if (sub == "fptosi_round" || sub == "f32_to_i32_round") cop = CastOp::FpToSiRound;
      else if (sub == "sitofp" || sub == "i32_to_f32") cop = CastOp::SiToFp;
      else if (sub == "bitcast" || sub == "bitcast_f32_to_i32" || sub == "bitcast_i32_to_f32") cop = CastOp::BitCast;
      else return err("unknown cast op: " + *opcode);
      auto a = parse_ssa_use(); if (!a) return std::unexpected(a.error());
      res = b.emit_cast(cop, *a, ty->dtype);
    } else if (*opcode == "reduce.sum" || *opcode == "reduce.max") {
      ReduceOp rop = (*opcode == "reduce.sum") ? ReduceOp::Sum : ReduceOp::Max;
      auto a = parse_ssa_use(); if (!a) return std::unexpected(a.error());
      if (!consume_kw("axis") || !consume_char('=')) return err("expected 'axis='");
      auto ax = parse_i32(); if (!ax) return std::unexpected(ax.error());
      res = b.emit_tile_reduce(rop, *a, *ax);
    } else if (*opcode == "dot") {
      auto a = parse_ssa_use(); if (!a) return std::unexpected(a.error());
      bool ta = false;
      if (pos_ + 1 < src_.size() && src_[pos_] == '^' && src_[pos_ + 1] == 'T') { pos_ += 2; ta = true; }
      if (!consume_char('@')) return err("expected '@' in dot");
      auto bb = parse_ssa_use(); if (!bb) return std::unexpected(bb.error());
      bool tb = false;
      if (pos_ + 1 < src_.size() && src_[pos_] == '^' && src_[pos_ + 1] == 'T') { pos_ += 2; tb = true; }
      ValId acc = kInvalidVal;
      if (consume_char('+')) {
        auto c = parse_ssa_use(); if (!c) return std::unexpected(c.error());
        acc = *c;
      }
      res = b.emit_tile_dot(*a, *bb, acc, ta, tb);
    } else {
      return err("unknown opcode: " + *opcode);
    }

    vals_[*lhs] = res;
    return {};
  }

  std::string_view src_;
  size_t pos_ = 0;
  int32_t line_ = 1;
  std::unordered_map<std::string, uint32_t> params_;
  std::unordered_map<std::string, int32_t> scalars_;
  std::unordered_map<std::string, ValId> vals_;
};

}  // namespace

Result<KernelIR> parse_ir(std::string_view text) {
  Parser p(text);
  return p.parse_kernel();
}

}  // namespace tileir
