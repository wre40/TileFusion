module;
#include <tilefusion/host/execution.hpp>

module tilefusion.api;
import std;
import :state;

namespace tilefusion::api {
namespace {

const Cell* raw(const std::optional<Tensor>& x) { return x ? Access::cell(*x).get() : nullptr; }
CellPtr opt(const std::optional<Tensor>& x) { return x ? Access::cell(*x) : nullptr; }
bool wants_grad(const std::optional<Tensor>& x) { return x && x->requires_grad(); }

}  // namespace

Tensor linear(const Tensor& x, const Tensor& w, std::optional<Tensor> b) {
  auto r = Record::for_ops({Access::cell(x).get(), Access::cell(w).get(), raw(b)});
  const auto id = r->tape.linear(r->bind(Access::cell(x)), r->bind(Access::cell(w)), r->maybe(opt(b)));
  return Access::wrap(r->make_result(id, x.requires_grad() || w.requires_grad() || wants_grad(b)));
}

Tensor norm(const Tensor& x, bool center, std::optional<Tensor> w, std::optional<Tensor> b,
            double eps) {
  auto r = Record::for_ops({Access::cell(x).get(), raw(w), raw(b)});
  const auto id = r->tape.norm(r->bind(Access::cell(x)), center, r->maybe(opt(w)),
                               r->maybe(opt(b)), {eps});
  return Access::wrap(r->make_result(id, x.requires_grad() || wants_grad(w) || wants_grad(b)));
}

Tensor group_norm(const Tensor& x, Extent groups, std::optional<Tensor> w,
                  std::optional<Tensor> b, double eps) {
  auto r = Record::for_ops({Access::cell(x).get(), raw(w), raw(b)});
  const auto id = r->tape.group_norm(r->bind(Access::cell(x)), groups, r->maybe(opt(w)),
                                     r->maybe(opt(b)), {eps});
  return Access::wrap(r->make_result(id, x.requires_grad() || wants_grad(w) || wants_grad(b)));
}

Tensor rope(const Tensor& x, const Tensor& cos, const Tensor& sin) {
  auto r = Record::for_ops({Access::cell(x).get(), Access::cell(cos).get(), Access::cell(sin).get()});
  const auto id = r->tape.rope(r->bind(Access::cell(x)), r->bind(Access::cell(cos)),
                               r->bind(Access::cell(sin)));
  return Access::wrap(r->make_result(id, x.requires_grad()));
}

Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal,
                 std::optional<Tensor> mask, std::optional<double> scale) {
  auto r = Record::for_ops(
      {Access::cell(q).get(), Access::cell(k).get(), Access::cell(v).get(), raw(mask)});
  std::optional<AttentionParams> params;
  if (scale) params = AttentionParams{*scale};
  const auto id = r->tape.attention(r->bind(Access::cell(q)), r->bind(Access::cell(k)),
                                    r->bind(Access::cell(v)), causal, r->maybe(opt(mask)), params);
  const bool grad = q.requires_grad() || k.requires_grad() || v.requires_grad() || wants_grad(mask);
  return Access::wrap(r->make_result(id, grad));
}

Tensor multi_head_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                            Extent num_heads, bool causal,
                            std::optional<Tensor> cos, std::optional<Tensor> sin,
                            std::optional<double> scale) {
  auto r = Record::for_ops({Access::cell(q).get(), Access::cell(k).get(), Access::cell(v).get(),
                            raw(cos), raw(sin)});
  const auto id = r->tape.multi_head_attention(
      r->bind(Access::cell(q)), r->bind(Access::cell(k)), r->bind(Access::cell(v)),
      num_heads, causal, r->maybe(opt(cos)), r->maybe(opt(sin)), scale);
  return Access::wrap(r->make_result(id, q.requires_grad() || k.requires_grad() || v.requires_grad()));
}

Tensor embedding(const Tensor& weight, const Tensor& indices) {
  auto r = Record::for_ops({Access::cell(weight).get(), Access::cell(indices).get()});
  const auto id = r->tape.embedding(r->bind(Access::cell(weight)), r->bind(Access::cell(indices)));
  return Access::wrap(r->make_result(id, weight.requires_grad()));
}

Tensor cross_entropy_loss(const Tensor& logits, const Tensor& targets) {
  auto r = Record::for_ops({Access::cell(logits).get(), Access::cell(targets).get()});
  const auto id = r->tape.cross_entropy(r->bind(Access::cell(logits)), r->bind(Access::cell(targets)));
  return Access::wrap(r->make_result(id, logits.requires_grad()));
}

Tensor log_softmax(const Tensor& x) {
  auto r = Record::for_ops({Access::cell(x).get()});
  return Access::wrap(r->make_result(r->tape.log_softmax(r->bind(Access::cell(x))), x.requires_grad()));
}

Tensor argmax_rows(const Tensor& x) {
  auto r = Record::for_ops({Access::cell(x).get()});
  return Access::wrap(r->make_result(r->tape.argmax_rows(r->bind(Access::cell(x))), false));
}

}  // namespace tilefusion::api
