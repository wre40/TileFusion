import std;
import tilefusion.memory;

using namespace tilefusion;

namespace {

void check(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

template <class Error>
void rejects(auto run) {
  try {
    run();
  } catch (const Error&) {
    return;
  }
  throw std::runtime_error("expected memory planning error");
}

MemoryPlan chain(Dim rows) {
  GraphBuilder g;
  auto x = g.input("x", {DType::f32, {rows, 3}});
  auto a = g.emit(Op::mul, {x, x});
  auto b = g.emit(Op::add, {a, x});
  auto c = g.emit(Op::add, {b, x});
  auto d = g.emit(Op::mul, {c, c});
  return MemoryPlan(std::move(g).finish({b, d}));
}

void lifetimes() {
  const auto symbolic = chain(Dim::symbol("B"));
  const auto bound = symbolic.bind({{"B", 3}}, 16);
  check(bound == chain(3).bind({}, 16), "static and symbolic layouts differ");
  const auto& v = bound.buffers;
  check(!v[0].offset && v[0].bytes == 36, "input allocated in arena");
  check(v[1].offset == 0 && v[2].offset == 48, "same-step read/write or alignment");
  check(v[3].offset == v[1].offset, "expired slot was not reused");
  check(v[4].offset == 96 && bound.total_bytes == 144, "early output was overwritten");
  check(symbolic.bind({{"B", 1}}, 16).total_bytes == 48, "rebind retained old sizes");
  const auto empty = symbolic.bind({{"B", 0}});
  check(empty.total_bytes == 0 && !empty.buffers.back().offset, "empty tensor allocated");
  rejects<std::invalid_argument>([&] { (void)symbolic.bind(); });
  rejects<std::invalid_argument>([&] { (void)symbolic.bind({{"B", -1}}); });
  rejects<std::invalid_argument>([&] { (void)symbolic.bind({{"B", 1}}, 0); });
}

void boundaries() {
  constexpr auto max = std::numeric_limits<Extent>::max();
  auto unary = [](Shape shape) {
    GraphBuilder g;
    auto x = g.input("x", {DType::i16, std::move(shape)});
    auto y = g.emit(Op::mul, {x, x});
    return MemoryPlan(std::move(g).finish({y}));
  };
  check(unary({}).bind({}, 1).total_bytes == 2, "scalar storage");
  check(unary({max, 2, 0}).bind().total_bytes == 0, "zero extent must dominate overflow");
  rejects<std::overflow_error>([&] { (void)unary({max, 2}).bind(); });
  rejects<std::overflow_error>([&] { (void)unary({max}).bind(); });
  rejects<std::overflow_error>([&] { (void)chain(max / 12 + 1).bind({}, 1); });
}

}  // namespace

int main() try {
  lifetimes();
  boundaries();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
