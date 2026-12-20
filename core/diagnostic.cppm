export module tileir.core.diagnostic;

import std;
import tileir.core.types;

export namespace tileir {

enum class ErrorCode : uint8_t {
  Ok = 0,
  InvalidIR,
  VerifyFailed,
  ParseError,
  InvalidGraph,
  BackendError,
  RuntimeError,
  OutOfRange
};

struct Diagnostic {
  ErrorCode code = ErrorCode::Ok;
  std::string message;
  int32_t op_id = -1;
  int32_t line = -1;

  std::string str() const {
    std::string out;
    if (line >= 0) out += std::format("line {}: ", line);
    if (op_id >= 0) out += std::format("[op #{}] ", op_id);
    out += message;
    return out;
  }
};

template <typename T>
using Result = std::expected<T, Diagnostic>;

inline std::unexpected<Diagnostic> make_error(ErrorCode code, std::string msg,
                                              int32_t op_id = -1,
                                              int32_t line = -1) {
  return std::unexpected<Diagnostic>(Diagnostic{code, std::move(msg), op_id, line});
}

}  // namespace tileir
