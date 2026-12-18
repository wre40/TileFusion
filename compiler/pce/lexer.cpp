module tilefusion.pce;
import std;

namespace tilefusion::pce::detail {
namespace {

bool is_letter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

}  // namespace

std::vector<Token> lex(std::string_view source) {
  std::vector<Token> tokens;
  std::size_t line = 1;
  std::size_t col = 1;
  for (std::size_t i = 0; i < source.size();) {
    const auto start = i;
    const auto start_line = line;
    const auto start_col = col;
    const char c = source[i++];
    if (c == '\n') {
      ++line;
      col = 1;
      continue;
    }
    ++col;
    if (c == ' ' || c == '\r' || c == '\t') continue;
    if (c == '#') {
      while (i < source.size() && source[i] != '\n') {
        ++i;
        ++col;
      }
      continue;
    }
    if (is_letter(c)) {
      while (i < source.size() && (is_letter(source[i]) || is_digit(source[i]))) {
        ++i;
        ++col;
      }
    } else if (is_digit(c)) {
      while (i < source.size() && (is_digit(source[i]) || source[i] == '.')) {
        ++i;
        ++col;
      }
      if (i < source.size() && (source[i] == 'e' || source[i] == 'E')) {
        ++i;
        ++col;
        if (i < source.size() && (source[i] == '+' || source[i] == '-')) {
          ++i;
          ++col;
        }
        while (i < source.size() && is_digit(source[i])) {
          ++i;
          ++col;
        }
      }
    }
    tokens.push_back({std::string(source.substr(start, i - start)),
                      Span{start, i - start, start_line, start_col}});
  }
  tokens.push_back({"", Span{source.size(), 0, line, col}});
  return tokens;
}

}  // namespace tilefusion::pce::detail
