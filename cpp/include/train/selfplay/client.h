// Showdown battle client with token, request-field, and bookkeeping-state
// encoding for causal-policy inference: extends Showdown::Client.

#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include <encode/tokens/state-tokens.h>
#include <encode/tokens/tokens.h>
#include <showdown/client.h>

namespace Train::SelfPlay {

class TokenClient : public Showdown::Client {
public:
  void feed(std::string_view message) {
    Showdown::Client::feed(message);
    take();
  }

  // As Showdown::Client::request; `fields` then encodes the request.
  bool request(std::string_view json_text) {
    const bool ask = Showdown::Client::request(json_text);
    take();
    if (json_text != "null" && !json_text.empty())
      Encode::Tokens::encode(req, fields.data());
    return ask;
  }

  // The bookkeeping state now, STATE_FIELDS int16s.
  std::array<int16_t, Encode::Tokens::STATE_FIELDS> state() const {
    std::array<int16_t, Encode::Tokens::STATE_FIELDS> out{};
    Encode::Tokens::encode_state(bookkeeping(), viewer(), out.data());
    return out;
  }

  // The tokens since the driver last took them: every update parsed since.
  std::vector<Encode::Tokens::Token> tokens;
  std::array<int16_t, Encode::Tokens::REQUEST_FIELDS> fields{};

private:
  size_t tokenized_ = 0; // updates of history() tokenized so far

  void take() {
    for (; tokenized_ < history().size(); tokenized_++) {
      Encode::Tokens::tokenize(
          std::span<const Showdown::Obs>(history()[tokenized_]), viewer(),
          tokens);
    }
  }
};

} // namespace Train::SelfPlay
