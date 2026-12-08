// History sampler for legacy causal (rby4) MMD rollout search: thin tokenizing
// visitors over Determinize::Sampler::world (foe's history) and
// Determinize::Sampler::walk (our own history under a resampled type).

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <determinize/sampler.h>
#include <encode/tokens/tokens.h>

namespace Search::MMD {

// A player's summaries: summary i is tokens [ends[i - 1], ends[i]) (from 0)
// and requests[i]. The last is the decision now unless the player waits;
// tokens past the last end then join its next one.
struct History {
  std::vector<Encode::Tokens::Token> tokens;
  std::vector<uint32_t> ends;
  std::vector<Showdown::RequestData> requests;
};

// One determinized world plus the foe's tokenized history.
struct Sample : History, Determinize::World {};

// Determinize::Sampler with tokenized histories for both foe types (`sample`)
// and resampled own types (`own`).
class Sampler : public Determinize::Sampler {
public:
  using Determinize::Sampler::Sampler;

  Sample sample(const Determinize::Guess &g,
                const Showdown::RequestData &our_req,
                std::span<const uint8_t, 6> our_pub_slots,
                std::span<const std::vector<Showdown::Obs>> updates,
                std::span<const Showdown::Bookkeeping> after, uint64_t seed,
                bool randomize = true) const {
    Sample out;
    Visit visit{out, foe()};
    static_cast<Determinize::World &>(out) = world(
        g, our_req, our_pub_slots, updates, after, seed, randomize, visit);
    return out;
  }

  History own(const Determinize::Guess &g,
              std::span<const std::vector<Showdown::Obs>> updates,
              std::span<const Showdown::Bookkeeping> after) const {
    History out;
    Visit visit{out, target()};
    Determinize::Sampler::walk(g, updates, after, visit);
    return out;
  }

private:
  struct Visit {
    History &h;
    uint8_t viewer;
    void update(std::span<const Showdown::Obs> obs) {
      Encode::Tokens::tokenize(obs, viewer, h.tokens);
    }
    void request(const Showdown::RequestData &r) {
      h.requests.push_back(r);
      h.ends.push_back(uint32_t(h.tokens.size()));
    }
  };
};

} // namespace Search::MMD
