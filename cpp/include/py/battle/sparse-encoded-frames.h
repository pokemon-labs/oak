#pragma once

#include <encode/battle/battle.h>
#include <encode/battle/policy.h>
#include <py/battle/frames.h>
#include <py/battle/target.h>

#include <string_view>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace Py::Battle {

namespace py = pybind11;

// EncodedFrames' inputs as (index, value) pairs instead of dense rows: the
// sparse Encode::Battle writers that oak's search uses. Unused slots are
// index 0, value 0, so a sum over a slot's pairs equals the dense row times
// the layer's weights (torch: F.embedding_bag(..., per_sample_weights)).
// A dead or empty slot is all zeros, as in EncodedFrames.
struct SparseEncodedFrames : public Target {
  static constexpr size_t pokemon_nnz = Encode::Battle::Pokemon::n_nonzero;
  static constexpr size_t active_nnz = Encode::Battle::Active::n_nonzero;
  static constexpr size_t moves_nnz = Encode::Battle::Moves::n_nonzero;

  py::array_t<int32_t> pokemon_idx;
  py::array_t<float> pokemon_val;
  py::array_t<int32_t> active_idx;
  py::array_t<float> active_val;
  py::array_t<int32_t> moves_idx;
  py::array_t<float> moves_val;
  py::array_t<float> hp;
  py::array_t<int64_t> choice_indices;

  SparseEncodedFrames(size_t sz) : Target{sz} {
    pokemon_idx =
        py::array_t<int32_t>(std::vector<size_t>{size, 2, 6, pokemon_nnz});
    pokemon_val =
        py::array_t<float>(std::vector<size_t>{size, 2, 6, pokemon_nnz});
    active_idx =
        py::array_t<int32_t>(std::vector<size_t>{size, 2, 1, active_nnz});
    active_val =
        py::array_t<float>(std::vector<size_t>{size, 2, 1, active_nnz});
    moves_idx =
        py::array_t<int32_t>(std::vector<size_t>{size, 2, 6, moves_nnz});
    moves_val = py::array_t<float>(std::vector<size_t>{size, 2, 6, moves_nnz});
    hp = py::array_t<float>(std::vector<size_t>{size, 2, 6, 1});
    choice_indices = py::array_t<int64_t>(std::vector<size_t>{size, 2, 9});
    clear();
  }

  void clear() {
    Target::clear();
    std::fill_n(pokemon_idx.mutable_data(), pokemon_idx.size(), 0);
    std::fill_n(pokemon_val.mutable_data(), pokemon_val.size(), 0.0f);
    std::fill_n(active_idx.mutable_data(), active_idx.size(), 0);
    std::fill_n(active_val.mutable_data(), active_val.size(), 0.0f);
    std::fill_n(moves_idx.mutable_data(), moves_idx.size(), 0);
    std::fill_n(moves_val.mutable_data(), moves_val.size(), 0.0f);
    std::fill_n(hp.mutable_data(), hp.size(), 0.0f);
    std::fill_n(choice_indices.mutable_data(), choice_indices.size(),
                int64_t(0));
  }

  // Same layout and semantics as EncodedFrames::write; every slot of the
  // frame is rewritten (zeroed first), so no clear() is needed between
  // batches.
  void write(const auto index, const pkmn_gen1_battle &b,
             const pkmn_gen1_chance_durations &d, pkmn_result result,
             const Train::Battle::CompressedFrames::Update &update,
             float terminal) {
    Target::write(index, update);
    score.mutable_data()[index] = terminal;

    int32_t *p_idx = pokemon_idx.mutable_data() + index * (12 * pokemon_nnz);
    float *p_val = pokemon_val.mutable_data() + index * (12 * pokemon_nnz);
    int32_t *a_idx = active_idx.mutable_data() + index * (2 * active_nnz);
    float *a_val = active_val.mutable_data() + index * (2 * active_nnz);
    int32_t *m_idx = moves_idx.mutable_data() + index * (12 * moves_nnz);
    float *m_val = moves_val.mutable_data() + index * (12 * moves_nnz);
    float *hp_ = hp.mutable_data() + index * 12;
    int64_t *choice_ = choice_indices.mutable_data() + index * 18;

    std::fill_n(p_idx, 12 * pokemon_nnz, 0);
    std::fill_n(p_val, 12 * pokemon_nnz, 0.0f);
    std::fill_n(a_idx, 2 * active_nnz, 0);
    std::fill_n(a_val, 2 * active_nnz, 0.0f);
    std::fill_n(m_idx, 12 * moves_nnz, 0);
    std::fill_n(m_val, 12 * moves_nnz, 0.0f);
    std::fill_n(hp_, 12, 0.0f);

    uint16_t ind[active_nnz];
    float val[active_nnz];
    const auto copy = [&](int32_t *di, float *dv, size_t n) {
      for (size_t i = 0; i < n; ++i) {
        di[i] = ind[i];
        dv[i] = val[i];
      }
    };
    const auto write_pokemon = [&](size_t s, size_t slot, const auto &poke,
                                   uint8_t sleep) {
      Encode::Battle::Pokemon::write(poke, sleep, val, ind);
      copy(p_idx + (s * 6 + slot) * pokemon_nnz,
           p_val + (s * 6 + slot) * pokemon_nnz, pokemon_nnz);
    };
    const auto write_moves = [&](size_t s, size_t slot, const auto &moves) {
      const auto n = Encode::Battle::Moves::write(moves, val, ind);
      copy(m_idx + (s * 6 + slot) * moves_nnz,
           m_val + (s * 6 + slot) * moves_nnz, n);
    };

    const auto &battle = PKMN::view(b);
    const auto &durations = PKMN::view(d);
    const auto [p1_choices, p2_choices] = PKMN::choices(b, result);

    for (auto s = 0; s < 2; ++s) {
      const auto &side = battle.sides[s];
      const auto &duration = durations.get(s);
      const auto &stored = side.stored();

      if (stored.hp != 0) {
        hp_[s * 6] = (float)stored.hp / stored.stats.hp;
        write_pokemon(s, 0, stored, duration.sleep(0));
        const auto n =
            Encode::Battle::Active::write(side.active, duration, val, ind);
        copy(a_idx + s * active_nnz, a_val + s * active_nnz, n);
        write_moves(s, 0, side.active.moves);
      }

      for (auto slot = 2; slot <= 6; ++slot) {
        const auto id = side.order[slot - 1];
        if (id == 0) {
          continue;
        }
        const auto &poke = side.pokemon[id - 1];
        if (poke.hp == 0) {
          continue;
        }
        hp_[s * 6 + slot - 1] = (float)poke.hp / poke.stats.hp;
        write_pokemon(s, slot - 1, poke, duration.sleep(slot - 1));
        write_moves(s, slot - 1, poke.moves);
      }

      std::fill_n(choice_ + s * 9, 9, Encode::Battle::Policy::n_dim);
      auto j = s ? update.p2.k : update.p1.k;
      auto &choices = s ? p2_choices : p1_choices;
      for (auto i = 0; i < j; ++i) {
        choice_[s * 9 + i] =
            Encode::Battle::Policy::get_index(battle.sides[s], choices[i]);
      }
    }
  }

  // every frame of one game (EncodedFrames::from_bytes), for checks
  static SparseEncodedFrames from_bytes(const py::bytes &data, size_t sz) {
    SparseEncodedFrames f(sz);
    std::string_view sv(data);
    Train::Battle::CompressedFrames compressed{};
    compressed.read(sv.data());
    auto battle = compressed.battle;
    auto options = PKMN::options();
    auto result = PKMN::result();
    const auto score = PKMN::score(compressed.result);
    for (size_t i = 0; i < compressed.updates.size() && i < sz; ++i) {
      const auto &update = compressed.updates[i];
      f.write(i, battle, PKMN::durations(options), result, update, score);
      result =
          PKMN::update(battle, update.p1.choice, update.p2.choice, options);
    }
    return f;
  }
};

} // namespace Py::Battle
