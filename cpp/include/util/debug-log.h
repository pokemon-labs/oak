#pragma once

#include <libpkmn/layout.h>
#include <libpkmn/pkmn.h>

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

template <size_t log_size = 256> struct DebugLog {
  static constexpr auto header_size = 8 + PKMN_GEN1_BATTLE_SIZE;
  static constexpr auto frame_size = log_size + PKMN_GEN1_BATTLE_SIZE + 3;

  using Header = std::array<uint8_t, header_size>;
  using Frame = std::array<uint8_t, frame_size>;

  Header header;
  std::array<uint8_t, log_size> log_buffer{};
  std::vector<Frame> frames;

  void set_header(const pkmn_gen1_battle &battle) {
    header[0] = 1;
    header[1] = 1;
    header[2] = log_size % 256;
    header[3] = log_size / 256;
    std::memset(header.data() + 4, 0, 4);
    std::memcpy(header.data() + 8, battle.bytes, PKMN_GEN1_BATTLE_SIZE);
  }

  pkmn_result update(auto &battle, const auto c1, const auto c2,
                     auto &options) {
    pkmn_gen1_log_options log_options{log_buffer.data(), log_size};
    pkmn_gen1_battle_options_set(&options, &log_options, nullptr, nullptr);
    const auto result = PKMN::update(battle, c1, c2, options, false);

    frames.emplace_back();
    auto *frame_data = frames.back().data();
    std::memcpy(frame_data, log_buffer.data(), log_size);
    frame_data += log_size;
    std::memcpy(frame_data, std::bit_cast<pkmn_gen1_battle *>(&battle)->bytes,
                PKMN_GEN1_BATTLE_SIZE);
    frame_data += PKMN_GEN1_BATTLE_SIZE;
    frame_data[0] = result;
    frame_data[1] = c1;
    frame_data[2] = c2;

    return result;
  }

  void save_data_to_path(std::string path = "") const {
    if (path.empty()) {
      uint64_t seed = 0;
      if (!frames.empty()) {
        std::memcpy(&seed,
                    frames.front().data() + log_size +
                        PKMN::Layout::Offsets::Battle::rng,
                    sizeof(seed));
      }
      path = (std::filesystem::current_path() / "logs" / std::to_string(seed))
                 .string();
    }
    std::fstream file;
    file.open(path, std::ios::binary | std::ios::app);
    file.write(std::bit_cast<const char *>(header.data()), header_size);
    for (const auto &frame : frames) {
      file.write(std::bit_cast<const char *>(frame.data()), frame_size);
    }
    file.close();
  }
};
