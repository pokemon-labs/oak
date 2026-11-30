#include <train/battle/compressed-frames.h>
#include <util/argparse.h>
#include <util/battle-frame-buffer.h>
#include <util/cache-pool.h>
#include <util/policy.h>
#include <util/random.h>
#include <util/search.h>
#include <util/team-building.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <unistd.h>
#include <vector>

// TODO claude says max_battle not used and build_traj never written (who cares)

struct ProgramArgs : public VsArgs {
  std::optional<uint64_t> &seed = kwarg("seed", "Global program seed");
  size_t &threads =
      kwarg("threads",
            "Number of parallel eval game pairs (players swap teams) to run")
          .set_default(std::max(1u, std::thread::hardware_concurrency()));
  size_t &max_games =
      kwarg("max-games", "Number of games to play before program termination")
          .set_default(1 << 14);
  bool &save = flag("save", "Sets --dir to a timestamp");
  std::string &teams_path =
      kwarg("teams", "Path to teams file").set_default("");
  bool &mirror_match = flag("mirror-match", "Use the same teams for p1, p2");
  std::optional<std::string> &working_dir = kwarg("dir", "Save directory");
  double &print_prob =
      kwarg("print-prob", "Probabilty to print any given battle state")
          .set_default(0);
  int &max_battle_length =
      kwarg("max-battle-length",
            "Battles exceeding this many updates are dropped")
          .set_default(-1);
  int &print_interval = kwarg("print-interval", "Seconds").set_default(15);

  size_t &buffer_size =
      kwarg("buffer-size", "Size of battle buffer (Mb) before write")
          .set_default(8);
  size_t &max_build_traj =
      kwarg("max-build-traj",
            "Size of build buffer (No. of traj's) before write")
          .set_default(1 << 10);
  bool &cache_pool =
      flag("cache-pool", "Use a std::map of side caches - not appropriate for "
                         "RL but faster otherwise.");
  bool &reuse =
      flag("reuse", "Player 2 will search using Player 1's heap and output.");
};

auto inverse_sigmoid(const auto x) { return std::log(x) - std::log(1 - x); }

constexpr float elo_conversion_factor = 400.0 / std::log(10);

void print(const auto &data, const bool newline = true) {
  std::cout << data;
  if (newline) {
    std::cout << '\n';
  }
}

// Formats a duration given in microseconds as a human-readable string,
// switching from microseconds to milliseconds once the value reaches 10ms -
// same convention used in benchmark.cc (`if (microseconds >= 10000) ...`).
std::string format_duration_us(double microseconds) {
  std::ostringstream oss;
  if (microseconds >= 10000.0) {
    oss << (microseconds / 1000.0) << "ms";
  } else {
    oss << microseconds << "us";
  }
  return oss.str();
}

namespace RuntimeData {
std::atomic<bool> terminated{false};
std::atomic<bool> suspended{false};

std::atomic<size_t> score{};
std::atomic<size_t> n{};

// filenames
std::atomic<size_t> battle_buffer_counter{};
std::atomic<size_t> build_buffer_counter{};

std::atomic<size_t> match_counter{};
std::atomic<size_t> win{};
std::atomic<size_t> loss{};
std::atomic<size_t> draw{};

struct ThreadProgress {
  size_t battle_length{};
  double p1_empirical{};
  double p1_nash{};
  size_t p1_iterations{};
  double p2_empirical{};
  double p2_nash{};
  size_t p2_iterations{};
};

std::mutex progress_mutex{};
std::vector<ThreadProgress> thread_progress{};
std::atomic<size_t> thread_id{};

// Thread-safe running mean/variance accumulator (Welford's online algorithm).
struct WelfordStats {
  mutable std::mutex m{};
  size_t count{};
  double mean{};
  double m2{};

  void update(double value) {
    std::lock_guard<std::mutex> lock{m};
    ++count;
    const double delta = value - mean;
    mean += delta / count;
    const double delta2 = value - mean;
    m2 += delta * delta2;
  }

  // Thread-safe snapshot of (mean, sample variance).
  std::pair<double, double> snapshot() const {
    std::lock_guard<std::mutex> lock{m};
    return {mean, count > 1 ? m2 / (count - 1) : 0.0};
  }
};

// Mean/variance of search iterations and search duration for one agent
// (only updated when that agent actually performs a search). One instance
// per agent (p1, p2), shared across all threads - not one per thread.
struct SearchStats {
  WelfordStats iterations{};
  WelfordStats duration{};
};

SearchStats p1_search_stats{};
SearchStats p2_search_stats{};

TeamBuilding::Provider provider;

CachePool p1_cache_pool{};
CachePool p2_cache_pool{};

void print_wdl() {
  std::cout << "W D L:\n";
  std::cout << win.load() << ' ' << draw.load() << ' ' << loss.load()
            << std::endl;
}
} // namespace RuntimeData

void thread_fn(const ProgramArgs *args_ptr) {
  const auto &args = *args_ptr;
  const auto id = RuntimeData::thread_id.fetch_add(1) % args.threads;
  mt19937 device = [&args, id]() {
    mt19937 d{args.seed.value()};
    for (auto i = 0; i < id; ++i) {
      d.uniform_64();
    }
    return d.uniform_64();
  }();

  // data gen
  const size_t training_frames_target_size = args.buffer_size << 20;
  const size_t thread_frame_buffer_size = (args.buffer_size + 1) << 20;

  auto p1_battle_frame_buffer = BattleFrameBuffer{thread_frame_buffer_size};
  auto p2_battle_frame_buffer = BattleFrameBuffer{thread_frame_buffer_size};

  // These are generated slowly so a vector is fine
  std::vector<Train::Build::Trajectory> build_buffer{};

  const auto save_build_buffer_to_disk = [&build_buffer, &args]() {
    if (build_buffer.empty()) {
      return;
    }
    const auto filename =
        std::to_string(RuntimeData::build_buffer_counter.fetch_add(1)) +
        ".build.data";
    const std::filesystem::path full_path =
        std::filesystem::path{args.working_dir.value()} / filename;
    std::ofstream out(full_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      std::cerr << "Failed to open " << full_path << " for writing\n";
      return;
    }
    const size_t bytes_to_write =
        build_buffer.size() *
        Encode::Build::CompressedTrajectory<>::size_no_team;
    size_t written = 0;
    for (const auto &trajectory : build_buffer) {
      const Encode::Build::CompressedTrajectory<> traj{trajectory};
      out.write(reinterpret_cast<const char *>(&traj),
                Encode::Build::CompressedTrajectory<>::size_no_team);
      written += Encode::Build::CompressedTrajectory<>::size_no_team;
    }
    if (written != bytes_to_write) {
      std::cerr << "Short write when flushing build buffer to " << full_path
                << " (" << written << '/' << bytes_to_write << " bytes)\n";
    }
    build_buffer.clear();
  };
  const auto play = [&](auto &p1_build_traj, auto &p2_build_traj) -> int {
    const auto &p1_team = p1_build_traj.terminal;
    const auto &p2_team = p2_build_traj.terminal;
    auto battle = PKMN::battle(p1_team, p2_team, device.uniform_64());
    auto options = PKMN::options();
    auto result = PKMN::update(battle, 0, 0, options);

    assert(args.p1_eval.has_value());
    assert(args.p1_bandit.has_value());
    assert(args.p1_budget.has_value());
    assert(args.p1_policy_mode.has_value());
    assert(args.p2_eval.has_value());
    assert(args.p2_bandit.has_value());
    assert(args.p2_budget.has_value());
    assert(args.p2_policy_mode.has_value());

    auto p1_eval = Search::Parse::eval(args.p1_eval.value(),
                                       args.quantize || args.p1_quantize);
    auto p2_eval = Search::Parse::eval(args.p2_eval.value(),
                                       args.quantize || args.p2_quantize);
    auto p1_s1_cache = RuntimeData::p1_cache_pool.get(
        p1_eval, PKMN::view(battle).sides[0], args.cache_pool);
    auto p1_s2_cache = RuntimeData::p1_cache_pool.get(
        p1_eval, PKMN::view(battle).sides[1], args.cache_pool);
    auto p2_s1_cache = RuntimeData::p2_cache_pool.get(
        p2_eval, PKMN::view(battle).sides[0], args.cache_pool);
    auto p2_s2_cache = RuntimeData::p2_cache_pool.get(
        p2_eval, PKMN::view(battle).sides[1], args.cache_pool);

    const auto p1_bandit = Search::Parse::bandit(args.p1_bandit.value());
    const auto p2_bandit = Search::Parse::bandit(args.p2_bandit.value());
    const auto p1_matrix_ucb =
        args.p1_matrix_ucb.has_value()
            ? Search::Parse::matrix_ucb(p1_bandit, args.p1_matrix_ucb.value())
            : Search::MatrixUCB(p1_bandit, 0);
    const auto p2_matrix_ucb =
        args.p2_matrix_ucb.has_value()
            ? Search::Parse::matrix_ucb(p2_bandit, args.p2_matrix_ucb.value())
            : Search::MatrixUCB(p2_bandit, 0);
    const auto &p1_params =
        args.p1_matrix_ucb.has_value()
            ? static_cast<const Search::Bandit &>(p1_matrix_ucb)
            : p1_bandit;
    const auto &p2_params =
        args.p2_matrix_ucb.has_value()
            ? static_cast<const Search::Bandit &>(p2_matrix_ucb)
            : p2_bandit;

    auto p1_budget = Search::Parse::budget(args.p1_budget.value());
    auto p2_budget = Search::Parse::budget(args.p2_budget.value());

    auto p1_options = Search::Parse::options(args.p1_options.value_or(""));
    auto p2_options = Search::Parse::options(args.p2_options.value_or(""));

    const auto p1_policy_options = RuntimePolicy::Options{
        .mode = args.p1_policy_mode.or_else([&] { return args.policy_mode; })
                    .value(),
        .temp = args.p1_policy_temp.or_else([&] { return args.policy_temp; })
                    .value_or(1),
        .min = args.p1_policy_min.or_else([&] { return args.policy_min; })
                   .value_or(0)};

    const auto p2_policy_options = RuntimePolicy::Options{
        .mode = args.p2_policy_mode.or_else([&] { return args.policy_mode; })
                    .value(),
        .temp = args.p2_policy_temp.or_else([&] { return args.policy_temp; })
                    .value_or(1),
        .min = args.p2_policy_min.or_else([&] { return args.policy_min; })
                   .value_or(0)};

    auto p1_battle_frames = Train::Battle::CompressedFrames{battle};
    auto p2_battle_frames = Train::Battle::CompressedFrames{battle};

    auto adjudicator = RuntimePolicy::JointValueHistory{};
    bool adjudicated = false;
    auto adj_result = PKMN::Result::None;

    size_t updates = 0;

    // playout game
    while (!pkmn_result_type(result)) {

      {
        std::lock_guard<std::mutex> lock{RuntimeData::progress_mutex};
        RuntimeData::thread_progress[id].battle_length = updates;
      }

      while (RuntimeData::suspended.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
      }

      if (RuntimeData::terminated.load(std::memory_order_relaxed)) {
        using Ignored = int;
        return Ignored{};
      }

      const auto [p1_choices, p2_choices] = PKMN::choices(battle, result);

      const auto print_search_outputs = (device.uniform() < args.print_prob);
      const auto [p1_labels, p2_labels] = [&battle, result,
                                           print_search_outputs]() {
        if (print_search_outputs) {
          return PKMN::choice_labels(battle, result);
        }
        return std::pair<std::vector<std::string>, std::vector<std::string>>{};
      }();

      MCTS::Output p1_output{}, p2_output{};
      auto p1_heap = Search::Parse::heap(p1_params);
      auto p2_heap = Search::Parse::heap(p2_params);
      int p1_index{}, p2_index{};
      if (p1_choices.size() > 1 || args.reuse) {
        p1_output = RuntimeSearch::run(device, battle, PKMN::durations(options),
                                       p1_budget, p1_params, p1_heap, p1_eval,
                                       p1_output, p1_options, p1_s1_cache.get(),
                                       p1_s2_cache.get());
        RuntimeData::p1_search_stats.iterations.update(
            static_cast<double>(p1_output.iterations));
        RuntimeData::p1_search_stats.duration.update(
            static_cast<double>(p1_output.duration.count()));
        if (!args.reuse) {
          p1_heap.reset();
        }
        p1_index = process_and_sample(device, p1_output.p1, p1_policy_options);
        if (print_search_outputs) {
          print("P1:");
          print(MCTS::output_string(p1_output, battle, p1_labels, p2_labels));
        }
      }

      if (p2_choices.size() > 1) {
        p2_output = RuntimeSearch::run(
            device, battle, PKMN::durations(options), p2_budget, p2_params,
            args.reuse ? static_cast<Search::Heap &>(p1_heap) : p2_heap,
            p2_eval, args.reuse ? p1_output : p2_output, p2_options,
            p2_s1_cache.get(), p2_s2_cache.get());
        RuntimeData::p2_search_stats.iterations.update(
            static_cast<double>(p2_output.iterations));
        RuntimeData::p2_search_stats.duration.update(
            static_cast<double>(p2_output.duration.count()));
        p2_heap.reset();
        p2_index = process_and_sample(device, p2_output.p2, p2_policy_options);
        if (print_search_outputs) {
          print("P2:");
          print(MCTS::output_string(p2_output, battle, p1_labels, p2_labels));
        }
      }

      {
        std::lock_guard<std::mutex> lock{RuntimeData::progress_mutex};
        auto &tp = RuntimeData::thread_progress[id];
        tp.p1_empirical = p1_output.empirical_value;
        tp.p1_nash = p1_output.nash_value;
        tp.p1_iterations = p1_output.iterations;
        tp.p2_empirical = p2_output.empirical_value;
        tp.p2_nash = p2_output.nash_value;
        tp.p2_iterations = p2_output.iterations;
      }

      if (updates == 0) {
        p1_build_traj.value = p1_output.empirical_value;
        p2_build_traj.value = 1 - p2_output.empirical_value;
      }

      adjudicator.update(p1_output, p1_policy_options, p2_output,
                         p2_policy_options);
      adj_result = adjudicator.check_for_consensus(args.forfeit_n.value(),
                                                   args.forfeit_value.value());
      if (adj_result != PKMN::Result::None) {
        adjudicated = true;
        break;
      }

      const auto p1_choice = p1_choices[p1_index];
      const auto p2_choice = p2_choices[p2_index];

      if (args.working_dir.has_value()) {
        const auto fill_skipped_output = [&](MCTS::Output &out) {
          if (out.p1.k == 0) {
            out.p1.k = static_cast<uint8_t>(p1_choices.size());
            for (size_t i = 0; i < p1_choices.size(); ++i) {
              out.p1.choices[i] = p1_choices[i];
              out.p1.empirical[i] = 1.0 / p1_choices.size();
              out.p1.nash[i] = 1.0 / p1_choices.size();
            }
          }
          if (out.p2.k == 0) {
            out.p2.k = static_cast<uint8_t>(p2_choices.size());
            for (size_t i = 0; i < p2_choices.size(); ++i) {
              out.p2.choices[i] = p2_choices[i];
              out.p2.empirical[i] = 1.0 / p2_choices.size();
              out.p2.nash[i] = 1.0 / p2_choices.size();
            }
          }
        };
        fill_skipped_output(p1_output);
        fill_skipped_output(p2_output);
        p1_battle_frames.updates.emplace_back(p1_output, p1_choice, p2_choice);
        p2_battle_frames.updates.emplace_back(p2_output, p1_choice, p2_choice);
      }

      if (print_search_outputs) {
        print("GAME: " + std::to_string(RuntimeData::n.load()), false);
        print(" UPDATE: " + std::to_string(updates));
        print(PKMN::battle_data_to_string(battle, PKMN::durations(options)));
      }
      result = PKMN::update(battle, p1_choice, p2_choice, options);
      ++updates;
    }

    if (adjudicated) {
      result = PKMN::result(adj_result);
    }

    if (args.working_dir.has_value()) {
      p1_battle_frames.result = result;
      p2_battle_frames.result = result;

      p1_battle_frame_buffer.write_frames(p1_battle_frames);
      p2_battle_frame_buffer.write_frames(p2_battle_frames);
    }

    switch (pkmn_result_type(result)) {
    case PKMN_RESULT_WIN: {
      return 2;
    }
    case PKMN_RESULT_LOSE: {
      return 0;
    }
    case PKMN_RESULT_TIE: {
      return 1;
    }
    default: {
      assert(false);
      return 0;
    }
    }
  };

  const auto record_wdl = [](int s) {
    if (s == 2) {
      RuntimeData::win.fetch_add(1);
    } else if (s == 0) {
      RuntimeData::loss.fetch_add(1);
    } else {
      RuntimeData::draw.fetch_add(1);
    }
  };

  while (!RuntimeData::terminated.load(std::memory_order_relaxed) &&
         ((args.max_games == 0) ||
          (RuntimeData::match_counter.fetch_add(1) < args.max_games))) {

    auto [p1_build_traj, p1_team_index] =
        RuntimeData::provider.get_trajectory(device);
    auto p2_build_traj = p1_build_traj;
    auto p2_team_index = p1_team_index;
    if (!args.mirror_match) {
      std::tie(p2_build_traj, p2_team_index) =
          RuntimeData::provider.get_trajectory(device);
    }

    const auto s1 = play(p1_build_traj, p2_build_traj);
    auto s2 = 0;
    auto n = 0;
    if (!args.mirror_match &&
        !RuntimeData::terminated.load(std::memory_order_relaxed)) {
      s2 = play(p2_build_traj, p1_build_traj);
      n = 1;
    }
    if (!RuntimeData::terminated.load(std::memory_order_relaxed)) {
      record_wdl(s1);
      if (n == 1) {
        record_wdl(s2);
      }
      RuntimeData::score.fetch_add(s1 + s2);
      RuntimeData::n.fetch_add(1 + n);
    }
    if (args.working_dir.has_value()) {
      std::filesystem::path working_dir{args.working_dir.value()};
      if (p1_battle_frame_buffer.write_index >= training_frames_target_size) {
        p1_battle_frame_buffer.save_to_disk(working_dir / "p1",
                                            RuntimeData::battle_buffer_counter);
      }
      if (p2_battle_frame_buffer.write_index >= training_frames_target_size) {
        p2_battle_frame_buffer.save_to_disk(working_dir / "p2",
                                            RuntimeData::battle_buffer_counter);
      }
    }

    if (build_buffer.size() >= args.max_build_traj) {
      save_build_buffer_to_disk();
    }
  }

  if (args.working_dir.has_value()) {
    std::filesystem::path working_dir{args.working_dir.value()};
    p1_battle_frame_buffer.save_to_disk(working_dir / "p1",
                                        RuntimeData::battle_buffer_counter);
    p2_battle_frame_buffer.save_to_disk(working_dir / "p2",
                                        RuntimeData::battle_buffer_counter);
  }
  save_build_buffer_to_disk();

  return;
}

void progress_thread_fn(const ProgramArgs *args_ptr) {
  const auto &args = *args_ptr;
  while (true) {
    for (int s = 0; s < args.print_interval; ++s) {
      if (RuntimeData::terminated.load(std::memory_order_relaxed)) {
        return;
      }
      if ((args.max_games > 0) &&
          (RuntimeData::match_counter.load() >= args.max_games)) {
        return;
      }
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    const size_t n_games = RuntimeData::n.load();
    const double average_score =
        n_games > 0 ? RuntimeData::score.load() / 2.0 / n_games : 0.5;
    const double elo_difference =
        inverse_sigmoid(average_score) * elo_conversion_factor;

    std::cout << "score: " << average_score << " over " << n_games
              << " games; Elo diff: " << elo_difference << std::endl;
    RuntimeData::print_wdl();

    const auto [p1_iter_mean, p1_iter_var] =
        RuntimeData::p1_search_stats.iterations.snapshot();
    const auto [p1_dur_mean, p1_dur_var] =
        RuntimeData::p1_search_stats.duration.snapshot();
    const auto [p2_iter_mean, p2_iter_var] =
        RuntimeData::p2_search_stats.iterations.snapshot();
    const auto [p2_dur_mean, p2_dur_var] =
        RuntimeData::p2_search_stats.duration.snapshot();

    std::cout << "search stats (iterations mean/stdev, duration mean/stdev):"
              << std::endl;
    std::cout << "\tp1: " << p1_iter_mean << "/" << std::sqrt(p1_iter_var)
              << ", " << format_duration_us(p1_dur_mean) << "/"
              << format_duration_us(std::sqrt(p1_dur_var)) << std::endl;
    std::cout << "\tp2: " << p2_iter_mean << "/" << std::sqrt(p2_iter_var)
              << ", " << format_duration_us(p2_dur_mean) << "/"
              << format_duration_us(std::sqrt(p2_dur_var)) << std::endl;

    std::vector<RuntimeData::ThreadProgress> snap;
    {
      std::lock_guard<std::mutex> lock{RuntimeData::progress_mutex};
      snap = RuntimeData::thread_progress;
    }
    std::cout << "info: " << std::endl;
    for (size_t i = 0; i < snap.size(); ++i) {
      const auto &tp = snap[i];
      std::cout << "\t" << i << ": " << tp.battle_length << ", " << "("
                << tp.p1_empirical << "/" << tp.p1_nash << " "
                << tp.p1_iterations << "), " << "(" << tp.p2_empirical << "/"
                << tp.p2_nash << " " << tp.p2_iterations << ")";
      std::cout << std::endl;
    }
  }
}

void handle_suspend(int signal) {
  const bool next = !RuntimeData::suspended.load(std::memory_order_relaxed);
  RuntimeData::suspended.store(next, std::memory_order_relaxed);
  static constexpr char msg_s[] = "Suspended.\n";
  static constexpr char msg_r[] = "Resumed.\n";
  const auto _ = next ? write(STDOUT_FILENO, msg_s, sizeof(msg_s) - 1)
                      : write(STDOUT_FILENO, msg_r, sizeof(msg_r) - 1);
  (void)_;
}

void handle_terminate(int signal) {
  RuntimeData::terminated.store(true, std::memory_order_relaxed);
  RuntimeData::suspended.store(false, std::memory_order_relaxed);
}

void setup(auto &args) {
  if (!args.seed.has_value()) {
    args.seed.emplace(std::random_device{}());
  }
  const auto check_args = [](const auto &x, auto &y, auto &z, const auto &name,
                             bool required = true) {
    if (!y.has_value()) {
      if (!x.has_value() && required) {
        throw std::runtime_error{std::string{"--"} + name +
                                 " kwarg is required."};
      } else {
        y = x.value();
        std::cout << "setting p1 " << name << " =  " << y.value() << std::endl;
      }
    }
    if (!z.has_value()) {
      if (!x.has_value() && required) {
        throw std::runtime_error{std::string{"--"} + name +
                                 " kwarg is required."};
      } else {
        z = x.value();
        std::cout << "setting p2 " << name << " =  " << z.value() << std::endl;
      }
    }
  };

  check_args(args.budget, args.p1_budget, args.p2_budget, "budget");
  check_args(args.eval, args.p1_eval, args.p2_eval, "eval");
  check_args(args.bandit, args.p1_bandit, args.p2_bandit, "bandit");
  check_args(args.policy_mode, args.p1_policy_mode, args.p2_policy_mode,
             "policy-mode");
  // args
  if (args.save && !args.working_dir.has_value()) {
    args.working_dir.emplace("vs-" + get_current_datetime());
  }
  // create working dir
  if (args.working_dir.has_value()) {
    const std::filesystem::path working_dir = args.working_dir.value();
    std::error_code ec;
    bool created = std::filesystem::create_directory(working_dir, ec) &&
                   std::filesystem::create_directory(working_dir / "p1", ec) &&
                   std::filesystem::create_directory(working_dir / "p2", ec);
    if (ec) {
      std::cerr << "Error creating directory: " << ec.message() << '\n';
      throw std::runtime_error("Could not create working dir.");
    } else if (created) {
      std::cout << "Created directory " << working_dir.string() << std::endl;
    } else {
      throw std::runtime_error("Could not create working dir.");
    }

    // save args
    std::ofstream args_file(std::filesystem::path{working_dir} / "args");
    if (!args_file) {
      throw std::runtime_error("Failed to open args file for writing.");
    }
    args.print(args_file);
  }

  // teams
  RuntimeData::provider = TeamBuilding::Provider{args.teams_path};
  RuntimeData::provider.omitter = {args.max_pokemon, args.pokemon_delete_prob,
                                   args.move_delete_prob};
  RuntimeData::provider.network_path = args.build_network_path;
  RuntimeData::provider.team_modify_prob = args.team_modify_prob;
  RuntimeData::provider.read_network_parameters();

  // stats
  RuntimeData::thread_progress.resize(args.threads);
}

void thread_fn_wrapper(ProgramArgs *args) {
  try {
    thread_fn(args);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    std::exit(1);
  }
}

int main(int argc, char **argv) {

  std::signal(SIGINT, handle_terminate);
  std::signal(SIGTSTP, handle_suspend);

  auto args = argparse::parse<ProgramArgs>(argc, argv);

  setup(args);

  std::vector<std::thread> thread_pool{};
  for (auto t = 0; t < args.threads; ++t) {
    thread_pool.emplace_back(std::thread{&thread_fn_wrapper, &args});
  }
  auto progress_thread = std::thread(&progress_thread_fn, &args);
  for (auto &thread : thread_pool) {
    thread.join();
  }
  progress_thread.join();

  const size_t n_games = RuntimeData::n.load();
  std::cout << "score: "
            << (n_games > 0 ? (RuntimeData::score.load() / 2.0 / n_games) : 0.5)
            << " over " << n_games << " games." << std::endl;
  RuntimeData::print_wdl();
}