import sys

import argparse

parser = argparse.ArgumentParser(description="Oak Tutorial")
parser.add_argument("main", default=None, type=str, help="Utility to run")
parser.add_argument(
    "--data-path",
    default=None,
    type=str,
    help="Path to data file or directory containing data files",
)
parser.add_argument("--network", default=None, type=str, help="Path to battle network")


def battle_frame_stats():
    fn_parser = parser.add_argument_group("")
    args = parser.parse_args()
    assert args.data_path, "Provide path to recursively search for .battle.data files"

    import oak
    import oak.train

    files = oak.util.find_data_files(args.data_path, ext=".battle.data")
    print(f"Found {len(files)} data files")

    total_frames = 0
    total_battles = 0
    iteration_counts = {}
    total_var = 0

    for file in files:
        data = oak.train.read_battle_data(file)

        for buf, n in data:
            frames = oak.train.BattleFrames.from_bytes(buf, n)

            for i in range(n):
                it = frames.iterations[i].item()
                if it in iteration_counts:
                    iteration_counts[it] += 1
                else:
                    iteration_counts[it] = 1

            total_battles += 1
            total_frames += n

    print(f"Total battle frames: {total_frames}")
    print(f"Average battle length: {total_frames / total_battles}")
    print(f"Iteration counts:")
    for key in iteration_counts:
        print(f"{key}: {iteration_counts[key]}")


def main():
    args, _ = parser.parse_known_args()

    assert args.main

    program_data = [
        ("battle_frame_stats", battle_frame_stats),
    ]

    args.main = args.main.replace("-", "_")

    for key, func in program_data:
        if args.main == key:
            func()
            exit()

    print(
        f"Bad 'main' value, expected one of: {', '.join([key for key, func in program_data])}"
    )


if __name__ == "__main__":
    main()
