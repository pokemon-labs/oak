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
parser.add_argument(
    "--network", default=None, type=str, help="Path to battle/build network"
)
parser.add_argument(
    "--build-network", default=None, type=str, help="Path to build network"
)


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


def create_team():
    fn_parser = parser.add_argument_group("")
    fn_parser.add_argument("--teams", default=1, type=int)
    fn_parser.add_argument("--max-pokemon", default=1, type=int)
    fn_parser.add_argument("--temp", default=1, type=float)
    args = parser.parse_args()

    import oak
    import oak.train

    def get_index(s: int, m: int):
        x = oak.train.species_move_table[s][m]
        assert x >= 0, f"Invalid species move table access: {s}, {m}"
        return x

    class Set:
        def __init__(self, species: int = 0):
            self.species = species
            self.moves = set()
            self.moves_remaining = set()
            if species > 0:
                for m, index in enumerate(oak.train.species_move_table[species]):
                    if index >= 0 and m > 0:
                        self.moves_remaining.add(m)

        def add_move(self, m):
            self.moves.add(m)
            self.moves_remaining.remove(m)
            if len(self.moves) >= 4:
                self.moves_remaining = set()

        def write_to_input(self, t):
            if self.species > 0:
                t[get_index(self.species, 0)] = 1.0
                for m in self.moves:
                    t[get_index(self.species, m)] = 1.0

        def write_to_mask(self, t):
            if self.species > 0:
                t[get_index(self.species, 0)] = 0.0
                for m in self.moves:
                    t[get_index(self.species, m)] = 0.0
                if len(self.moves_remaining):
                    for m in self.moves_remaining:
                        t[get_index(self.species, m)] = 1.0
                else:
                    # delete move choices
                    for m, index in enumerate(
                        oak.train.species_move_table[self.species]
                    ):
                        if index >= 0:
                            t[index] = 0.0

        def print_(
            self,
        ):
            print(
                f"{oak.species_id(self.species)}: {[oak.move_id(m) for m in self.moves]} | {len([oak.move_id(m) for m in self.moves_remaining])}"
            )

    def update_team(team, s, m):
        if m == 0:
            for i, set_ in enumerate(team):
                if set_.species == 0:
                    team[i] = Set(s)
                    break
        else:
            for set_ in team:
                if set_.species == s:
                    set_.add_move(m)
                    break

    def print_team(team):
        for set_ in team:
            set_.print_()

    if args.network:
        print("--network was provided but --build-network has priority")

    network_path = args.build_network or args.network or None

    if network_path:
        print(f"Using '{network_path}' as network path.")
    else:
        print("No build network path provided, using random network.")

    import torch
    from oak.torch import BuildNetwork

    network = BuildNetwork()
    if network_path:
        with open(network_path, "rb") as params:
            network.read_parameters(params)

    def sample_masked_logits(logits, mask):
        masked_logits = logits.masked_fill(mask == 0, float("-inf"))
        probs = torch.softmax(masked_logits, dim=-1)
        probs_p = torch.softmax(masked_logits * args.temp, dim=-1)
        sampled = torch.multinomial(probs_p, 1)
        return (
            sampled,
            int(probs[sampled].item() * 10000) / 100,
            int(probs_p[sampled].item() * 10000) / 100,
        )

    def initial_mask():
        mask = torch.zeros([len(oak.train.species_move_list)])
        for i, sm in enumerate(oak.train.species_move_list):
            s, m = sm
            if m == 0:
                mask[i] = 1
        return mask

    def clear_species(mask):
        for i, sm in enumerate(oak.train.species_move_list):
            s, m = sm
            if m == 0:
                mask[i] = 0

    for t in range(args.teams):

        team = [Set() for _ in range(args.max_pokemon)]

        encoded_team = torch.zeros([len(oak.train.species_move_list)])
        mask = initial_mask()

        steps = 10000

        while any((s.species == 0) or len(s.moves_remaining) for s in team):

            steps += -1
            if steps == 0:
                exit()

            for set_ in team:
                set_.write_to_input(encoded_team)
                set_.write_to_mask(mask)
            if all(s.species > 0 for s in team):
                clear_species(mask)

            logits, _ = network.forward(encoded_team)
            index, p, q = sample_masked_logits(logits, mask)
            species, move = oak.train.species_move_list[index]
            update_team(team, species, move)

        print("\nTeam", t)
        print_team(team)


def main():
    args, _ = parser.parse_known_args()

    assert args.main

    program_data = [
        ("battle_frame_stats", battle_frame_stats),
        ("create_team", create_team),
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
