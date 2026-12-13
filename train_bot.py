from pathlib import Path
import random
import chess
from main import main
from run_experiment import run_experiment
from ml_functions import generation_learning

# Settings used to create results/depth_2_small_gen1.csv
GENERATIONS = 40
FIRST_GEN_MULT = 5  # Gen 1 runs EXP_PER_GEN * FIRST_GEN_MULT
EXP_PER_GEN = 12 # Bigger than 5
SEED = 1000
DEPTH = 2
DECAY = 1.0

PIECE_VALUES = {
    chess.PAWN: 0,
    chess.KNIGHT: 0,
    chess.BISHOP: 0,
    chess.ROOK: 0,
    chess.QUEEN: 0,
    chess.KING: 0,
}

PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]


def blind_mutate_piece_values(rng: random.Random = None):
    """
    Mutates the piece values in a range from 1 to 10000.
    """
    prng = rng if rng is not None else random
    for piece in PIECES:
        PIECE_VALUES[piece] = prng.randint(1, 10000)
        
    return PIECE_VALUES


def guided_mutate_piece_values(new_piece_values, std, rng: random.Random = None):
    prng = rng if rng is not None else random
    min_val = 0.0005 * (sum(new_piece_values) / len(new_piece_values))

    for i in range(len(PIECES)):
        piece = PIECES[i]
        center = new_piece_values[i]
        # Multiply by sqrt(3) (~1.732) so uniform sampling in [center - spread, center + spread]
        # preserves the target standard deviation (std * DECAY) instead of shrinking by 42%.
        spread = std[i] * 1.732 * DECAY
        val = center + prng.uniform(-1, 1) * spread
        if val < min_val:
            val = min_val

        PIECE_VALUES[piece] = val

    return PIECE_VALUES


def save_piece_values(new_piece_values):
    """Small function to make the learning algorithm use the last learned oiece values if main.py executed
    """
    path = Path("learning_algorithm.py")
    new_block = (
        "PIECE_VALUES = {\n"
        f"    chess.PAWN: {round(float(new_piece_values[0]), 4)},\n"
        f"    chess.KNIGHT: {round(float(new_piece_values[1]), 4)},\n"
        f"    chess.BISHOP: {round(float(new_piece_values[2]), 4)},\n"
        f"    chess.ROOK: {round(float(new_piece_values[3]), 4)},\n"
        f"    chess.QUEEN: {round(float(new_piece_values[4]), 4)},\n"
        "    chess.KING: 0,\n"
        "}"
    )
    text = path.read_text()
    start = text.index("PIECE_VALUES = {")
    end = text.index("}", start) + 1
    path.write_text(text[:start] + new_block + text[end:])


if __name__ == "__main__":
    rng = random.Random(SEED)
    new_piece_values = None
    std = None

    for i in range(1, GENERATIONS + 1):

        # Gen 1 is completely random, so it gets FIRST_GEN_MULT times more experiments to make the
        # first regression less noisy. Every later generation goes back to EXP_PER_GEN.
        n_experiments = EXP_PER_GEN * FIRST_GEN_MULT if i == 1 else EXP_PER_GEN

        for j in range(1, n_experiments + 1):
            if i == 1:
                mutated_piece_values = blind_mutate_piece_values(rng)
                run_experiment(mutated_piece_values, DEPTH, seed=SEED)
            else:
                mutated_piece_values = guided_mutate_piece_values(new_piece_values, std, rng)
                run_experiment(mutated_piece_values, DEPTH, seed=SEED)

        # If there is an old csv with some data preexsiting it will read the last 1000 rows as well
        if i == 1:
            new_piece_values, mean, std = generation_learning(1000 + n_experiments)
        else:
            new_piece_values, mean, std = generation_learning(n_experiments)

    save_piece_values(new_piece_values)
    main()
