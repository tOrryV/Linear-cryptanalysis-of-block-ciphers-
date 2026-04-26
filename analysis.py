from itertools import product
import numpy as np
from utils import binary_scalar_product


def build_sbox_lp_table(s_block):
    """
    Build the linear potential table for the given 4-bit S-box.

    This function computes the linear potential table for a 4-bit
    substitution box. For each pair of input mask alpha and output mask beta,
    it evaluates the binary scalar products of alpha with x and beta with S(x)
    for all possible input values x. It then accumulates the corresponding
    correlation sum, normalizes it by 16, and squares the result to obtain
    the linear potential of the approximation.

    Parameters:
        s_block: A list of 16 integers representing the direct 4-bit S-box.

    Returns:
        A 16x16 NumPy array in which rows correspond to input masks,
        columns correspond to output masks, and each entry contains
        the linear potential of the corresponding S-box approximation.
    """
    lp_table = np.zeros((16, 16))

    for alpha in range(16):
        for beta in range(16):
            correlation_sum = 0

            for x in range(16):
                input_mask_value = binary_scalar_product(alpha, x)
                output_mask_value = binary_scalar_product(beta, s_block[x])

                correlation_sum += (-1) ** (input_mask_value ^ output_mask_value)

            lp_table[alpha][beta] = (correlation_sum / 16) ** 2

    return lp_table


def build_round_approximations(alpha, lp_s_block_table):
    """
    Build all possible 16-bit output masks after the substitution layer
    for a given 16-bit input mask.

    This function decomposes the input mask into four 4-bit nibbles and,
    for each nibble, determines all possible output masks with non-zero
    linear potential according to the S-box linear potential table.
    It then combines these nibble-wise approximations into full 16-bit
    output masks and computes their potentials as the product of the
    corresponding S-box linear potentials.

    Parameters:
        alpha: A 16-bit input mask applied to the substitution layer.
        lp_s_block_table: A 16x16 linear potential table for one 4-bit S-box,
            where each entry contains the potential of the corresponding
            S-box approximation.

    Returns:
        A dictionary in which each key is a 16-bit output mask after
        the substitution layer, and each value is the potential of the
        approximation from alpha to that output mask.
    """
    alpha_nibbles = []
    for nibble_index in range(4):
        nibble = (alpha >> (4 * nibble_index)) & 0xF
        alpha_nibbles.append(nibble)

    possible_beta_nibbles = []
    for nibble_index in range(4):
        current_alpha = alpha_nibbles[nibble_index]

        current_possible_betas = []
        for beta in range(16):
            if lp_s_block_table[current_alpha][beta] != 0:
                current_possible_betas.append(beta)

        possible_beta_nibbles.append(current_possible_betas)

    round_approximations = {}

    for beta_combination in product(*possible_beta_nibbles):
        beta = 0
        potential = 1

        for nibble_index in range(4):
            current_beta = beta_combination[nibble_index]
            current_alpha = alpha_nibbles[nibble_index]

            beta |= current_beta << (4 * nibble_index)
            potential *= lp_s_block_table[current_alpha][current_beta]

        round_approximations[beta] = potential

    return round_approximations


def build_input_masks():
    """
    Build all 16-bit input masks with exactly one active non-zero nibble.

    This function generates the set of input masks used as starting
    points for the search for high-potential linear approximations.
    Each generated mask has exactly one non-zero 4-bit nibble and
    three zero nibbles, which corresponds to activating only one
    S-box position at the input.

    Parameters:
        This function does not take any parameters.

    Returns:
        A list of 16-bit input masks in which exactly one nibble is
        non-zero and its value ranges from 1 to 15.
    """
    input_masks = []

    for nibble_index in range(4):
        for value in range(1, 16):
            alpha = value << (4 * nibble_index)
            input_masks.append(alpha)

    return input_masks


def search_five_round_approximations(start_alpha, lp_s_block_table, heys, potential_threshold,
                                     cached_round_approximations=None, permutation_cache=None):
    """
    Search for all high-potential 5-round linear approximations
    starting from one input mask.

    This function propagates the initial 16-bit input mask through five
    rounds of the Heys cipher linear approximation model. At each round,
    it builds all possible output masks of the substitution layer,
    accumulates their linear potentials, applies the permutation layer,
    and discards branches whose potential is below the given threshold.
    The function therefore performs a branch-and-bound style search for
    high-potential 5-round linear approximations.

    Parameters:
        start_alpha: A 16-bit input mask from which the approximation
            search starts.
        lp_s_block_table: A 16x16 linear potential table for one 4-bit
            S-box, where each entry contains the potential of the
            corresponding S-box approximation.
        heys: An instance of the Heys cipher that provides the
            permutation operation.
        potential_threshold: The minimum potential required to keep
            an approximation branch after each round.
        cached_round_approximations: An optional dictionary used to cache
            already computed substitution-layer approximations for
            16-bit input masks.
        permutation_cache: An optional list of precomputed permutation
            results for all 16-bit values.

    Returns:
        A tuple in which the first element is the starting input mask
        start_alpha, and the second element is a dictionary mapping each
        reachable 16-bit output mask after five rounds to its accumulated
        linear potential.
    """
    if cached_round_approximations is None:
        cached_round_approximations = {}

    if permutation_cache is None:
        permutation_cache = [heys.permutation(x) for x in range(65536)]

    previous_round = {start_alpha: 1.0}

    for _ in range(5):
        current_round = {}

        for current_mask, current_potential in previous_round.items():
            if current_mask not in cached_round_approximations:
                cached_round_approximations[current_mask] = build_round_approximations(
                    current_mask,
                    lp_s_block_table
                )

            next_approximations = cached_round_approximations[current_mask]

            for s_layer_output, transition_potential in next_approximations.items():
                new_potential = current_potential * transition_potential

                if s_layer_output not in current_round:
                    current_round[s_layer_output] = new_potential
                else:
                    current_round[s_layer_output] += new_potential

        filtered_round = {}

        for s_layer_output, potential in current_round.items():
            if potential > potential_threshold:
                permuted_output = permutation_cache[s_layer_output]
                filtered_round[permuted_output] = potential

        previous_round = filtered_round

    return start_alpha, previous_round


def search_all_five_round_approximations(lp_s_block_table, heys, potential_threshold):
    """
    Search for high-potential 5-round linear approximations
    for all selected input masks.

    This function generates all initial 16-bit input masks with exactly
    one active non-zero nibble and runs the 5-round linear approximation
    search for each of them. Shared caches are used to avoid repeated
    computation of substitution-layer approximations and permutation values
    during the search.

    Parameters:
        lp_s_block_table: A 16x16 linear potential table for one 4-bit S-box.
        heys: An instance of the Heys cipher that provides the permutation operation.
        potential_threshold: The minimum potential required to keep
            an approximation branch after each round.

    Returns:
        A list of tuples, where each tuple contains an initial input mask
        and a dictionary of reachable 5-round output masks together with
        their accumulated linear potentials.
    """
    all_results = []
    input_masks = build_input_masks()

    shared_cache = {}
    permutation_cache = [heys.permutation(x) for x in range(65536)]

    for alpha in input_masks:
        result = search_five_round_approximations(
            start_alpha=alpha,
            lp_s_block_table=lp_s_block_table,
            heys=heys,
            potential_threshold=potential_threshold,
            cached_round_approximations=shared_cache,
            permutation_cache=permutation_cache
        )
        all_results.append(result)

    return all_results


def print_approximations(data, mode="best_per_alpha", limit=10):
    """
    Print linear approximations in one of two output formats.

    This function prints linear approximations either as the best
    5-round approximation for each input mask or as the top approximation
    characteristics with the highest potentials from a sorted list.

    Parameters:
        data: The input data to print. If mode is "best_per_alpha", this must
            be a list of tuples of the form (alpha, output_masks),
            where output_masks is a dictionary mapping output masks
            to potentials. If mode is "top", this must be a list of tuples
            of the form ((alpha, beta), potential), sorted in descending
            order of potential.
        mode: A string that selects the output format. If "best_per_alpha",
            the function prints the best output mask for each input mask.
            If "top", the function prints the top approximations from the
            sorted list.
        limit: The maximum number of approximations to print when mode is "top".

    Returns:
        Nothing. The function only prints formatted approximation data.
    """
    if mode == "best_per_alpha":
        for alpha, output_masks in data:
            if not output_masks:
                continue

            best_beta = max(output_masks, key=output_masks.get)
            best_potential = output_masks[best_beta]

            print(
                f"alpha = 0x{alpha:04X}, "
                f"beta = 0x{best_beta:04X}, "
                f"potential = {best_potential:.10f}"
            )

    elif mode == "top":
        for index, ((alpha, beta), potential) in enumerate(data[:limit], start=1):
            print(
                f"{index:2d}. "
                f"alpha = 0x{alpha:04X}, "
                f"beta = 0x{beta:04X}, "
                f"potential = {potential:.10f}"
            )


def sort_all_approximations(all_results):
    """
    Convert all linear approximation search results into one sorted list.

    This function collects all pairs of input and output masks with
    their linear potentials and sorts them in descending order of potential.

    Parameters:
        all_results: A list of tuples of the form
            (alpha, {beta: potential, ...}).

    Returns:
        A list of tuples of the form ((alpha, beta), potential),
        sorted by potential in descending order.
    """
    all_approximations = []

    for alpha, beta_dict in all_results:
        for beta, potential in beta_dict.items():
            all_approximations.append(((alpha, beta), potential))

    all_approximations.sort(key=lambda item: item[1], reverse=True)

    return all_approximations
