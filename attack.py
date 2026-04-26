import numpy as np


def build_parity_lookup_table():
    """
    Build a parity lookup table for all 16-bit values.

    This function precomputes the parity of the Hamming weight for every
    16-bit integer from 0 to 65535. The resulting table is later used to
    evaluate binary scalar products over GF(2) through simple indexing.

    Parameters:
        This function does not take any parameters.

    Returns:
        A NumPy boolean array of length 65536 in which the value at index x
        equals the parity of the Hamming weight of x.
    """
    values = np.arange(65536, dtype=np.uint16)
    parity_lookup = np.zeros(65536, dtype=bool)
    temp = values.copy()

    for _ in range(16):
        parity_lookup ^= (temp & 1).astype(bool)
        temp >>= 1

    return parity_lookup


def build_scalar_product_lookup(approximations):
    """
    Build lookup tables for binary scalar products for all masks used
    in the given linear approximations.

    This function extracts all distinct input and output masks from the
    list of linear approximations and, for each such mask, precomputes
    the values

        <mask, x>

    for all 16-bit integers x. The result is stored as a dictionary of
    boolean NumPy arrays and is used to avoid repeated scalar product
    computations during key recovery.

    Parameters:
        approximations: A list of tuples of the form
            ((alpha, beta), potential).

    Returns:
        A dictionary mapping each used mask to a NumPy boolean array of
        length 65536. The value at position x equals the binary scalar
        product <mask, x>.
    """
    unique_masks = set()

    for (alpha, beta), _ in approximations:
        unique_masks.add(alpha)
        unique_masks.add(beta)

    values = np.arange(65536, dtype=np.uint16)
    parity_lookup = build_parity_lookup_table()

    scalar_product_lookup = {}

    for mask in unique_masks:
        masked_values = np.bitwise_and(values, np.uint16(mask))
        scalar_product_lookup[mask] = parity_lookup[masked_values]

    return scalar_product_lookup


def build_ciphertext_scalar_cache(approximations, cipher_texts, scalar_product_lookup):
    """
    Build cached scalar product values for ciphertexts.

    This function precomputes the values <beta, y> for all ciphertexts y
    and for all distinct output masks beta appearing in the selected linear
    approximations. Since the ciphertexts remain fixed during the M2 attack,
    these values can be reused for all tested key candidates.

    Parameters:
        approximations: A list of tuples of the form
            ((alpha, beta), potential).
        cipher_texts: A NumPy array or list of ciphertext blocks.
        scalar_product_lookup: A dictionary produced by
            build_scalar_product_lookup().

    Returns:
        A dictionary mapping each used output mask beta to a NumPy boolean
        array containing the values <beta, y> for all ciphertexts y.
    """
    unique_betas = set()

    for (_, beta), _ in approximations:
        unique_betas.add(beta)

    ciphertext_scalar_cache = {}

    for beta in unique_betas:
        ciphertext_scalar_cache[beta] = scalar_product_lookup[beta][cipher_texts]

    return ciphertext_scalar_cache


def score_key_candidates(texts_after_first_round, alpha, beta, scalar_product_lookup, ciphertext_scalar_cache,
                         chunk_size=2048):
    """
    Compute linear scores for all first-round key candidates
    for one linear approximation.

    This function evaluates the approximation

        <alpha, X1> xor <beta, Y>

    for all tested key candidates, where X1 denotes the state after the
    first encryption round and Y denotes the ciphertext. For each key,
    it counts how many times the value of this expression equals 1 and
    computes the score

        |N - 2 * ones_count|,

    where N is the number of analyzed texts. This score measures the
    imbalance of the approximation for the given key candidate.
    The computation is performed in chunks to reduce peak memory usage.

    Parameters:
        texts_after_first_round: A NumPy array of shape (key_count, text_count)
            in which row k contains the first-round states X1 for key guess k.
        alpha: The input mask of the linear approximation.
        beta: The output mask of the linear approximation.
        scalar_product_lookup: A dictionary produced by
            build_scalar_product_lookup().
        ciphertext_scalar_cache: A dictionary produced by
            build_ciphertext_scalar_cache().
        chunk_size: The number of key candidates processed in one batch.

    Returns:
        A NumPy array of linear scores for all tested key candidates.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    beta_values = ciphertext_scalar_cache[beta]
    text_count = len(beta_values)
    key_count = texts_after_first_round.shape[0]

    alpha_lookup = scalar_product_lookup[alpha]
    scores = np.empty(key_count, dtype=np.int32)

    for start in range(0, key_count, chunk_size):
        end = min(start + chunk_size, key_count)

        first_round_chunk = texts_after_first_round[start:end]
        alpha_values = alpha_lookup[first_round_chunk]

        xor_values = np.logical_xor(alpha_values, beta_values)
        ones_count = np.count_nonzero(xor_values, axis=1)

        scores[start:end] = np.abs(text_count - 2 * ones_count)

    return scores


def select_top_key_candidates(scores, candidate_count=100, rng=None):
    """
    Select the strongest first-round key candidates according to their linear scores.

    This function keeps the key candidates with the largest linear scores
    for one approximation. All keys whose score is strictly greater than the
    cutoff score are always retained. If the cutoff score is shared by more
    keys than can still be accepted, a random subset of the tied keys is
    selected without replacement.

    Parameters:
        scores: A NumPy array of linear scores for all tested key candidates.
        candidate_count: The number of key candidates to keep.
        rng: An optional NumPy random generator used to break ties at the cutoff.

    Returns:
        A NumPy array of selected key candidates.
    """
    key_count = len(scores)

    if candidate_count <= 0:
        return np.empty(0, dtype=np.uint16)

    if candidate_count >= key_count:
        return np.arange(key_count, dtype=np.uint16)

    if rng is None:
        rng = np.random.default_rng()

    cutoff_index = key_count - candidate_count
    cutoff_score = np.partition(scores, cutoff_index)[cutoff_index]

    better_keys = np.flatnonzero(scores > cutoff_score)
    tied_keys = np.flatnonzero(scores == cutoff_score)

    remaining = candidate_count - len(better_keys)

    if remaining <= 0:
        selected = better_keys[:candidate_count]
    elif len(tied_keys) <= remaining:
        selected = np.concatenate((better_keys, tied_keys))
    else:
        chosen_from_ties = rng.choice(tied_keys, size=remaining, replace=False)
        selected = np.concatenate((better_keys, chosen_from_ties))

    selected = selected[np.argsort(scores[selected])[::-1]]

    return selected.astype(np.uint16, copy=False)


def rank_key_candidates(keys_candidates, key_space_size=65536):
    """
    Rank first-round key candidates by the number of approximations
    that selected them.

    This function counts how many times each key appears among the selected
    candidate sets obtained from different linear approximations and returns
    the non-zero counts sorted in descending order.

    Parameters:
        keys_candidates: A dictionary mapping approximations to arrays of
            selected key candidates.
        key_space_size: The total number of tested key candidates.

    Returns:
        A list of tuples of the form (key, hit_count), sorted by hit_count
        in descending order, where hit_count is the number of approximations
        that selected the corresponding key.
    """
    hit_counts = np.zeros(key_space_size, dtype=np.uint32)

    for keys in keys_candidates.values():
        hit_counts[keys] += 1

    used_keys = np.flatnonzero(hit_counts)

    if len(used_keys) == 0:
        return []

    order = np.argsort(hit_counts[used_keys])[::-1]
    sorted_keys = used_keys[order]

    return [
        (int(key), int(hit_counts[key]))
        for key in sorted_keys
    ]


def recover_linear_key_candidates(
    approximations,
    texts_after_first_round,
    cipher_texts,
    candidate_count=100,
    chunk_size=2048,
    seed=None
):
    """
    Recover and rank candidate first-round keys using linear approximations.

    This function performs the main key-recovery stage of the M2 linear
    cryptanalysis attack. For each approximation of the form
    ((alpha, beta), potential), it computes the linear score of every
    tested first-round key candidate, keeps the strongest candidate_count
    keys, and then aggregates the results over all selected approximations.

    Parameters:
        approximations: A list of tuples of the form
            ((alpha, beta), potential).
        texts_after_first_round: A NumPy array of shape (key_count, text_count)
            containing the first-round states X1 for all key guesses.
        cipher_texts: A NumPy array or list of ciphertext blocks.
        candidate_count: The number of key candidates kept for each
            approximation.
        chunk_size: The number of key candidates processed in one batch.
        seed: Optional seed for random tie-breaking among equally scored keys.

    Returns:
        A tuple of two objects:
            - a dictionary mapping (alpha, beta) to arrays of selected
              first-round key candidates,
            - a list of tuples (key, hit_count) sorted by hit_count in
              descending order.
    """
    rng = np.random.default_rng(seed)
    cipher_texts = np.asarray(cipher_texts, dtype=np.uint16)

    scalar_product_lookup = build_scalar_product_lookup(approximations)
    ciphertext_scalar_cache = build_ciphertext_scalar_cache(
        approximations,
        cipher_texts,
        scalar_product_lookup
    )

    keys_candidates = {}

    for (alpha, beta), _ in approximations:
        scores = score_key_candidates(
            texts_after_first_round=texts_after_first_round,
            alpha=alpha,
            beta=beta,
            scalar_product_lookup=scalar_product_lookup,
            ciphertext_scalar_cache=ciphertext_scalar_cache,
            chunk_size=chunk_size
        )

        selected_keys = select_top_key_candidates(
            scores=scores,
            candidate_count=candidate_count,
            rng=rng
        )

        keys_candidates[(alpha, beta)] = selected_keys

    sorted_key_candidates = rank_key_candidates(keys_candidates)

    return keys_candidates, sorted_key_candidates
