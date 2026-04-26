import os
import random
import subprocess
import time
import numpy as np


def build_inverse_s_block(s_block):
    """
    Build the inverse substitution box for the given 4-bit S-box.

    This function constructs the inverse mapping of the substitution box
    used in the Heys cipher. For each input-output pair of the original
    S-box, it places the input value into the position indexed by the
    corresponding output value. The resulting inverse S-box is used during
    decryption and in inverse substitution operations.

    Parameters:
        s_block: A list of 16 integers representing the direct 4-bit S-box.

    Returns:
        A list of 16 integers representing the inverse 4-bit S-box.
    """
    inv = [0] * 16
    for x, y in enumerate(s_block):
        inv[y] = x
    return inv


def binary_scalar_product(a, b):
    """
    Compute the scalar product of two bit vectors over GF(2).

    Parameters:
        a: The first integer interpreted as a bit vector.
        b: The second integer interpreted as a bit vector.

    Returns:
        0 or 1 depending on the parity of the common set bits.
    """
    return (a & b).bit_count() & 1


def write_blocks_to_file(filename, blocks):
    """
    Write 16-bit blocks to a binary file.

    This function saves a sequence of 16-bit integers to a file in
    little-endian binary format and creates missing directories if needed.

    Parameters:
        filename: Path to the output binary file.
        blocks: A list of 16-bit integers to write.

    Returns:
        Nothing. The function writes data to the file.
    """

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with open(filename, "wb") as file:
        for block in blocks:
            file.write(block.to_bytes(2, byteorder="little"))


def read_blocks_from_file(filename):
    """
    Read 16-bit blocks from a binary file.

    This function reads binary data from a file, interprets it as a sequence
    of 16-bit little-endian integers, and returns them as a list.

    Parameters:
        filename: Path to the input binary file.

    Returns:
        A list of 16-bit integers read from the file.
    """
    blocks = []

    with open(filename, "rb") as file:
        data = file.read()

    for index in range(0, len(data), 2):
        block = int.from_bytes(data[index:index + 2], byteorder="little")
        blocks.append(block)

    return blocks


def get_input_filename(test_index, version):
    """
    Build the filename for an input binary file.

    This function creates the path to the input file for a given test
    index and version label.

    Parameters:
        test_index: The index of the current test.
        version: A string identifying the file version.

    Returns:
        A string containing the path to the input binary file.
    """
    return os.path.join("inputs", f"input_{test_index}_{version}.bin")


def get_output_filename(test_index, version):
    """
    Build the filename for an output binary file.

    This function creates the path to the output file for a given test
    index and version label.

    Parameters:
        test_index: The index of the current test.
        version: A string identifying the file version.

    Returns:
        A string containing the path to the output binary file.
    """
    return os.path.join("outputs", f"output_{test_index}_{version}.bin")


def run_heys_encrypt(exe_path, sbox_number, input_file, output_file, key_file=None):
    """
    Run the external Heys encryption program.

    This function starts the external executable in encryption mode
    using the specified S-box configuration number, input file,
    output file, and optional key file.

    Parameters:
        exe_path: Path to the external executable.
        sbox_number: The number of the S-box configuration to use.
        input_file: Path to the input binary file.
        output_file: Path to the output binary file.
        key_file: Optional path to a file containing the encryption key.

    Returns:
        Nothing. The function runs the external program.
    """
    command = [exe_path, "e", str(sbox_number), input_file, output_file]

    if key_file is not None:
        command.append(key_file)

    subprocess.run(command, check=True)


def build_first_round_lookup_table(heys):
    """
    Build a lookup table for the first-round transformation without key XOR.

    This function precomputes the result of the substitution layer followed
    by the permutation layer for every possible 16-bit value. During the
    generation of statistical materials for linear cryptanalysis, the XOR
    with a key guess is applied first, and the resulting value is then used
    as an index into this table to obtain the state after the first round.

    Parameters:
        heys: An instance of the Heys cipher.

    Returns:
        A NumPy array of 65536 elements, where each entry contains the result
        of the substitution layer followed by the permutation layer for the
        corresponding 16-bit input value.
    """
    lookup_table = np.empty(65536, dtype=np.uint16)

    for value in range(65536):
        lookup_table[value] = heys.permutation(heys.substitution(value))

    return lookup_table


def create_statistical_materials(count, heys, test_index, exe_path, sbox_number, key_file=None, seed=5,
                                 chunk_size=2048):
    """
    Generate statistical materials for the M2 linear cryptanalysis attack.

    This function selects a reproducible set of distinct plaintext blocks,
    encrypts them using the external Heys program, and computes the states
    after the first encryption round for all possible 16-bit first-round
    key guesses.

    Parameters:
        count: The number of plaintext blocks to generate.
        heys: An instance of the Heys cipher.
        test_index: The index of the current test, used in file naming.
        exe_path: Path to the external Heys executable.
        sbox_number: The number of the S-box configuration to use.
        key_file: Optional path to a file containing the encryption key.
        seed: A seed used to make plaintext selection reproducible.
        chunk_size: The number of key guesses processed in one batch.

    Returns:
        A tuple of two objects:
            - a NumPy array of shape (65536, count), where row k contains
              the first-round states X1 for all selected plaintexts under
              key guess k,
            - a NumPy array of ciphertexts obtained by full encryption of
              the same plaintexts.
    """
    if count <= 0:
        raise ValueError("count must be positive.")

    if count > 65536:
        raise ValueError("count must not exceed 65536.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    random.seed(seed)
    plain_texts = np.array(random.sample(range(65536), count), dtype=np.uint16)

    input_plain = get_input_filename(test_index + 1, "plain")
    output_cipher = get_output_filename(test_index + 1, "cipher")

    write_blocks_to_file(input_plain, plain_texts.tolist())
    run_heys_encrypt(exe_path, sbox_number, input_plain, output_cipher, key_file)

    cipher_texts = np.array(read_blocks_from_file(output_cipher), dtype=np.uint16)

    lookup_table = build_first_round_lookup_table(heys)
    key_guesses = np.arange(65536, dtype=np.uint16)

    texts_after_first_round = np.empty((65536, count), dtype=np.uint16)

    for start in range(0, 65536, chunk_size):
        end = min(start + chunk_size, 65536)

        key_chunk = key_guesses[start:end, None]
        xor_values = np.bitwise_xor(key_chunk, plain_texts[None, :])

        texts_after_first_round[start:end] = lookup_table[xor_values]

    return texts_after_first_round, cipher_texts


def measure_time(func, *args):
    """
    Measure the execution time of a function call.

    This function executes the given function with the provided positional
    arguments, measures the elapsed wall-clock time, and returns both the
    result of the function call and the execution time.

    Parameters:
        func: The function to execute.
        *args: Positional arguments passed to the function.

    Returns:
        A tuple of two elements:
            - the result returned by the function,
            - the execution time in seconds.
    """
    start_time = time.time()
    result = func(*args)
    end_time = time.time()
    execution_time = end_time - start_time
    return result, execution_time
